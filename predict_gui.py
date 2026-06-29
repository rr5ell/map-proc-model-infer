# -*- coding: utf-8 -*-
"""
推理与 KML 回转 GUI
输入：大图 JPG/PNG + 球场范围 KML + 训练好的 best.pt
输出：标注好的 KML 文件 + 可视化预览图
"""
import sys, os, math, traceback, re
from pathlib import Path
from datetime import datetime
from xml.etree import ElementTree as ET

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("QT_DEBUG_PLUGINS", "0")

import numpy as np
import cv2
from PIL import Image, ImageFile

cv2.setNumThreads(0)
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

import torch
from ultralytics import YOLO

from PySide6 import QtWidgets, QtGui, QtCore
from PySide6.QtCore import Qt, Signal, QThread, QMutex
from PySide6.QtGui import QPixmap, QTextCursor

# 推理 GUI 默认输出根目录：与 predict_gui.py 同目录下的 Predict_output/（可在界面「更改」修改）
PREDICT_OUTPUT_DIRNAME = "Predict_output"

# ---------------------------------------------------------------------------
#  KML 解析：纯 Python，不依赖 QGIS
# ---------------------------------------------------------------------------

_KML_NS = {
    "kml": "http://www.opengis.net/kml/2.2",
    "gx": "http://www.google.com/kml/ext/2.2",
}


def parse_kml_extent(kml_path: str):
    """
    解析 KML 文件中所有 <coordinates> 标签，返回经纬度 bounding box。

    Returns
    -------
    dict  {"lon_min", "lon_max", "lat_min", "lat_max"}
          WGS-84 经纬度
    list  [(lon, lat), ...] 所有坐标点（用于可视化验证）
    """
    tree = ET.parse(kml_path)
    root = tree.getroot()

    ns = ""
    m = re.match(r"\{(.+?)\}", root.tag)
    if m:
        ns = m.group(1)

    ns_map = {"kml": ns} if ns else {}
    tag_coords = f"{{{ns}}}coordinates" if ns else "coordinates"

    all_coords = []
    for elem in root.iter(tag_coords):
        text = (elem.text or "").strip()
        if not text:
            continue
        for token in text.split():
            parts = token.split(",")
            if len(parts) >= 2:
                try:
                    lon, lat = float(parts[0]), float(parts[1])
                    all_coords.append((lon, lat))
                except ValueError:
                    continue

    if not all_coords:
        raise ValueError(f"KML 中未找到有效的 coordinates 数据: {kml_path}")

    lons = [c[0] for c in all_coords]
    lats = [c[1] for c in all_coords]
    extent = {
        "lon_min": min(lons), "lon_max": max(lons),
        "lat_min": min(lats), "lat_max": max(lats),
    }
    return extent, all_coords


def parse_kml_polygons(kml_path: str):
    """
    解析 KML 中的所有多边形，返回 list of list of (lon, lat)。
    每个多边形是一个坐标列表。
    """
    tree = ET.parse(kml_path)
    root = tree.getroot()

    ns = ""
    m = re.match(r"\{(.+?)\}", root.tag)
    if m:
        ns = m.group(1)

    tag_coords = f"{{{ns}}}coordinates" if ns else "coordinates"

    polygons = []
    for elem in root.iter(tag_coords):
        text = (elem.text or "").strip()
        if not text:
            continue
        ring = []
        for token in text.split():
            parts = token.split(",")
            if len(parts) >= 2:
                try:
                    ring.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue
        if len(ring) >= 3:
            polygons.append(ring)

    return polygons


# ---------------------------------------------------------------------------
#  滑窗切片
# ---------------------------------------------------------------------------

def sliding_window_tiles(img_h: int, img_w: int, tile_size: int = 1280,
                         overlap: float = 0.2):
    """
    生成滑窗切片的 (x, y, w, h) 列表。
    x, y 是切片左上角在大图中的坐标，w, h 是切片实际区域大小（未 padding 前）。
    """
    stride = max(1, int(tile_size * (1.0 - overlap)))
    tiles = []
    y = 0
    while y < img_h:
        x = 0
        while x < img_w:
            tw = min(tile_size, img_w - x)
            th = min(tile_size, img_h - y)
            tiles.append((x, y, tw, th))
            if x + tile_size >= img_w:
                break
            x += stride
        if y + tile_size >= img_h:
            break
        y += stride
    return tiles


def extract_tile(image: np.ndarray, x: int, y: int, w: int, h: int,
                 tile_size: int = 1280) -> np.ndarray:
    """从大图中取出切片，不足部分 padding 黑色。"""
    crop = image[y:y + h, x:x + w]
    if crop.shape[0] == tile_size and crop.shape[1] == tile_size:
        return crop
    padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
    padded[:h, :w] = crop
    return padded


# ---------------------------------------------------------------------------
#  多边形 IoU 与 NMS（基于 Shapely；若无则用简易 bbox NMS）
# ---------------------------------------------------------------------------

_HAS_SHAPELY = False
try:
    from shapely.geometry import Polygon as ShapelyPolygon  # type: ignore[import-not-found]
    from shapely.ops import unary_union  # type: ignore[import-not-found]
    _HAS_SHAPELY = True
except ImportError:
    pass


def _bbox_of_poly(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _poly_iou(pts_a, pts_b):
    if _HAS_SHAPELY:
        try:
            pa = ShapelyPolygon(pts_a)
            pb = ShapelyPolygon(pts_b)
            if not pa.is_valid:
                pa = pa.buffer(0)
            if not pb.is_valid:
                pb = pb.buffer(0)
            inter = pa.intersection(pb).area
            union = pa.area + pb.area - inter
            return inter / union if union > 0 else 0.0
        except Exception:
            pass
    return _bbox_iou(_bbox_of_poly(pts_a), _bbox_of_poly(pts_b))


def polygon_nms(detections, iou_thresh=0.5):
    """
    对检测结果做 NMS。
    detections: list of dict {class_id, confidence, polygon: [(x,y),...]}
    返回保留的 detections。
    """
    if not detections:
        return []
    dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    keep = []
    suppressed = set()
    for i, di in enumerate(dets):
        if i in suppressed:
            continue
        keep.append(di)
        for j in range(i + 1, len(dets)):
            if j in suppressed:
                continue
            if di["class_id"] != dets[j]["class_id"]:
                continue
            iou = _poly_iou(di["polygon"], dets[j]["polygon"])
            if iou > iou_thresh:
                suppressed.add(j)
    return keep


# ---------------------------------------------------------------------------
#  WGS-84 ↔ Web Mercator (EPSG:3857)
# ---------------------------------------------------------------------------

_EARTH_RADIUS = 6378137.0


def _lon_to_mx(lon):
    return math.radians(lon) * _EARTH_RADIUS


def _lat_to_my(lat):
    lat_rad = math.radians(lat)
    return _EARTH_RADIUS * math.log(math.tan(math.pi / 4 + lat_rad / 2))


def _mx_to_lon(mx):
    return math.degrees(mx / _EARTH_RADIUS)


def _my_to_lat(my):
    return math.degrees(2 * math.atan(math.exp(my / _EARTH_RADIUS)) - math.pi / 2)


# ---------------------------------------------------------------------------
#  像素坐标 → 地理坐标
# ---------------------------------------------------------------------------

def pixel_to_geo(polygon_px, img_w, img_h, extent, use_mercator=True):
    """
    将像素坐标多边形转为 WGS-84 经纬度坐标。

    Dataset_Generation_Script.py 在 EPSG:3857 下渲染并生成标注：
        norm_x = (merc_x - extent_xmin) / extent_width
        norm_y = (extent_ymax - merc_y) / extent_height
    反向映射：
        merc_x = extent_xmin + norm_x * extent_width
        merc_y = extent_ymax - norm_y * extent_height
    然后把 Mercator 坐标转回 WGS-84。

    当 use_mercator=True 时先把 KML 的 WGS-84 边界转成 EPSG:3857
    做线性映射后再转回 WGS-84，保证与训练数据一致。
    """
    lon_min, lon_max = extent["lon_min"], extent["lon_max"]
    lat_min, lat_max = extent["lat_min"], extent["lat_max"]

    if use_mercator:
        mx_min = _lon_to_mx(lon_min)
        mx_max = _lon_to_mx(lon_max)
        my_min = _lat_to_my(lat_min)
        my_max = _lat_to_my(lat_max)
        mx_range = mx_max - mx_min
        my_range = my_max - my_min

        geo_ring = []
        for px, py in polygon_px:
            mx = mx_min + (px / img_w) * mx_range
            my = my_max - (py / img_h) * my_range
            geo_ring.append((_mx_to_lon(mx), _my_to_lat(my)))
        return geo_ring
    else:
        lon_range = lon_max - lon_min
        lat_range = lat_max - lat_min
        geo_ring = []
        for px, py in polygon_px:
            lon = lon_min + (px / img_w) * lon_range
            lat = lat_max - (py / img_h) * lat_range
            geo_ring.append((lon, lat))
        return geo_ring


# ---------------------------------------------------------------------------
#  KML 输出
# ---------------------------------------------------------------------------

_KML_COLORS = [
    "ff0000ff",  # red
    "ff00ff00",  # green
    "ffff0000",  # blue
    "ff00ffff",  # yellow
    "ffff00ff",  # magenta
    "ffffff00",  # cyan
    "ff0080ff",  # orange
    "ff8000ff",  # purple
]


def export_kml(geo_detections, class_names, output_path, src_kml_polygons=None):
    """
    生成 KML 文件。

    Parameters
    ----------
    geo_detections : list of dict
        {class_id, confidence, polygon: [(lon, lat), ...]}
    class_names : list of str
    output_path : str
    src_kml_polygons : list of list of (lon, lat), optional
        原始 KML 中的多边形，用于在输出中保留参考范围
    """
    kml_ns = "http://www.opengis.net/kml/2.2"
    root = ET.Element("kml", xmlns=kml_ns)
    doc = ET.SubElement(root, "Document")
    ET.SubElement(doc, "name").text = Path(output_path).stem

    for i, color in enumerate(_KML_COLORS):
        style = ET.SubElement(doc, "Style", id=f"class_{i}")
        ls = ET.SubElement(style, "LineStyle")
        ET.SubElement(ls, "color").text = color
        ET.SubElement(ls, "width").text = "2"
        ps = ET.SubElement(style, "PolyStyle")
        ET.SubElement(ps, "color").text = f"40{color[2:]}"

    if src_kml_polygons:
        folder_ref = ET.SubElement(doc, "Folder")
        ET.SubElement(folder_ref, "name").text = "参考范围（原始KML）"
        for idx, ring in enumerate(src_kml_polygons):
            pm = ET.SubElement(folder_ref, "Placemark")
            ET.SubElement(pm, "name").text = f"参考范围_{idx}"
            style_ref = ET.SubElement(pm, "Style")
            ls_ref = ET.SubElement(style_ref, "LineStyle")
            ET.SubElement(ls_ref, "color").text = "ff00ffff"
            ET.SubElement(ls_ref, "width").text = "1"
            ps_ref = ET.SubElement(style_ref, "PolyStyle")
            ET.SubElement(ps_ref, "color").text = "0000ffff"
            poly_el = ET.SubElement(pm, "Polygon")
            ob = ET.SubElement(poly_el, "outerBoundaryIs")
            lr = ET.SubElement(ob, "LinearRing")
            coords_text = " ".join(f"{lon},{lat},0" for lon, lat in ring)
            ET.SubElement(lr, "coordinates").text = coords_text

    folder_det = ET.SubElement(doc, "Folder")
    ET.SubElement(folder_det, "name").text = "模型识别结果"

    for i, det in enumerate(geo_detections):
        cid = det["class_id"]
        conf = det["confidence"]
        cname = class_names[cid] if cid < len(class_names) else f"class_{cid}"

        pm = ET.SubElement(folder_det, "Placemark")
        ET.SubElement(pm, "name").text = f"{cname} ({conf:.2f})"
        ET.SubElement(pm, "styleUrl").text = f"#class_{cid % len(_KML_COLORS)}"

        poly_el = ET.SubElement(pm, "Polygon")
        ob = ET.SubElement(poly_el, "outerBoundaryIs")
        lr = ET.SubElement(ob, "LinearRing")
        coords_text = " ".join(
            f"{lon},{lat},0" for lon, lat in det["polygon"]
        )
        ET.SubElement(lr, "coordinates").text = coords_text

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(output_path, encoding="utf-8", xml_declaration=True)


# ---------------------------------------------------------------------------
#  可视化：在大图上绘制检测多边形
# ---------------------------------------------------------------------------

_VIS_COLORS_BGR = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
    (255, 0, 255), (255, 255, 0), (0, 128, 255), (255, 0, 128),
]


def draw_detections_on_image(image: np.ndarray, detections, class_names,
                             max_display=2048) -> np.ndarray:
    """
    在图像上绘制多边形检测结果，返回标注图。
    大图会缩放到 max_display 以便显示。
    """
    h, w = image.shape[:2]
    scale = 1.0
    if max(h, w) > max_display:
        scale = max_display / max(h, w)
        vis = cv2.resize(image, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    else:
        vis = image.copy()

    for det in detections:
        cid = det["class_id"]
        conf = det["confidence"]
        color = _VIS_COLORS_BGR[cid % len(_VIS_COLORS_BGR)]
        cname = class_names[cid] if cid < len(class_names) else f"cls_{cid}"

        pts = np.array([(int(x * scale), int(y * scale))
                        for x, y in det["polygon"]], dtype=np.int32)
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)

        filled = vis.copy()
        cv2.fillPoly(filled, [pts], color=color)
        cv2.addWeighted(filled, 0.25, vis, 0.75, 0, vis)

        if len(pts) > 0:
            tx, ty = pts[0]
            label = f"{cname} {conf:.2f}"
            (tw, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                           0.5, 1)
            cv2.rectangle(vis, (tx, ty - th_ - 4), (tx + tw, ty), color, -1)
            cv2.putText(vis, label, (tx, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return vis


# ---------------------------------------------------------------------------
#  推理线程
# ---------------------------------------------------------------------------

class PredictThread(QThread):
    log_signal = Signal(str, str)
    progress_signal = Signal(int, int)
    result_signal = Signal(list, object)
    finished_signal = Signal(bool)

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.running = True
        self.mutex = QMutex()

    def run(self):
        try:
            model_path = self.params["model_path"]
            image_path = self.params["image_path"]
            kml_path = self.params["kml_path"]
            conf = self.params["conf"]
            iou = self.params["iou"]
            tile_size = self.params["tile_size"]
            overlap = self.params["overlap"]
            nms_iou = self.params["nms_iou"]

            self.log_signal.emit(f"加载模型: {model_path}", "blue")
            model = YOLO(model_path)

            self.log_signal.emit(f"解析 KML: {kml_path}", "blue")
            extent, kml_coords = parse_kml_extent(kml_path)
            self.log_signal.emit(
                f"地理范围: lon[{extent['lon_min']:.6f}, {extent['lon_max']:.6f}] "
                f"lat[{extent['lat_min']:.6f}, {extent['lat_max']:.6f}]", "blue")

            self.log_signal.emit(f"加载大图: {image_path}", "blue")
            img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img is None:
                pil_img = Image.open(image_path).convert("RGB")
                img = np.array(pil_img)[:, :, ::-1].copy()
            if img is None:
                raise ValueError(f"无法读取图片: {image_path}")

            img_h, img_w = img.shape[:2]
            self.log_signal.emit(f"图片尺寸: {img_w} x {img_h}", "blue")

            tiles = sliding_window_tiles(img_h, img_w, tile_size, overlap)
            total = len(tiles)
            self.log_signal.emit(
                f"切片数: {total} (tile={tile_size}, overlap={overlap:.0%})",
                "blue")

            all_detections = []
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.log_signal.emit(f"推理设备: {device.upper()}", "blue")

            for idx, (tx, ty, tw, th) in enumerate(tiles):
                if not self.running:
                    self.log_signal.emit("推理已中止", "orange")
                    self.finished_signal.emit(False)
                    return

                tile_img = extract_tile(img, tx, ty, tw, th, tile_size)

                # Ultralytics 对 numpy 数组期望 BGR（OpenCV 默认）
                results = model.predict(
                    tile_img, conf=conf, iou=iou,
                    device=device, verbose=False,
                    imgsz=tile_size,
                )
                r = results[0]

                if r.masks is not None and r.boxes is not None:
                    masks_xy = r.masks.xy
                    classes = r.boxes.cls.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()

                    for j, poly_local in enumerate(masks_xy):
                        if len(poly_local) < 3:
                            continue
                        poly_global = [
                            (float(pt[0]) + tx, float(pt[1]) + ty)
                            for pt in poly_local
                        ]
                        poly_global = [
                            (min(max(px, 0), img_w), min(max(py, 0), img_h))
                            for px, py in poly_global
                        ]
                        all_detections.append({
                            "class_id": int(classes[j]),
                            "confidence": float(confs[j]),
                            "polygon": poly_global,
                        })

                self.progress_signal.emit(idx + 1, total)

            self.log_signal.emit(
                f"原始检测数: {len(all_detections)}，正在 NMS 去重...", "blue")
            final = polygon_nms(all_detections, iou_thresh=nms_iou)
            self.log_signal.emit(
                f"NMS 后保留: {len(final)} 个目标", "green")

            self.result_signal.emit(final, img)
            self.finished_signal.emit(True)

        except Exception as e:
            self.log_signal.emit(
                f"推理出错: {e}\n{traceback.format_exc()}", "red")
            self.finished_signal.emit(False)

    def stop(self):
        self.mutex.lock()
        self.running = False
        self.mutex.unlock()


# ---------------------------------------------------------------------------
#  禁用滚轮控件（与 train_gui.py 风格一致）
# ---------------------------------------------------------------------------

class NoWheelComboBox(QtWidgets.QComboBox):
    def wheelEvent(self, event): event.ignore()

class NoWheelSpinBox(QtWidgets.QSpinBox):
    def wheelEvent(self, event): event.ignore()

class NoWheelDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    def wheelEvent(self, event): event.ignore()


# ---------------------------------------------------------------------------
#  主窗口
# ---------------------------------------------------------------------------

class PredictDashboard(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.predict_thread = None
        self.current_detections = None
        self.current_image = None
        self.current_extent = None
        self.current_kml_polygons = None
        self.class_names = []
        self.initUI()

    def initUI(self):
        self.setWindowTitle("推理与 KML 回转")
        self.setGeometry(100, 100, 1400, 900)

        main_widget = QtWidgets.QWidget()
        self.setCentralWidget(main_widget)
        layout = QtWidgets.QHBoxLayout(main_widget)

        left = self._build_left_panel()
        right = self._build_right_panel()

        layout.addWidget(left, stretch=1)
        layout.addWidget(right, stretch=3)

        self.setStyleSheet("""
        QGroupBox { font-weight: bold; border: 1px solid #dcdcdc;
                    border-radius: 6px; margin-top: 8px; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px;
                           padding: 0 4px; }
        """)

    # ---- left panel ----

    def _build_left_panel(self):
        container = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(container)

        form = QtWidgets.QFormLayout()

        # model
        self.model_edit = QtWidgets.QLineEdit()
        model_btn = QtWidgets.QPushButton("浏览...")
        model_row = QtWidgets.QHBoxLayout()
        model_row.addWidget(self.model_edit)
        model_row.addWidget(model_btn)
        model_btn.clicked.connect(
            lambda: self._browse_file(self.model_edit, "模型 (*.pt)"))

        # image
        self.image_edit = QtWidgets.QLineEdit()
        image_btn = QtWidgets.QPushButton("浏览...")
        image_row = QtWidgets.QHBoxLayout()
        image_row.addWidget(self.image_edit)
        image_row.addWidget(image_btn)
        image_btn.clicked.connect(
            lambda: self._browse_file(
                self.image_edit, "图片 (*.jpg *.jpeg *.png *.tif *.tiff)"))

        # kml
        self.kml_edit = QtWidgets.QLineEdit()
        kml_btn = QtWidgets.QPushButton("浏览...")
        kml_row = QtWidgets.QHBoxLayout()
        kml_row.addWidget(self.kml_edit)
        kml_row.addWidget(kml_btn)
        kml_btn.clicked.connect(
            lambda: self._browse_file(self.kml_edit, "KML (*.kml)"))

        # class file (optional)
        self.class_file_edit = QtWidgets.QLineEdit()
        class_btn = QtWidgets.QPushButton("浏览...")
        class_row = QtWidgets.QHBoxLayout()
        class_row.addWidget(self.class_file_edit)
        class_row.addWidget(class_btn)
        class_btn.clicked.connect(
            lambda: self._browse_file(self.class_file_edit, "文本 (*.txt *.yaml)"))

        # params
        self.conf_spin = NoWheelDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)

        self.iou_spin = NoWheelDoubleSpinBox()
        self.iou_spin.setRange(0.01, 0.99)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(0.50)

        self.nms_iou_spin = NoWheelDoubleSpinBox()
        self.nms_iou_spin.setRange(0.01, 0.99)
        self.nms_iou_spin.setSingleStep(0.05)
        self.nms_iou_spin.setValue(0.40)

        self.tile_spin = NoWheelSpinBox()
        self.tile_spin.setRange(320, 4096)
        self.tile_spin.setSingleStep(64)
        self.tile_spin.setValue(1280)

        self.overlap_spin = NoWheelDoubleSpinBox()
        self.overlap_spin.setRange(0.0, 0.5)
        self.overlap_spin.setSingleStep(0.05)
        self.overlap_spin.setValue(0.20)

        self.mercator_ck = QtWidgets.QCheckBox("Mercator 投影映射（推荐）")
        self.mercator_ck.setChecked(True)
        self.mercator_ck.setToolTip(
            "Dataset_Generation_Script.py 在 EPSG:3857 下渲染，"
            "开启此选项可保证坐标回转与训练数据一致")

        # output directory（默认 Predict_output，与脚本同目录）
        _predict_out = Path(__file__).resolve().parent / PREDICT_OUTPUT_DIRNAME
        try:
            _predict_out.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self.output_dir_edit = QtWidgets.QLineEdit(str(_predict_out.absolute()))
        self.output_dir_edit.setReadOnly(True)
        self.output_dir_edit.setToolTip(self.output_dir_edit.text())
        output_btn = QtWidgets.QPushButton("更改...")
        output_row = QtWidgets.QHBoxLayout()
        output_row.addWidget(self.output_dir_edit, stretch=1)
        output_row.addWidget(output_btn)
        output_btn.clicked.connect(self._select_output_dir)

        # 与「浏览」按钮相同的字体与文字色（系统/主题下与按钮一致）
        ref_btn = model_btn
        self._style_text_like_browse(self.mercator_ck, ref_btn)

        form.addRow(self._title("输入文件"))
        form.addRow(self._field_label("模型权重 (.pt)", ref_btn), model_row)
        form.addRow(self._field_label("大图 (JPG/PNG)", ref_btn), image_row)
        form.addRow(self._field_label("球场范围KML（A文件）", ref_btn), kml_row)
        form.addRow(self._field_label("类别文件（可选）", ref_btn), class_row)

        form.addRow(self._title("推理参数"))
        form.addRow(self._field_label("置信度 (conf)", ref_btn), self.conf_spin)
        form.addRow(self._field_label("推理 IoU", ref_btn), self.iou_spin)
        form.addRow(self._field_label("去重 NMS IoU", ref_btn), self.nms_iou_spin)
        form.addRow(self._field_label("切片尺寸", ref_btn), self.tile_spin)
        form.addRow(self._field_label("切片重叠率", ref_btn), self.overlap_spin)
        form.addRow(self._field_label("", ref_btn), self.mercator_ck)

        form.addRow(self._title("输出"))
        form.addRow(self._field_label("输出目录", ref_btn), output_row)

        v.addLayout(form)

        # log
        log_group = QtWidgets.QGroupBox("日志")
        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout = QtWidgets.QVBoxLayout(log_group)
        log_layout.addWidget(self.log_text)
        v.addWidget(log_group)

        return container

    # ---- right panel ----

    def _build_right_panel(self):
        container = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(container)

        # preview
        preview_group = QtWidgets.QGroupBox("推理预览")
        self.image_label = QtWidgets.QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(800, 600)
        self.image_label.setText("推理后将在此显示标注结果")
        self.image_label.setStyleSheet(
            "border: 1px solid gray; background-color: #f7f7f7;")
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(self.image_label)
        scroll.setWidgetResizable(True)
        preview_layout = QtWidgets.QVBoxLayout(preview_group)
        preview_layout.addWidget(scroll)
        v.addWidget(preview_group, stretch=5)

        # progress
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setValue(0)
        v.addWidget(self.progress_bar)

        # buttons
        btn_widget = QtWidgets.QWidget()
        btn_layout = QtWidgets.QHBoxLayout(btn_widget)
        self.start_btn = QtWidgets.QPushButton("开始推理")
        self.stop_btn = QtWidgets.QPushButton("停止")
        self.export_btn = QtWidgets.QPushButton("导出 KML")
        self.save_vis_btn = QtWidgets.QPushButton("保存预览图")
        self.stop_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.save_vis_btn.setEnabled(False)

        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.stop_btn)
        btn_layout.addWidget(self.export_btn)
        btn_layout.addWidget(self.save_vis_btn)
        v.addWidget(btn_widget)

        self.start_btn.clicked.connect(self.start_predict)
        self.stop_btn.clicked.connect(self.stop_predict)
        self.export_btn.clicked.connect(self.do_export_kml)
        self.save_vis_btn.clicked.connect(self.save_visualization)

        return container

    # ---- helpers ----

    def _style_text_like_browse(self, widget, ref_btn: QtWidgets.QPushButton):
        """字体与文字颜色与「浏览」按钮一致（跟随系统主题）。"""
        widget.setFont(ref_btn.font())
        c = ref_btn.palette().color(QtGui.QPalette.ColorRole.ButtonText)
        cn = c.name(QtGui.QColor.NameFormat.HexRgb)
        if isinstance(widget, QtWidgets.QCheckBox):
            widget.setStyleSheet(f"QCheckBox {{ color: {cn}; }}")
        elif isinstance(widget, QtWidgets.QLabel):
            widget.setStyleSheet(f"QLabel {{ color: {cn}; }}")
        else:
            pal = widget.palette()
            pal.setColor(QtGui.QPalette.ColorRole.WindowText, c)
            pal.setColor(QtGui.QPalette.ColorRole.Text, c)
            widget.setPalette(pal)

    def _title(self, text):
        """分区标题：与早期版本一致（加粗、左侧色条、浅底）。"""
        lbl = QtWidgets.QLabel(text)
        f = QtGui.QFont()
        f.setPointSize(11)
        f.setBold(True)
        lbl.setFont(f)
        lbl.setObjectName("sectionTitle")
        lbl.setStyleSheet(
            "QLabel#sectionTitle {"
            "  color: #0a0a0a;"
            "  font-weight: 700;"
            "  margin-top: 12px;"
            "  margin-bottom: 4px;"
            "  padding: 6px 4px 6px 2px;"
            "  border-left: 4px solid #2563eb;"
            "  border-bottom: 1px solid #d0d7de;"
            "  background-color: #f0f4f8;"
            "}"
        )
        return lbl

    def _field_label(self, text, ref_btn: QtWidgets.QPushButton):
        lbl = QtWidgets.QLabel(text)
        self._style_text_like_browse(lbl, ref_btn)
        return lbl

    def _browse_file(self, target, filter_str):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择文件", "", filter_str)
        if path:
            target.setText(path)

    def _select_output_dir(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
        if folder:
            self.output_dir_edit.setText(folder)
            self.output_dir_edit.setToolTip(folder)

    def append_log(self, message, color="black"):
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] {message}")
        if hasattr(self, "log_text"):
            self.log_text.moveCursor(QTextCursor.MoveOperation.End)
            self.log_text.setTextColor(QtGui.QColor(color))
            self.log_text.insertPlainText(f"[{ts}] {message}\n")
            self.log_text.ensureCursorVisible()

    # ---- load class names ----

    def _load_class_names(self, model_path):
        """从类别文件或模型本身加载类别名。"""
        cf = self.class_file_edit.text().strip()
        if cf and Path(cf).exists():
            if cf.endswith(".yaml") or cf.endswith(".yml"):
                import yaml
                with open(cf, encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                names = data.get("names", {})
                if isinstance(names, dict):
                    max_id = max(names.keys()) if names else 0
                    return [names.get(i, f"class_{i}") for i in range(max_id + 1)]
                return list(names)
            else:
                with open(cf, encoding="utf-8") as f:
                    return [l.strip() for l in f if l.strip()]

        try:
            m = YOLO(model_path)
            names = m.names
            if isinstance(names, dict):
                max_id = max(names.keys()) if names else 0
                return [names.get(i, f"class_{i}") for i in range(max_id + 1)]
            return list(names)
        except Exception:
            return ["class_0"]

    # ---- predict ----

    def start_predict(self):
        errs = []
        model_path = self.model_edit.text().strip()
        image_path = self.image_edit.text().strip()
        kml_path = self.kml_edit.text().strip()

        if not model_path or not Path(model_path).exists():
            errs.append("模型文件不存在")
        if not image_path or not Path(image_path).exists():
            errs.append("图片文件不存在")
        if not kml_path or not Path(kml_path).exists():
            errs.append("KML 文件不存在")
        if errs:
            QtWidgets.QMessageBox.warning(self, "输入检查", "\n".join(errs))
            return

        self.class_names = self._load_class_names(model_path)
        self.append_log(f"类别: {self.class_names}", "blue")

        try:
            self.current_extent, _ = parse_kml_extent(kml_path)
            self.current_kml_polygons = parse_kml_polygons(kml_path)
        except Exception as e:
            self.append_log(f"KML 解析失败: {e}", "red")
            return

        params = {
            "model_path": model_path,
            "image_path": image_path,
            "kml_path": kml_path,
            "conf": self.conf_spin.value(),
            "iou": self.iou_spin.value(),
            "nms_iou": self.nms_iou_spin.value(),
            "tile_size": self.tile_spin.value(),
            "overlap": self.overlap_spin.value(),
        }

        self.progress_bar.setValue(0)
        self.current_detections = None
        self.current_image = None
        self.export_btn.setEnabled(False)
        self.save_vis_btn.setEnabled(False)

        self.predict_thread = PredictThread(params)
        self.predict_thread.log_signal.connect(self.append_log)
        self.predict_thread.progress_signal.connect(self._update_progress)
        self.predict_thread.result_signal.connect(self._on_result)
        self.predict_thread.finished_signal.connect(self._on_finished)
        self.predict_thread.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def stop_predict(self):
        if self.predict_thread:
            self.predict_thread.stop()
            self.append_log("正在停止...", "orange")
            self.stop_btn.setEnabled(False)

    def _update_progress(self, current, total):
        pct = int(current / total * 100) if total else 0
        self.progress_bar.setValue(pct)

    def _on_result(self, detections, image):
        self.current_detections = detections
        self.current_image = image

        if image is not None and detections:
            vis = draw_detections_on_image(image, detections, self.class_names)
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            h, w, c = vis_rgb.shape
            q_img = QtGui.QImage(vis_rgb.data, w, h, 3 * w,
                                 QtGui.QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            self.image_label.setPixmap(pixmap.scaled(
                self.image_label.width(), self.image_label.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
        elif image is not None:
            self.append_log("未检测到目标", "orange")
            h, w = image.shape[:2]
            scale = min(1.0, 2048 / max(h, w))
            small = cv2.resize(image, (int(w * scale), int(h * scale)))
            small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            sh, sw, _ = small_rgb.shape
            q_img = QtGui.QImage(small_rgb.data, sw, sh, 3 * sw,
                                 QtGui.QImage.Format.Format_RGB888)
            self.image_label.setPixmap(QPixmap.fromImage(q_img))

    def _on_finished(self, success):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if success and self.current_detections:
            self.export_btn.setEnabled(True)
            self.save_vis_btn.setEnabled(True)
            self.append_log("推理完成，可导出 KML", "green")
        elif success:
            self.append_log("推理完成，但未检测到目标", "orange")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- export ----

    def do_export_kml(self):
        if not self.current_detections or self.current_image is None:
            self.append_log("没有可导出的结果", "orange")
            return

        img_h, img_w = self.current_image.shape[:2]
        extent = self.current_extent

        use_merc = self.mercator_ck.isChecked()
        geo_detections = []
        for det in self.current_detections:
            geo_poly = pixel_to_geo(det["polygon"], img_w, img_h, extent,
                                    use_mercator=use_merc)
            geo_detections.append({
                "class_id": det["class_id"],
                "confidence": det["confidence"],
                "polygon": geo_poly,
            })

        out_dir = self.output_dir_edit.text().strip()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = str(Path(out_dir) / f"predict_{ts}.kml")

        try:
            export_kml(geo_detections, self.class_names, out_path,
                       src_kml_polygons=self.current_kml_polygons)
            self.append_log(f"KML 已导出: {out_path}", "green")

            labels_dir = Path(out_dir) / "predict_labels"
            labels_dir.mkdir(exist_ok=True)
            label_path = labels_dir / f"predict_{ts}.txt"
            with open(label_path, "w", encoding="utf-8") as f:
                for det in self.current_detections:
                    cid = det["class_id"]
                    coords = " ".join(
                        f"{px / img_w:.6f} {py / img_h:.6f}"
                        for px, py in det["polygon"])
                    f.write(f"{cid} {coords}\n")
            self.append_log(f"YOLO 标注已保存: {label_path}", "blue")

        except Exception as e:
            self.append_log(f"导出失败: {e}\n{traceback.format_exc()}", "red")

    def save_visualization(self):
        if self.current_image is None or self.current_detections is None:
            return
        vis = draw_detections_on_image(
            self.current_image, self.current_detections, self.class_names,
            max_display=max(self.current_image.shape[:2]))
        out_dir = self.output_dir_edit.text().strip()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = str(Path(out_dir) / f"predict_vis_{ts}.png")
        cv2.imwrite(out_path, vis)
        self.append_log(f"预览图已保存: {out_path}", "green")

    def closeEvent(self, event):
        if self.predict_thread and self.predict_thread.isRunning():
            self.predict_thread.stop()
            self.predict_thread.wait(3000)
        event.accept()


# ---------------------------------------------------------------------------
#  入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import multiprocessing as mp
    try:
        mp.freeze_support()
    except Exception:
        pass
    try:
        torch.multiprocessing.set_start_method("spawn", force=True)
    except Exception:
        pass

    app = QtWidgets.QApplication(sys.argv)
    window = PredictDashboard()
    window.show()
    sys.exit(app.exec())
