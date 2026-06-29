# -*- coding: utf-8 -*-
"""
单要素陌生图验证 GUI
输入：单个要素 KML + 训练好的 .pt
流程：KML → 卫星图+标注（内嵌 QGIS 渲染）→ 模型推理 → 掩码可视化

用法:
    python predict_single_gui.py
"""
import glob
import json
import os
import re
import subprocess
import sys
import time
import traceback
import urllib.parse
from datetime import datetime
from pathlib import Path

OUTPUT_DIRNAME = "SinglePredict_output"
DEFAULT_RENDER_SIZE = 1280
DEFAULT_INFER_IMGSZ = 640
PROXY_HINT = "⚠ 渲染卫星图前请先开启本地代理（默认 127.0.0.1:7890）"
IMGSZ_HINT = "推理 imgsz 须与 train_gui 训练尺寸一致；输出图像尺寸保持 1280（见模型训练经验二·第 9 节）"

_PATH_BAD_MARKERS = (
    "pyside6", "pyqt6", "pyqt5", "site-packages", "torch", "cv2",
    "anaconda", "miniconda", "conda", "numpy.libs", "matplotlib",
)
# 子进程仅保留这些系统变量，避免 conda / PySide6 污染 QGIS 的 PyQt5
_KEEP_ENV_KEYS = (
    "SystemRoot", "SystemDrive", "TEMP", "TMP", "USERPROFILE",
    "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
    "ProgramFiles", "ProgramFiles(x86)", "ComSpec", "PATHEXT",
    "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS",
)

def _qgis_prefix_valid(prefix):
    return bool(
        prefix
        and os.path.isfile(os.path.join(prefix, "python", "qgis", "__init__.py"))
    )


def discover_qgis_prefix():
    for key in ("QGIS_PREFIX_PATH", "QGIS_HOME"):
        v = (os.environ.get(key) or "").strip().strip('"')
        if _qgis_prefix_valid(v):
            return os.path.abspath(v)

    cfg = Path(__file__).resolve().parent / "qgis_prefix_path.txt"
    if cfg.is_file():
        try:
            line = cfg.read_text(encoding="utf-8").splitlines()[0].strip().strip('"')
            if _qgis_prefix_valid(line):
                return os.path.abspath(line)
        except OSError:
            pass

    candidates = [
        r"D:\QGIS\apps\qgis-ltr",
        r"C:\OSGeo4W\apps\qgis-ltr",
        r"C:\OSGeo4W\apps\qgis",
    ]
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pfx86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    for base in (pf, pfx86):
        candidates.extend(glob.glob(os.path.join(base, "QGIS*", "apps", "qgis-ltr")))
        candidates.extend(glob.glob(os.path.join(base, "QGIS*", "apps", "qgis")))

    for c in candidates:
        if _qgis_prefix_valid(c):
            return os.path.abspath(c)
    return None


def _qgis_bundled_python_version(apps_dir):
    best = None
    for g in glob.glob(os.path.join(apps_dir, "Python[0-9]*")):
        name = os.path.basename(g)
        m = re.match(r"^Python(\d)(\d{1,2})$", name, re.I)
        if m:
            vi = (int(m.group(1)), int(m.group(2)))
            best = max(best, vi) if best else vi
    return best


def discover_qgis_python():
    prefix = discover_qgis_prefix()
    if not prefix:
        return None
    apps = os.path.dirname(prefix)
    best = _qgis_bundled_python_version(apps)
    if not best:
        return None
    py_exe = os.path.join(apps, f"Python{best[0]}{best[1]}", "python.exe")
    return py_exe if os.path.isfile(py_exe) else None


def build_qgis_subprocess_env():
    """构建隔离的 QGIS 子进程环境（不继承 conda / PySide6 的 PATH、PYTHONPATH 等）。"""
    prefix = discover_qgis_prefix()
    if not prefix:
        return os.environ.copy()

    apps = os.path.dirname(prefix)
    install_root = os.path.dirname(apps)
    qgis_paths = []
    for d in (os.path.join(prefix, "bin"), os.path.join(install_root, "bin")):
        if os.path.isdir(d):
            qgis_paths.append(d)
    for g in sorted(glob.glob(os.path.join(apps, "Python*"))):
        if os.path.isdir(g):
            qgis_paths.append(g)
    qt5_bin = os.path.join(apps, "Qt5", "bin")
    if os.path.isdir(qt5_bin):
        qgis_paths.append(qt5_bin)

    env = {k: os.environ[k] for k in _KEEP_ENV_KEYS if k in os.environ}

    sysroot = env.get("SystemRoot", r"C:\Windows")
    safe_tail = []
    for sub in ("System32", "System32\\Wbem"):
        p = os.path.join(sysroot, sub)
        if os.path.isdir(p):
            safe_tail.append(p)

    env["PATH"] = os.pathsep.join(qgis_paths + safe_tail)
    env["QGIS_PREFIX_PATH"] = prefix
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    for q in sorted(glob.glob(os.path.join(apps, "Qt*", "plugins"))):
        if os.path.isdir(q):
            env["QT_PLUGIN_PATH"] = q
            break

    proj = os.path.join(prefix, "share", "proj")
    if os.path.isdir(proj):
        env["PROJ_LIB"] = proj
    gdal = os.path.join(prefix, "share", "gdal")
    if os.path.isdir(gdal):
        env["GDAL_DATA"] = gdal

    return env


def _prepend_path_var(name, paths):
    sep = os.pathsep
    cur = os.environ.get(name, "")
    parts = [p for p in paths if p and os.path.isdir(p)]
    if not parts:
        return
    os.environ[name] = sep.join(parts + ([cur] if cur else []))


def _windows_add_dll_dirs(paths):
    add = getattr(os, "add_dll_directory", None)
    if not add or sys.platform != "win32":
        return
    for p in paths:
        if p and os.path.isdir(p):
            try:
                add(p)
            except OSError:
                pass


def _exit_python_mismatch(apps_dir, expected):
    py_folder = f"Python{expected[0]}{expected[1]}"
    py_exe = os.path.join(apps_dir, py_folder, "python.exe")
    script = os.path.abspath(__file__)
    sys.stderr.write(
        f"当前为 Python {sys.version_info.major}.{sys.version_info.minor}，"
        f"与本机 QGIS 自带 {expected[0]}.{expected[1]} 不一致，无法加载 PyQGIS。\n"
        f"请使用 QGIS 自带的解释器运行渲染 worker，例如：\n"
        f'  "{py_exe}" "{script}" --qgis-render ...\n'
    )
    raise SystemExit(1)


def configure_qgis_runtime():
    """在 QGIS 子进程内、import qgis 之前配置 sys.path / PATH / Qt 插件。"""
    prefix = discover_qgis_prefix()
    if not prefix:
        sys.stderr.write(
            "未找到 QGIS 安装目录，无法加载 PyQGIS。\n"
            "请设置 QGIS_PREFIX_PATH，或在本脚本同目录创建 qgis_prefix_path.txt。\n"
        )
        raise SystemExit(1)

    apps = os.path.dirname(prefix)
    bundled = _qgis_bundled_python_version(apps)
    if bundled and sys.version_info[:2] != bundled:
        _exit_python_mismatch(apps, bundled)
    install_root = os.path.dirname(apps)

    for p in (
        os.path.join(prefix, "python"),
        os.path.join(prefix, "python", "plugins"),
    ):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    bin_dirs = []
    for d in (os.path.join(prefix, "bin"), os.path.join(install_root, "bin")):
        if os.path.isdir(d):
            bin_dirs.append(d)
    for g in sorted(glob.glob(os.path.join(apps, "Python*"))):
        if os.path.isdir(g):
            bin_dirs.append(g)
    qt5_bin = os.path.join(apps, "Qt5", "bin")
    if os.path.isdir(qt5_bin):
        bin_dirs.append(qt5_bin)

    _prepend_path_var("PATH", bin_dirs)
    _windows_add_dll_dirs(bin_dirs)

    for q in sorted(glob.glob(os.path.join(apps, "Qt*", "plugins"))):
        if os.path.isdir(q):
            os.environ["QT_PLUGIN_PATH"] = q
            break

    return prefix


def _qgis_setup_proxy():
    from qgis.PyQt.QtNetwork import QNetworkProxy

    proxy = QNetworkProxy(QNetworkProxy.HttpProxy, "127.0.0.1", 7890)
    QNetworkProxy.setApplicationProxy(proxy)
    print("代理已配置: 127.0.0.1:7890")


def _qgis_render_extent(extent, sat_layer, project, image_size=None):
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsMapRendererSequentialJob,
        QgsMapSettings,
    )
    from qgis.PyQt.QtCore import QCoreApplication, QSize
    from qgis.PyQt.QtGui import QColor

    crs_3857 = QgsCoordinateReferenceSystem("EPSG:3857")
    out_w = out_h = image_size if image_size else DEFAULT_RENDER_SIZE

    settings = QgsMapSettings()
    settings.setLayers([sat_layer])
    settings.setExtent(extent)
    settings.setOutputSize(QSize(out_w, out_h))
    settings.setDestinationCrs(crs_3857)
    settings.setBackgroundColor(QColor(255, 255, 255))

    actual_extent = settings.visibleExtent()

    job = QgsMapRendererSequentialJob(settings)
    job.start()

    start_time = time.time()
    while job.isActive():
        QCoreApplication.processEvents()
        time.sleep(0.1)
        if time.time() - start_time > 30:
            job.cancel()
            return None, None

    job.waitForFinished()
    img = job.renderedImage()
    if img.isNull():
        return None, None
    return img, actual_extent


def _qgis_compute_labels(features, ct, extent, class_id):
    from qgis.core import QgsGeometry

    label_lines = []
    ext_w = extent.width()
    ext_h = extent.height()
    ext_xmin = extent.xMinimum()
    ext_ymax = extent.yMaximum()

    for feature in features:
        geom = feature.geometry()
        if geom.isEmpty():
            continue
        temp_geom = QgsGeometry(geom)
        temp_geom.transform(ct)

        if temp_geom.isMultipart():
            polygons = temp_geom.asMultiPolygon()
        else:
            polygons = [temp_geom.asPolygon()]

        for poly in polygons:
            if not poly:
                continue
            points = poly[0]
            coords = []
            has_visible = False
            for p in points:
                nx = (p.x() - ext_xmin) / ext_w
                ny = (ext_ymax - p.y()) / ext_h
                nx_c = max(0.0, min(1.0, nx))
                ny_c = max(0.0, min(1.0, ny))
                coords.append(f"{nx_c:.6f} {ny_c:.6f}")
                if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                    has_visible = True

            if has_visible and len(coords) >= 3:
                label_lines.append(f"{class_id} {' '.join(coords)}")
    return label_lines


def _qgis_squarify_extent(extent):
    from qgis.core import QgsRectangle

    w = extent.width()
    h = extent.height()
    if abs(w - h) < 1e-6:
        return QgsRectangle(extent)
    cx = extent.center().x()
    cy = extent.center().y()
    half = max(w, h) / 2.0
    return QgsRectangle(cx - half, cy - half, cx + half, cy + half)


def _qgis_render_single_sample(kml_path, output_dir, class_id=0, image_size=1280, scale=1.0):
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsCoordinateTransform,
        QgsProject,
        QgsProviderRegistry,
        QgsRasterLayer,
        QgsRectangle,
        QgsVectorLayer,
    )

    kml_path = os.path.abspath(kml_path)
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    file_base = os.path.splitext(os.path.basename(kml_path))[0]
    img_path = os.path.join(output_dir, f"{file_base}.png")
    lbl_path = os.path.join(output_dir, f"{file_base}.txt")

    vl = QgsVectorLayer(kml_path, file_base, "ogr")
    if not vl.isValid():
        md = QgsProviderRegistry.instance().providerMetadata("ogr")
        subs = md.querySublayers(kml_path)
        if subs:
            vl = QgsVectorLayer(subs[0].uri(), file_base, "ogr")
    if not vl.isValid():
        raise RuntimeError(f"无法加载 KML: {kml_path}")

    project = QgsProject.instance()
    tile_url = "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"
    encoded_tile_url = urllib.parse.quote(tile_url, safe="/:?={}")
    url = f"type=xyz&url={encoded_tile_url}&zmax=20&referer=https://www.google.com"
    sat = QgsRasterLayer(url, "google", "wms")
    if not sat.isValid():
        raise RuntimeError("底图图层无效，请检查网络/代理是否已开启")

    crs_3857 = QgsCoordinateReferenceSystem("EPSG:3857")
    ct = QgsCoordinateTransform(vl.crs(), crs_3857, project)

    base_extent = ct.transformBoundingBox(vl.extent())
    ext = QgsRectangle(base_extent)
    if scale != 1.0:
        ext.scale(scale)
    ext = _qgis_squarify_extent(ext)

    img, actual_ext = _qgis_render_extent(ext, sat, project, image_size=image_size)
    if img is None:
        raise RuntimeError("卫星图渲染超时或失败")

    features = list(vl.getFeatures())
    labels = _qgis_compute_labels(features, ct, actual_ext, class_id)

    if not img.save(img_path, "PNG"):
        raise RuntimeError(f"无法保存图片: {img_path}")

    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(labels))

    return img_path, lbl_path, len(labels)


def _qgis_render_worker_main():
    import argparse

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

    parser = argparse.ArgumentParser(description="KML 渲染 worker（predict_single_gui 内部）")
    parser.add_argument("--qgis-render", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kml", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=DEFAULT_RENDER_SIZE)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--result-file", default="", help="写入 JSON 结果的路径")
    args = parser.parse_args()

    result_path = args.result_file or os.path.join(args.output_dir, "_render_result.json")

    def write_result(data):
        os.makedirs(os.path.dirname(os.path.abspath(result_path)), exist_ok=True)
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    prefix = configure_qgis_runtime()
    from qgis.core import QgsApplication

    QgsApplication.setPrefixPath(prefix, True)
    qgs = QgsApplication([], True)
    qgs.initQgis()
    _qgis_setup_proxy()

    result = {"ok": False, "error": ""}
    try:
        img_path, lbl_path, n_labels = _qgis_render_single_sample(
            args.kml,
            args.output_dir,
            class_id=args.class_id,
            image_size=args.image_size,
            scale=args.scale,
        )
        result = {
            "ok": True,
            "image": img_path,
            "label": lbl_path,
            "name": os.path.splitext(os.path.basename(args.kml))[0],
            "n_labels": n_labels,
        }
    except Exception as e:
        result = {"ok": False, "error": str(e), "trace": traceback.format_exc()}
    finally:
        qgs.exitQgis()

    write_result(result)
    print("__RESULT__" + json.dumps(result, ensure_ascii=False))


def _format_subprocess_crash(code):
    if code == 0:
        return ""
    unsigned = code & 0xFFFFFFFF
    if unsigned == 0xC0000005:
        return "（QGIS 进程崩溃 0xC0000005，多为 Qt DLL 冲突）"
    if code == 1:
        return "（exit=1，常见为 PyQt5 DLL 加载失败；请确认代理已开且 QGIS Python 路径正确）"
    return f"（exit={code}）"


def run_kml_render(qgis_python, kml_path, output_dir, class_id, image_size, scale, log_fn):
    script_path = Path(__file__).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_file = output_dir / "_render_result.json"

    cmd = [
        qgis_python,
        str(script_path),
        "--qgis-render",
        "--kml", str(kml_path),
        "--output-dir", str(output_dir),
        "--class-id", str(class_id),
        "--image-size", str(image_size),
        "--scale", str(scale),
        "--result-file", str(result_file),
    ]
    log_fn(f"调用 QGIS 渲染: {' '.join(cmd)}", "gray")

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(script_path.parent),
        env=build_qgis_subprocess_env(),
    )
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    if stderr.strip():
        for line in stderr.strip().splitlines()[-8:]:
            if "qt.network.monitor" not in line:
                log_fn(f"[QGIS] {line}", "gray")

    data = None
    if result_file.is_file():
        try:
            data = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None

    if data is None:
        for line in stdout.splitlines():
            if line.startswith("__RESULT__"):
                data = json.loads(line[len("__RESULT__"):])
                break

    if data is None:
        crash_hint = _format_subprocess_crash(proc.returncode)
        raise RuntimeError(
            f"QGIS 渲染未返回结果{crash_hint}\n"
            "请确认：1) 代理已开启  2) QGIS Python 路径正确\n"
            f"{stdout[-500:]}\n{stderr[-500:]}"
        )

    if not data.get("ok"):
        err = data.get("error", "未知错误")
        trace = data.get("trace", "")
        raise RuntimeError(f"KML 渲染失败: {err}\n{trace[-800:]}")
    return data


# ===================================================================
# GUI 主进程（PySide6 + Ultralytics）
# ===================================================================

def _launch_gui():
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("QT_API", "pyside6")

    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    from PySide6 import QtWidgets, QtGui, QtCore
    from PySide6.QtCore import Qt, Signal, QThread, QMutex
    from PySide6.QtGui import QTextCursor

    from verify_dataset_gui import (
        cv2_to_qpixmap,
        draw_labels_on_image,
        imread_unicode,
        imwrite_unicode,
        load_class_names,
        parse_label_file,
    )

    def stack_compare(left_bgr, right_bgr, gap=8):
        h = max(left_bgr.shape[0], right_bgr.shape[0])

        def _pad(img):
            if img.shape[0] == h:
                return img
            scale = h / img.shape[0]
            nw = int(img.shape[1] * scale)
            return cv2.resize(img, (nw, h), interpolation=cv2.INTER_AREA)

        left = _pad(left_bgr)
        right = _pad(right_bgr)
        sep = np.full((h, gap, 3), 220, dtype=np.uint8)
        out = np.hstack([left, sep, right])
        cv2.putText(out, "labels (GT)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
        cv2.putText(out, "pred (model)", (left.shape[1] + gap + 12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
        return out

    class NoWheelSpinBox(QtWidgets.QSpinBox):
        def wheelEvent(self, event):
            event.ignore()

    class NoWheelDoubleSpinBox(QtWidgets.QDoubleSpinBox):
        def wheelEvent(self, event):
            event.ignore()

    class SelectRectItem(QtWidgets.QGraphicsRectItem):
        def __init__(self, rect, index):
            super().__init__(rect)
            self.index = index
            self.inferred = False
            self.setZValue(10)
            self._apply_style()

        def _apply_style(self):
            if self.inferred:
                pen = QtGui.QPen(QtGui.QColor(0, 200, 0), 2)
                brush = QtGui.QBrush(QtGui.QColor(0, 200, 0, 60))
            else:
                pen = QtGui.QPen(QtGui.QColor(255, 180, 0), 2)
                brush = QtGui.QBrush(QtGui.QColor(255, 220, 0, 50))
            self.setPen(pen)
            self.setBrush(brush)

        def set_inferred(self, inferred):
            self.inferred = inferred
            self._apply_style()

    class RectSelectGraphicsView(QtWidgets.QGraphicsView):
        rect_added = Signal(tuple)
        rect_removed = Signal(int)

        def __init__(self):
            super().__init__()
            self._scene = QtWidgets.QGraphicsScene(self)
            self.setScene(self._scene)
            self._pix_item = None
            self._img_w = 0
            self._img_h = 0
            self._rect_items = []
            self._drawing = False
            self._start_pos = None
            self._rubber_item = None
            self._panning = False
            self._pan_start = None
            self.setRenderHints(
                QtGui.QPainter.RenderHint.Antialiasing
                | QtGui.QPainter.RenderHint.SmoothPixmapTransform
            )
            self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self.setResizeAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self.setDragMode(QtWidgets.QGraphicsView.DragMode.NoDrag)
            self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor(40, 40, 40)))

        def load_image_bgr(self, img_bgr):
            self.clear_selections()
            self._scene.clear()
            self._pix_item = None
            pix = cv2_to_qpixmap(img_bgr)
            self._pix_item = self._scene.addPixmap(pix)
            self._pix_item.setPos(0, 0)
            self._img_w = img_bgr.shape[1]
            self._img_h = img_bgr.shape[0]
            self._scene.setSceneRect(0, 0, self._img_w, self._img_h)
            self.resetTransform()
            self.fitInView(self._pix_item, Qt.AspectRatioMode.KeepAspectRatio)

        def clear_selections(self):
            for item in list(self._rect_items):
                self._scene.removeItem(item)
            self._rect_items.clear()

        def get_rects(self):
            rects = []
            for item in self._rect_items:
                r = item.rect()
                x1 = int(max(0, min(r.left(), r.right())))
                y1 = int(max(0, min(r.top(), r.bottom())))
                x2 = int(min(self._img_w, max(r.left(), r.right())))
                y2 = int(min(self._img_h, max(r.top(), r.bottom())))
                if x2 > x1 and y2 > y1:
                    rects.append((x1, y1, x2, y2, item.index, item.inferred))
            return rects

        def mark_inferred(self, index):
            for item in self._rect_items:
                if item.index == index:
                    item.set_inferred(True)
                    break

        def wheelEvent(self, event):
            if self._pix_item is None:
                return
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.scale(factor, factor)

        def _clamp_scene_pos(self, pos):
            x = max(0, min(self._img_w, pos.x()))
            y = max(0, min(self._img_h, pos.y()))
            return QtCore.QPointF(x, y)

        def _find_rect_at(self, scene_pos):
            for item in reversed(self._rect_items):
                if item.contains(item.mapFromScene(scene_pos)):
                    return item
            return None

        def mousePressEvent(self, event):
            if self._pix_item is None:
                super().mousePressEvent(event)
                return

            scene_pos = self._clamp_scene_pos(self.mapToScene(event.position().toPoint()))

            if event.button() == Qt.MouseButton.MiddleButton:
                self._panning = True
                self._pan_start = event.position().toPoint()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return

            if event.button() == Qt.MouseButton.RightButton:
                hit = self._find_rect_at(scene_pos)
                if hit is not None:
                    self._scene.removeItem(hit)
                    self._rect_items.remove(hit)
                    self.rect_removed.emit(hit.index)
                return

            if event.button() == Qt.MouseButton.LeftButton:
                hit = self._find_rect_at(scene_pos)
                if hit is not None:
                    super().mousePressEvent(event)
                    return
                self._drawing = True
                self._start_pos = scene_pos
                if self._rubber_item is not None:
                    self._scene.removeItem(self._rubber_item)
                self._rubber_item = self._scene.addRect(
                    QtCore.QRectF(scene_pos, scene_pos),
                    QtGui.QPen(QtGui.QColor(100, 180, 255), 2, Qt.PenStyle.DashLine),
                    QtGui.QBrush(QtGui.QColor(100, 180, 255, 40)),
                )
                self._rubber_item.setZValue(20)
                return

            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self._panning and self._pan_start is not None:
                delta = event.position().toPoint() - self._pan_start
                self._pan_start = event.position().toPoint()
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
                self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
                return

            if self._drawing and self._start_pos is not None and self._rubber_item is not None:
                end = self._clamp_scene_pos(self.mapToScene(event.position().toPoint()))
                self._rubber_item.setRect(QtCore.QRectF(self._start_pos, end).normalized())
                return

            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if self._panning and event.button() == Qt.MouseButton.MiddleButton:
                self._panning = False
                self._pan_start = None
                self.setCursor(Qt.CursorShape.ArrowCursor)
                return

            if self._drawing and event.button() == Qt.MouseButton.LeftButton:
                end = self._clamp_scene_pos(self.mapToScene(event.position().toPoint()))
                if self._rubber_item is not None:
                    self._scene.removeItem(self._rubber_item)
                    self._rubber_item = None
                rect = QtCore.QRectF(self._start_pos, end).normalized()
                if rect.width() >= 12 and rect.height() >= 12:
                    index = max([it.index for it in self._rect_items], default=0) + 1
                    item = SelectRectItem(rect, index)
                    self._scene.addItem(item)
                    self._rect_items.append(item)
                    x1, y1 = int(rect.left()), int(rect.top())
                    x2, y2 = int(rect.right()), int(rect.bottom())
                    self.rect_added.emit((x1, y1, x2, y2))
                self._drawing = False
                self._start_pos = None
                return

            super().mouseReleaseEvent(event)

    def _build_mask_overlay(crop_bgr, results):
        """从 YOLO 分割结果生成裁剪区域的彩色掩码层（无检测框）。"""
        overlay = np.zeros_like(crop_bgr)
        r = results[0]
        if r.masks is None:
            return overlay
        masks = r.masks.data.cpu().numpy()
        h, w = crop_bgr.shape[:2]
        colors = [
            (0, 255, 0), (255, 0, 0), (0, 128, 255), (255, 0, 255),
            (0, 255, 255), (255, 128, 0),
        ]
        for i, mask in enumerate(masks):
            if mask.shape[0] != h or mask.shape[1] != w:
                mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            mask_bool = mask > 0.5
            color = colors[i % len(colors)]
            overlay[mask_bool] = color
        return overlay

    class RoiInferThread(QThread):
        log_signal = Signal(str, str)
        progress_signal = Signal(int)
        finished_signal = Signal(bool, list)

        def __init__(self, params, regions):
            super().__init__()
            self.params = params
            self.regions = regions

        def run(self):
            try:
                p = self.params
                img_bgr = p["img_bgr"]
                model_path = p["model_path"]
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = YOLO(model_path)
                updated = []
                total = len(self.regions)
                for i, region in enumerate(self.regions):
                    if region.get("inferred"):
                        updated.append(region)
                        continue
                    x1, y1, x2, y2 = region["rect"]
                    crop = img_bgr[y1:y2, x1:x2].copy()
                    if crop.size == 0:
                        updated.append(region)
                        continue
                    results = model.predict(
                        crop,
                        conf=p["conf"],
                        iou=p["iou"],
                        device=device,
                        verbose=False,
                        imgsz=p["imgsz"],
                    )
                    mask_vis = _build_mask_overlay(crop, results)
                    n_inst = len(results[0].masks) if results[0].masks is not None else 0
                    region = dict(region)
                    region["mask_vis"] = mask_vis
                    region["inferred"] = True
                    region["n_inst"] = n_inst
                    updated.append(region)
                    self.log_signal.emit(
                        f"区域 #{region['id']}: 预测 {n_inst} 个实例", "green"
                    )
                    self.progress_signal.emit(int((i + 1) / total * 100))
                self.finished_signal.emit(True, updated)
            except Exception as e:
                self.log_signal.emit(f"框选识别出错: {e}\n{traceback.format_exc()}", "red")
                self.finished_signal.emit(False, self.regions)

    class SinglePredictThread(QThread):
        log_signal = Signal(str, str)
        progress_signal = Signal(int)
        result_signal = Signal(dict)
        finished_signal = Signal(bool)

        def __init__(self, params):
            super().__init__()
            self.params = params
            self.running = True
            self.mutex = QMutex()

        def run(self):
            try:
                p = self.params
                mode = p.get("mode", "kml")
                model_path = p["model_path"]
                out_dir = Path(p["output_dir"])
                work_dir = out_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                work_dir.mkdir(parents=True, exist_ok=True)

                self.progress_signal.emit(5)
                self.log_signal.emit(f"输出工作目录: {work_dir}", "blue")
                self.log_signal.emit(f"模式: {'影像直测' if mode == 'image' else 'KML 渲染'}", "blue")

                labels = []
                labels_vis = None

                if mode == "kml":
                    kml_path = Path(p["kml_path"])
                    qgis_py = p.get("qgis_python") or discover_qgis_python()
                    if not qgis_py or not os.path.isfile(qgis_py):
                        raise RuntimeError(
                            "未找到 QGIS 自带 Python。请设置 QGIS_PREFIX_PATH 或创建 qgis_prefix_path.txt"
                        )
                    self.log_signal.emit(f"QGIS Python: {qgis_py}", "blue")

                    render_data = run_kml_render(
                        qgis_py, kml_path, work_dir,
                        p["class_id"], p["image_size"], p["scale"],
                        lambda msg, color: self.log_signal.emit(msg, color),
                    )
                    img_path = render_data["image"]
                    lbl_path = render_data["label"]
                    stem = render_data.get("name", kml_path.stem)
                    self.log_signal.emit(
                        f"渲染完成: {img_path}，标注行数 {render_data.get('n_labels', '?')}", "green"
                    )
                    self.progress_signal.emit(35)

                    if not self.running:
                        self.finished_signal.emit(False)
                        return

                    img_bgr = imread_unicode(img_path)
                    if img_bgr is None:
                        raise RuntimeError(f"无法读取渲染图片: {img_path}")

                    labels = parse_label_file(lbl_path)
                    class_names = p.get("class_names") or [f"class_{i}" for i in range(10)]
                    labels_vis = draw_labels_on_image(img_bgr.copy(), labels, class_names, alpha=0.35)
                else:
                    img_path = p["image_path"]
                    stem = Path(img_path).stem
                    self.log_signal.emit(f"读取影像: {img_path}", "blue")
                    img_bgr = imread_unicode(img_path)
                    if img_bgr is None:
                        raise RuntimeError(f"无法读取影像文件: {img_path}")
                    self.log_signal.emit(
                        f"影像尺寸: {img_bgr.shape[1]}x{img_bgr.shape[0]}", "blue"
                    )
                    self.progress_signal.emit(35)

                self.progress_signal.emit(50)

                if not self.running:
                    self.finished_signal.emit(False)
                    return

                self.log_signal.emit(f"加载模型: {model_path}", "blue")
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self.log_signal.emit(f"推理设备: {device.upper()}", "blue")

                model = YOLO(model_path)
                results = model.predict(
                    img_bgr,
                    conf=p["conf"],
                    iou=p["iou"],
                    device=device,
                    verbose=False,
                    imgsz=p["imgsz"],
                )
                r = results[0]
                self.progress_signal.emit(80)

                n_pred = len(r.boxes) if r.boxes is not None else 0
                pred_plot = r.plot()
                pred_vis = img_bgr.copy() if pred_plot is None else pred_plot.copy()

                self.progress_signal.emit(90)

                pred_out = work_dir / f"{stem}_pred_vis.jpg"
                imwrite_unicode(str(pred_out), pred_vis)

                result_data = {
                    "pred_vis": pred_vis,
                    "work_dir": str(work_dir),
                    "image_path": img_path,
                }

                if labels_vis is not None:
                    compare_vis = stack_compare(labels_vis, pred_vis)
                    labels_out = work_dir / f"{stem}_labels_vis.jpg"
                    compare_out = work_dir / f"{stem}_compare.jpg"
                    imwrite_unicode(str(labels_out), labels_vis)
                    imwrite_unicode(str(compare_out), compare_vis)
                    result_data["labels_vis"] = labels_vis
                    result_data["compare_vis"] = compare_vis
                    result_data["label_path"] = lbl_path
                    self.log_signal.emit(
                        f"推理完成: 真值 {len(labels)} 个实例，预测 {n_pred} 个实例", "green"
                    )
                    self.log_signal.emit(f"已保存: {compare_out}", "blue")
                else:
                    self.log_signal.emit(
                        f"推理完成: 预测 {n_pred} 个实例（影像直测模式，无真值对照）", "green"
                    )
                    self.log_signal.emit(f"已保存: {pred_out}", "blue")

                self.progress_signal.emit(100)
                self.result_signal.emit(result_data)
                self.finished_signal.emit(True)

            except Exception as e:
                self.log_signal.emit(f"出错: {e}\n{traceback.format_exc()}", "red")
                self.finished_signal.emit(False)

        def stop(self):
            self.mutex.lock()
            self.running = False
            self.mutex.unlock()

    class SinglePredictDashboard(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.worker = None
            self._roi_worker = None
            self._vis_cache = {}
            self._roi_img_bgr = None
            self._roi_img_path = None
            self._roi_regions = []
            self._roi_work_dir = None
            self.initUI()

        def initUI(self):
            self.setWindowTitle("单要素验证（KML → 推理掩码）")
            self.setGeometry(80, 80, 1400, 900)

            main_widget = QtWidgets.QWidget()
            self.setCentralWidget(main_widget)
            layout = QtWidgets.QHBoxLayout(main_widget)

            left_panel = self._build_left_panel()
            self._left_scroll = QtWidgets.QScrollArea()
            self._left_scroll.setWidget(left_panel)
            self._left_scroll.setWidgetResizable(True)
            self._left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            layout.addWidget(self._left_scroll, stretch=1)
            layout.addWidget(self._build_right_panel(), stretch=3)

            self._build_nav_menu()

            self.setStyleSheet("""
            QGroupBox { font-weight: bold; border: 1px solid #dcdcdc;
                        border-radius: 6px; margin-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px;
                               padding: 0 4px; }
            """)

        def _build_nav_menu(self):
            nav_menu = self.menuBar().addMenu("导航")
            for name in self._nav_anchors:
                action = nav_menu.addAction(name)
                action.triggered.connect(lambda checked, n=name: self._scroll_to_section(n))

        def _scroll_to_section(self, name):
            widget = self._nav_anchors.get(name)
            if widget is None:
                return
            self._left_scroll.ensureWidgetVisible(widget, 0, 10)

        def _proxy_hint_label(self):
            lbl = QtWidgets.QLabel(PROXY_HINT)
            lbl.setWordWrap(True)
            f = QtGui.QFont()
            f.setPointSize(9)
            lbl.setFont(f)
            lbl.setStyleSheet("color: #dc2626;")
            return lbl

        def _imgsz_hint_label(self):
            lbl = QtWidgets.QLabel(IMGSZ_HINT)
            lbl.setWordWrap(True)
            f = QtGui.QFont()
            f.setPointSize(9)
            lbl.setFont(f)
            lbl.setStyleSheet("color: #64748b;")
            return lbl

        def _build_left_panel(self):
            container = QtWidgets.QWidget()
            v = QtWidgets.QVBoxLayout(container)
            form = QtWidgets.QFormLayout()

            self.kml_edit = QtWidgets.QLineEdit()
            kml_btn = QtWidgets.QPushButton("浏览...")
            kml_row = QtWidgets.QHBoxLayout()
            kml_row.addWidget(self.kml_edit)
            kml_row.addWidget(kml_btn)
            kml_btn.clicked.connect(lambda: self._browse_file(self.kml_edit, "KML (*.kml)"))

            self.image_edit = QtWidgets.QLineEdit()
            self.image_edit.setPlaceholderText("直接用影像测试模型，与 KML 二选一")
            image_btn = QtWidgets.QPushButton("浏览...")
            image_row = QtWidgets.QHBoxLayout()
            image_row.addWidget(self.image_edit)
            image_row.addWidget(image_btn)
            image_btn.clicked.connect(
                lambda: self._browse_file(self.image_edit, "影像 (*.tif *.tiff *.png *.jpg *.jpeg)"))

            self.model_edit = QtWidgets.QLineEdit()
            model_btn = QtWidgets.QPushButton("浏览...")
            model_row = QtWidgets.QHBoxLayout()
            model_row.addWidget(self.model_edit)
            model_row.addWidget(model_btn)
            model_btn.clicked.connect(lambda: self._browse_file(self.model_edit, "模型 (*.pt)"))

            self.class_file_edit = QtWidgets.QLineEdit()
            class_btn = QtWidgets.QPushButton("浏览...")
            class_row = QtWidgets.QHBoxLayout()
            class_row.addWidget(self.class_file_edit)
            class_row.addWidget(class_btn)
            class_btn.clicked.connect(
                lambda: self._browse_file(self.class_file_edit, "文本 (*.txt *.yaml *.yml)"))

            self.qgis_py_edit = QtWidgets.QLineEdit()
            self.qgis_py_edit.setText(discover_qgis_python() or "")
            self.qgis_py_edit.setPlaceholderText("留空则自动探测 QGIS Python")
            qgis_btn = QtWidgets.QPushButton("浏览...")
            qgis_row = QtWidgets.QHBoxLayout()
            qgis_row.addWidget(self.qgis_py_edit)
            qgis_row.addWidget(qgis_btn)
            qgis_btn.clicked.connect(lambda: self._browse_file(self.qgis_py_edit, "Python (*.exe)"))

            self.class_id_spin = NoWheelSpinBox()
            self.class_id_spin.setRange(0, 99)
            self.class_id_spin.setValue(0)

            self.image_size_spin = NoWheelSpinBox()
            self.image_size_spin.setRange(320, 4096)
            self.image_size_spin.setSingleStep(64)
            self.image_size_spin.setValue(DEFAULT_RENDER_SIZE)
            self.image_size_spin.setToolTip(
                "QGIS 导出卫星图边长（像素），默认 1280"
            )

            self.scale_spin = NoWheelDoubleSpinBox()
            self.scale_spin.setRange(0.5, 6.0)
            self.scale_spin.setSingleStep(0.1)
            self.scale_spin.setValue(3.50)

            self.imgsz_spin = NoWheelSpinBox()
            self.imgsz_spin.setRange(320, 4096)
            self.imgsz_spin.setSingleStep(64)
            self.imgsz_spin.setValue(DEFAULT_INFER_IMGSZ)
            self.imgsz_spin.setToolTip(
                "须与 train_gui.py 训练时的 imgsz 一致（例：训练 640 → 此处 640）"
            )

            self.conf_spin = NoWheelDoubleSpinBox()
            self.conf_spin.setRange(0.01, 0.99)
            self.conf_spin.setSingleStep(0.05)
            self.conf_spin.setValue(0.25)

            self.iou_spin = NoWheelDoubleSpinBox()
            self.iou_spin.setRange(0.01, 0.99)
            self.iou_spin.setSingleStep(0.05)
            self.iou_spin.setValue(0.50)

            out_default = Path(__file__).resolve().parent / OUTPUT_DIRNAME
            try:
                out_default.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            self.output_dir_edit = QtWidgets.QLineEdit(str(out_default.absolute()))
            self.output_dir_edit.setReadOnly(True)
            out_btn = QtWidgets.QPushButton("更改...")
            out_row = QtWidgets.QHBoxLayout()
            out_row.addWidget(self.output_dir_edit, stretch=1)
            out_row.addWidget(out_btn)
            out_btn.clicked.connect(self._select_output_dir)

            ref_btn = kml_btn

            self._render_widgets = [
                self.qgis_py_edit, qgis_btn,
                self.class_id_spin, self.image_size_spin, self.scale_spin,
            ]
            self.kml_edit.textChanged.connect(self._on_kml_text_changed)
            self.image_edit.textChanged.connect(self._on_image_text_changed)

            self._nav_anchors = {}

            self._nav_anchors["输入"] = self._title("输入")
            form.addRow(self._nav_anchors["输入"])
            form.addRow(self._field_label("单要素测试KML", ref_btn), kml_row)
            form.addRow(self._field_label("影像文件", ref_btn), image_row)
            form.addRow(self._field_label("模型权重 (.pt)", ref_btn), model_row)
            form.addRow(self._field_label("类别文件（可选）", ref_btn), class_row)
            form.addRow(self._field_label("QGIS Python", ref_btn), qgis_row)

            self._nav_anchors["渲染"] = self._title("渲染(仅供KML测试模式使用)")
            form.addRow(self._nav_anchors["渲染"])
            form.addRow(self._proxy_hint_label())
            form.addRow(self._field_label("标注类别 ID", ref_btn), self.class_id_spin)
            form.addRow(self._field_label("输出图像尺寸", ref_btn), self.image_size_spin)
            form.addRow(self._field_label("extent 缩放", ref_btn), self.scale_spin)

            self._nav_anchors["推理"] = self._title("推理")
            form.addRow(self._nav_anchors["推理"])
            form.addRow(self._imgsz_hint_label())
            form.addRow(self._field_label("推理 imgsz", ref_btn), self.imgsz_spin)
            form.addRow(self._field_label("置信度 (conf)", ref_btn), self.conf_spin)
            form.addRow(self._field_label("推理 IoU", ref_btn), self.iou_spin)

            self._nav_anchors["输出"] = self._title("输出")
            form.addRow(self._nav_anchors["输出"])
            form.addRow(self._field_label("输出目录", ref_btn), out_row)

            hint = QtWidgets.QLabel(
                "有两种模式：\n"
                "（1）上传单要素KML以测试模型。可以进行真值标注与模型识别结果的对比，"
                "对于要素太小的情况下可以调整缩放级别进行较好的识别（推荐extent缩放指数：2.8）\n"
                "（2）上传影像图进行识别。此方式如果要素足够大，则可直接识别；"
                "但是如果要素过小，只能通过框选推理后合并进行识别，无法使用缩放功能"
            )
            hint.setWordWrap(True)
            form.addRow(hint)

            v.addLayout(form)

            log_group = QtWidgets.QGroupBox("日志")
            self.log_text = QtWidgets.QTextEdit()
            self.log_text.setReadOnly(True)
            log_layout = QtWidgets.QVBoxLayout(log_group)
            log_layout.addWidget(self.log_text)
            v.addWidget(log_group)

            return container

        def _build_right_panel(self):
            container = QtWidgets.QWidget()
            v = QtWidgets.QVBoxLayout(container)

            preview_group = QtWidgets.QGroupBox("可视化")
            self.tabs = QtWidgets.QTabWidget()
            self.tab_labels = QtWidgets.QLabel("")
            self.tab_pred = QtWidgets.QLabel("运行后将显示模型预测掩码")
            self.tab_compare = QtWidgets.QLabel("运行后将显示左右对照")
            self._scroll_for_label = {}

            for lbl, name in (
                (self.tab_labels, "真值标注 (labels)"),
                (self.tab_pred, "模型预测 (pred)"),
                (self.tab_compare, "对照 (labels | pred)"),
            ):
                lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                if lbl.text():
                    lbl.setStyleSheet("border: 1px solid gray; background-color: #f7f7f7;")
                scroll = QtWidgets.QScrollArea()
                scroll.setWidget(lbl)
                scroll.setWidgetResizable(False)
                scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._scroll_for_label[lbl] = scroll
                self.tabs.addTab(scroll, name)

            self._roi_tab_index = self.tabs.count()
            roi_tab = QtWidgets.QWidget()
            roi_layout = QtWidgets.QVBoxLayout(roi_tab)
            roi_hint = QtWidgets.QLabel(
                "左键拖拽框选区域 | 中键平移 | 滚轮缩放 | 右键删除框"
            )
            roi_hint.setStyleSheet("color: #64748b;")
            roi_layout.addWidget(roi_hint)

            self.roi_canvas = RectSelectGraphicsView()
            roi_layout.addWidget(self.roi_canvas, stretch=1)

            roi_btn_row = QtWidgets.QHBoxLayout()
            self.roi_infer_btn = QtWidgets.QPushButton("识别")
            self.roi_merge_btn = QtWidgets.QPushButton("合并")
            self.roi_clear_btn = QtWidgets.QPushButton("清除框选")
            self.roi_infer_btn.setToolTip("对未识别的框选区域逐个推理")
            self.roi_merge_btn.setToolTip("将所有已识别区域的掩码叠加回大图")
            roi_btn_row.addWidget(self.roi_infer_btn)
            roi_btn_row.addWidget(self.roi_merge_btn)
            roi_btn_row.addWidget(self.roi_clear_btn)
            roi_layout.addLayout(roi_btn_row)

            self.tabs.addTab(roi_tab, "框选推理（小目标识别不出来使用）")

            self.roi_canvas.rect_added.connect(self._on_roi_rect_added)
            self.roi_canvas.rect_removed.connect(self._on_roi_rect_removed)
            self.roi_infer_btn.clicked.connect(self._roi_infer)
            self.roi_merge_btn.clicked.connect(self._roi_merge)
            self.roi_clear_btn.clicked.connect(self._roi_clear)

            preview_layout = QtWidgets.QVBoxLayout(preview_group)
            preview_layout.addWidget(self.tabs)
            v.addWidget(preview_group, stretch=5)

            self.progress_bar = QtWidgets.QProgressBar()
            v.addWidget(self.progress_bar)

            btn_widget = QtWidgets.QWidget()
            btn_layout = QtWidgets.QHBoxLayout(btn_widget)
            self.start_btn = QtWidgets.QPushButton("开始测试")
            self.stop_btn = QtWidgets.QPushButton("停止")
            self.open_dir_btn = QtWidgets.QPushButton("打开结果目录")
            self.stop_btn.setEnabled(False)
            self.open_dir_btn.setEnabled(False)
            btn_layout.addWidget(self.start_btn)
            btn_layout.addWidget(self.stop_btn)
            btn_layout.addWidget(self.open_dir_btn)
            v.addWidget(btn_widget)

            self.start_btn.clicked.connect(self.start_test)
            self.stop_btn.clicked.connect(self.stop_test)
            self.open_dir_btn.clicked.connect(self.open_result_dir)

            return container

        def _title(self, text):
            lbl = QtWidgets.QLabel(text)
            f = QtGui.QFont()
            f.setPointSize(11)
            f.setBold(True)
            lbl.setFont(f)
            lbl.setObjectName("sectionTitle")
            lbl.setStyleSheet(
                "QLabel#sectionTitle {"
                "  color: #0a0a0a; font-weight: 700; margin-top: 12px; margin-bottom: 4px;"
                "  padding: 6px 4px 6px 2px; border-left: 4px solid #2563eb;"
                "  border-bottom: 1px solid #d0d7de; background-color: #f0f4f8;"
                "}"
            )
            return lbl

        def _field_label(self, text, ref_btn):
            lbl = QtWidgets.QLabel(text)
            lbl.setFont(ref_btn.font())
            c = ref_btn.palette().color(QtGui.QPalette.ColorRole.ButtonText)
            lbl.setStyleSheet(f"QLabel {{ color: {c.name(QtGui.QColor.NameFormat.HexRgb)}; }}")
            return lbl

        def _on_kml_text_changed(self, text):
            if text.strip() and self.image_edit.text().strip():
                self.image_edit.clear()
            self._update_mode_state()

        def _on_image_text_changed(self, text):
            if text.strip() and self.kml_edit.text().strip():
                self.kml_edit.clear()
            self._load_roi_image_from_path()

        def _update_mode_state(self):
            is_image_mode = bool(self.image_edit.text().strip())
            for w in self._render_widgets:
                w.setEnabled(not is_image_mode)
            roi_enabled = is_image_mode and self._roi_img_bgr is not None
            self.tabs.setTabEnabled(self._roi_tab_index, is_image_mode)
            self.roi_infer_btn.setEnabled(roi_enabled)
            self.roi_merge_btn.setEnabled(roi_enabled)
            self.roi_clear_btn.setEnabled(roi_enabled)
            self.roi_canvas.setEnabled(is_image_mode)

        def _load_roi_image_from_path(self):
            path = self.image_edit.text().strip()
            if not path or not Path(path).exists():
                self._roi_img_bgr = None
                self._roi_img_path = None
                self._roi_regions = []
                self.roi_canvas.clear_selections()
                self._update_mode_state()
                return
            img = imread_unicode(path)
            if img is None:
                self.append_log(f"框选画布：无法读取影像 {path}", "red")
                return
            self._roi_img_bgr = img
            self._roi_img_path = path
            self._roi_regions = []
            self.roi_canvas.load_image_bgr(img)
            self.append_log(
                f"框选画布已加载: {Path(path).name} ({img.shape[1]}x{img.shape[0]})", "blue"
            )
            self._update_mode_state()

        def _on_roi_rect_added(self, rect_tuple):
            x1, y1, x2, y2 = rect_tuple
            index = max([r["id"] for r in self._roi_regions], default=0) + 1
            self._roi_regions.append({
                "id": index,
                "rect": (x1, y1, x2, y2),
                "inferred": False,
                "mask_vis": None,
                "n_inst": 0,
            })
            self.append_log(f"已添加框选区域 #{index}: ({x1},{y1})-({x2},{y2})", "gray")

        def _on_roi_rect_removed(self, index):
            self._roi_regions = [r for r in self._roi_regions if r["id"] != index]
            self.append_log(f"已删除框选区域 #{index}", "gray")

        def _roi_clear(self):
            self._roi_regions = []
            self.roi_canvas.clear_selections()
            self.append_log("已清除所有框选区域", "orange")

        def _roi_infer(self):
            if self._roi_img_bgr is None:
                QtWidgets.QMessageBox.warning(self, "框选推理", "请先选择影像文件")
                return
            model_path = self.model_edit.text().strip()
            if not model_path or not Path(model_path).exists():
                QtWidgets.QMessageBox.warning(self, "框选推理", "模型文件不存在")
                return
            if not self._roi_regions:
                QtWidgets.QMessageBox.warning(self, "框选推理", "请先框选至少一个区域")
                return
            pending = [r for r in self._roi_regions if not r.get("inferred")]
            if not pending:
                QtWidgets.QMessageBox.information(self, "框选推理", "所有区域已识别，无需重复推理")
                return

            out_dir = Path(self.output_dir_edit.text().strip())
            self._roi_work_dir = out_dir / f"roi_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self._roi_work_dir.mkdir(parents=True, exist_ok=True)

            params = {
                "img_bgr": self._roi_img_bgr,
                "model_path": model_path,
                "conf": self.conf_spin.value(),
                "iou": self.iou_spin.value(),
                "imgsz": self.imgsz_spin.value(),
            }
            self.progress_bar.setValue(0)
            self.roi_infer_btn.setEnabled(False)
            self.roi_merge_btn.setEnabled(False)
            self.append_log(f"开始框选识别，待处理 {len(pending)} 个区域", "blue")

            self._roi_worker = RoiInferThread(params, list(self._roi_regions))
            self._roi_worker.log_signal.connect(self.append_log)
            self._roi_worker.progress_signal.connect(self.progress_bar.setValue)
            self._roi_worker.finished_signal.connect(self._on_roi_infer_finished)
            self._roi_worker.start()

        def _on_roi_infer_finished(self, success, regions):
            self._roi_regions = regions
            if success:
                for r in self._roi_regions:
                    if r.get("inferred"):
                        self.roi_canvas.mark_inferred(r["id"])
            self.roi_infer_btn.setEnabled(True)
            self.roi_merge_btn.setEnabled(self._roi_img_bgr is not None)
            self.append_log("框选识别完成" if success else "框选识别失败",
                           "green" if success else "red")

        def _roi_merge(self):
            if self._roi_img_bgr is None:
                QtWidgets.QMessageBox.warning(self, "框选推理", "请先选择影像文件")
                return
            inferred = [r for r in self._roi_regions if r.get("inferred") and r.get("mask_vis") is not None]
            if not inferred:
                QtWidgets.QMessageBox.warning(self, "框选推理", "没有已识别的区域，请先点击「识别」")
                return

            img_bgr = self._roi_img_bgr.copy()
            overlay = np.zeros_like(img_bgr)
            total_inst = 0
            for region in inferred:
                x1, y1, x2, y2 = region["rect"]
                mask_vis = region["mask_vis"]
                ch, cw = y2 - y1, x2 - x1
                if mask_vis.shape[0] != ch or mask_vis.shape[1] != cw:
                    mask_vis = cv2.resize(mask_vis, (cw, ch), interpolation=cv2.INTER_LINEAR)
                roi_slice = overlay[y1:y2, x1:x2]
                has_mask = np.any(mask_vis > 0, axis=2)
                roi_slice[has_mask] = mask_vis[has_mask]
                overlay[y1:y2, x1:x2] = roi_slice
                total_inst += region.get("n_inst", 0)

            merged = cv2.addWeighted(img_bgr, 0.65, overlay, 0.35, 0)

            if self._roi_work_dir is None:
                out_dir = Path(self.output_dir_edit.text().strip())
                self._roi_work_dir = out_dir / f"roi_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                self._roi_work_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(self._roi_img_path).stem if self._roi_img_path else "merged"
            merge_out = self._roi_work_dir / f"{stem}_roi_merged.jpg"
            imwrite_unicode(str(merge_out), merged)

            self._vis_cache = {
                "pred_vis": merged,
                "work_dir": str(self._roi_work_dir),
                "image_path": self._roi_img_path,
            }
            self._show_image(self.tab_pred, merged)
            self.tabs.setCurrentIndex(1)
            self.open_dir_btn.setEnabled(True)
            self.append_log(
                f"合并完成: {len(inferred)} 个区域, 共 {total_inst} 个实例", "green"
            )
            self.append_log(f"已保存: {merge_out}", "blue")

        def _browse_file(self, target, filter_str):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择文件", "", filter_str)
            if path:
                target.setText(path)

        def _select_output_dir(self):
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录")
            if folder:
                self.output_dir_edit.setText(folder)

        def append_log(self, message, color="black"):
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {message}")
            self.log_text.moveCursor(QTextCursor.MoveOperation.End)
            self.log_text.setTextColor(QtGui.QColor(color))
            self.log_text.insertPlainText(f"[{ts}] {message}\n")
            self.log_text.ensureCursorVisible()

        def _load_class_names(self, model_path):
            cf = self.class_file_edit.text().strip()
            names = load_class_names(cf) if cf else None
            if names:
                return names
            try:
                m = YOLO(model_path)
                names = m.names
                if isinstance(names, dict):
                    max_id = max(names.keys()) if names else 0
                    return [names.get(i, f"class_{i}") for i in range(max_id + 1)]
                return list(names)
            except Exception:
                return ["class_0"]

        def _preview_target_size(self, label_widget):
            scroll = self._scroll_for_label.get(label_widget)
            if scroll is None:
                return 960, 720
            vp = scroll.viewport().size()
            # 留边距，确保整图落在可视区域内
            return max(160, vp.width() - 24), max(160, vp.height() - 24)

        def _show_image(self, label_widget, bgr_img):
            pix = cv2_to_qpixmap(bgr_img)
            tw, th = self._preview_target_size(label_widget)
            pix = pix.scaled(
                tw, th,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            label_widget.setPixmap(pix)
            label_widget.setFixedSize(pix.size())
            label_widget.setText("")

        def _refresh_preview_images(self):
            if not self._vis_cache:
                return
            mapping = (
                (self.tab_labels, "labels_vis"),
                (self.tab_pred, "pred_vis"),
                (self.tab_compare, "compare_vis"),
            )
            for lbl, key in mapping:
                img = self._vis_cache.get(key)
                if img is not None:
                    self._show_image(lbl, img)

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self._refresh_preview_images()

        def start_test(self):
            kml = self.kml_edit.text().strip()
            img_file = self.image_edit.text().strip()
            model_path = self.model_edit.text().strip()

            has_kml = bool(kml) and Path(kml).exists()
            has_img = bool(img_file) and Path(img_file).exists()

            errs = []
            if not has_kml and not has_img:
                errs.append("请填写「单要素测试KML」或「影像文件」中的一个")
            if kml and not has_kml:
                errs.append("KML 文件不存在")
            if img_file and not has_img:
                errs.append("影像文件不存在")
            if not model_path or not Path(model_path).exists():
                errs.append("模型文件不存在")
            if errs:
                QtWidgets.QMessageBox.warning(self, "输入检查", "\n".join(errs))
                return

            class_names = self._load_class_names(model_path)
            self.append_log(f"类别: {class_names}", "blue")

            mode = "image" if has_img else "kml"
            params = {
                "mode": mode,
                "kml_path": kml if mode == "kml" else None,
                "image_path": img_file if mode == "image" else None,
                "model_path": model_path,
                "output_dir": self.output_dir_edit.text().strip(),
                "qgis_python": self.qgis_py_edit.text().strip() or None,
                "class_id": self.class_id_spin.value(),
                "image_size": self.image_size_spin.value(),
                "scale": self.scale_spin.value(),
                "imgsz": self.imgsz_spin.value(),
                "conf": self.conf_spin.value(),
                "iou": self.iou_spin.value(),
                "class_names": class_names,
            }

            self.progress_bar.setValue(0)
            self.open_dir_btn.setEnabled(False)
            self._vis_cache = {}

            self.worker = SinglePredictThread(params)
            self.worker.log_signal.connect(self.append_log)
            self.worker.progress_signal.connect(self.progress_bar.setValue)
            self.worker.result_signal.connect(self._on_result)
            self.worker.finished_signal.connect(self._on_finished)
            self.worker.start()

            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)

        def stop_test(self):
            if self.worker:
                self.worker.stop()
                self.append_log("正在停止...", "orange")
                self.stop_btn.setEnabled(False)

        def _on_result(self, data):
            self._vis_cache = data
            self._refresh_preview_images()
            QtCore.QTimer.singleShot(0, self._refresh_preview_images)
            if "compare_vis" in data:
                self.tabs.setCurrentIndex(2)
            else:
                self.tabs.setCurrentIndex(1)
            self.open_dir_btn.setEnabled(True)

        def _on_finished(self, success):
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.append_log("单要素验证完成" if success else "单要素验证失败",
                           "green" if success else "red")

        def open_result_dir(self):
            work_dir = self._vis_cache.get("work_dir")
            if not work_dir or not Path(work_dir).exists():
                return
            if sys.platform == "win32":
                os.startfile(work_dir)
            elif sys.platform == "darwin":
                subprocess.run(["open", work_dir], check=False)
            else:
                subprocess.run(["xdg-open", work_dir], check=False)

        def closeEvent(self, event):
            if self.worker and self.worker.isRunning():
                self.worker.stop()
                self.worker.wait(3000)
            if self._roi_worker and self._roi_worker.isRunning():
                self._roi_worker.wait(3000)
            event.accept()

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
    window = SinglePredictDashboard()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    if "--qgis-render" in sys.argv:
        _qgis_render_worker_main()
    else:
        _launch_gui()
