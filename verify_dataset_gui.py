# -*- coding: utf-8 -*-
"""
数据集标注验证工具 (GUI)
将 YOLO 格式的分割/检测标注可视化叠加在图片上，生成类似 val_batch_labels.jpg 的验证图。

用法:
    python verify_dataset.py
"""

import os
import sys
import math
from pathlib import Path
from random import Random
from datetime import datetime

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from PySide6 import QtWidgets, QtGui, QtCore
from PySide6.QtCore import Qt, Signal, QThread
from PySide6.QtGui import QPixmap, QImage, QIcon

import cv2
import numpy as np


COLORS = [
    (255, 56, 56),    (255, 157, 151), (255, 112, 31),  (255, 178, 29),
    (207, 210, 49),   (72, 249, 10),   (146, 204, 23),  (61, 219, 134),
    (26, 147, 52),    (0, 212, 187),   (44, 153, 168),  (0, 194, 255),
    (52, 69, 147),    (100, 115, 255), (0, 24, 236),    (132, 56, 255),
    (82, 0, 133),     (203, 56, 255),  (255, 149, 200), (255, 55, 199),
]


def get_color(class_id):
    return COLORS[class_id % len(COLORS)]


def imread_unicode(filepath):
    """cv2.imread 的中文路径兼容版本。"""
    data = np.fromfile(str(filepath), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def imwrite_unicode(filepath, img, params=None):
    """cv2.imwrite 的中文路径兼容版本。"""
    ext = Path(filepath).suffix if Path(filepath).suffix else '.jpg'
    encode_params = params or []
    success, buf = cv2.imencode(ext, img, encode_params)
    if success:
        buf.tofile(str(filepath))
    return success


def parse_label_file(label_path):
    labels = []
    if not os.path.exists(label_path):
        return labels
    with open(label_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            try:
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                continue
            if len(coords) == 4:
                labels.append(('bbox', class_id, coords))
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                labels.append(('segment', class_id, coords))
    return labels


def draw_labels_on_image(img, labels, class_names=None, alpha=0.4):
    h, w = img.shape[:2]
    overlay = img.copy()

    for label_type, class_id, coords in labels:
        color = get_color(class_id)
        if label_type == 'segment':
            points = []
            for i in range(0, len(coords), 2):
                px = int(coords[i] * w)
                py = int(coords[i + 1] * h)
                points.append([px, py])
            pts = np.array(points, dtype=np.int32)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)
        elif label_type == 'bbox':
            cx, cy, bw, bh = coords
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    for label_type, class_id, coords in labels:
        color = get_color(class_id)
        name = class_names[class_id] if class_names and class_id < len(class_names) else f"cls_{class_id}"
        if label_type == 'segment':
            px = int(coords[0] * w)
            py = int(coords[1] * h)
        else:
            cx, cy, bw, bh = coords
            px = int((cx - bw / 2) * w)
            py = int((cy - bh / 2) * h) - 5

        font_scale = max(0.4, min(h, w) / 1200)
        thickness = max(1, int(font_scale * 2))
        (tw, th_t), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(img, (px, py - th_t - 4), (px + tw + 2, py + 2), color, -1)
        cv2.putText(img, name, (px + 1, py - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return img


def create_mosaic(images, grid_cols=None, cell_size=640):
    n = len(images)
    if n == 0:
        return np.zeros((cell_size, cell_size, 3), dtype=np.uint8)
    if grid_cols is None:
        grid_cols = int(math.ceil(math.sqrt(n)))
    grid_rows = int(math.ceil(n / grid_cols))
    mosaic = np.full((grid_rows * cell_size, grid_cols * cell_size, 3), 114, dtype=np.uint8)
    for idx, img in enumerate(images):
        row = idx // grid_cols
        col = idx % grid_cols
        h, w = img.shape[:2]
        scale = min(cell_size / w, cell_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        y_offset = row * cell_size + (cell_size - new_h) // 2
        x_offset = col * cell_size + (cell_size - new_w) // 2
        mosaic[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return mosaic


def find_image_label_pairs(images_dir, labels_dir):
    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    pairs = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in img_exts:
            continue
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            pairs.append((img_path, label_path))
    return pairs


def load_class_names(class_file):
    if not class_file or not os.path.exists(class_file):
        return None
    with open(class_file, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def cv2_to_qpixmap(cv_img):
    h, w, ch = cv_img.shape
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    bytes_per_line = ch * w
    q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(q_img.copy())


class VerifyWorker(QThread):
    progress = Signal(str)
    finished = Signal(object, str)

    def __init__(self, params):
        super().__init__()
        self.params = params

    def run(self):
        p = self.params
        images_path = Path(p['images_dir'])
        labels_path = Path(p['labels_dir'])
        class_names = load_class_names(p.get('class_file'))
        alpha = p.get('alpha', 0.4)
        num = p.get('num', 16)
        cell_size = p.get('cell_size', 640)
        cols = p.get('cols')
        seed = p.get('seed', 42)
        shuffle = p.get('shuffle', True)

        pairs = find_image_label_pairs(images_path, labels_path)
        if not pairs:
            self.progress.emit("未找到匹配的图片-标注文件对")
            self.finished.emit(None, "")
            return

        self.progress.emit(f"找到 {len(pairs)} 对图片-标注文件")

        if shuffle:
            rng = Random(seed)
            selected = rng.sample(pairs, min(num, len(pairs)))
        else:
            selected = pairs[:num]

        self.progress.emit(f"正在处理 {len(selected)} 张图片...")

        annotated_images = []
        total_labels = 0

        for i, (img_path, label_path) in enumerate(selected):
            img = imread_unicode(img_path)
            if img is None:
                self.progress.emit(f"  跳过: {img_path.name}")
                continue
            labels = parse_label_file(str(label_path))
            total_labels += len(labels)
            annotated = draw_labels_on_image(img, labels, class_names, alpha)
            annotated_images.append(annotated)
            if (i + 1) % 4 == 0:
                self.progress.emit(f"  已处理 {i + 1}/{len(selected)}")

        if not annotated_images:
            self.progress.emit("没有有效图片")
            self.finished.emit(None, "")
            return

        self.progress.emit("正在生成马赛克图...")
        mosaic = create_mosaic(annotated_images, grid_cols=cols, cell_size=cell_size)

        output_path = p.get('output', '')
        if output_path:
            imwrite_unicode(output_path, mosaic, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.progress.emit(f"已保存: {output_path}")

        info = (f"图片数: {len(annotated_images)} | 标注总数: {total_labels} | "
                f"尺寸: {mosaic.shape[1]}x{mosaic.shape[0]}")
        self.progress.emit(info)
        self.finished.emit(mosaic, output_path)


class ImagePreview(QtWidgets.QLabel):
    """可缩放的图片预览控件。"""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(400, 300)
        self.setStyleSheet("background-color: #2b2b2b; border: 1px solid #555;")
        self.setText("预览区域\n\n选择图片和标注目录后点击「生成验证图」")
        self.setWordWrap(True)
        self._pixmap = None

    def set_image(self, pixmap):
        self._pixmap = pixmap
        self._fit_pixmap()

    def _fit_pixmap(self):
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_pixmap()


class VerifyDatasetGUI(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("数据集标注验证工具")
        self.setMinimumSize(1000, 700)
        self.worker = None
        self._last_mosaic = None
        self._pairs = []
        self._current_idx = 0
        self._class_names = None

        self._build_ui()
        self._load_settings()

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)

        # === 左侧控制面板 ===
        left_panel = QtWidgets.QWidget()
        left_panel.setFixedWidth(360)
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # --- 路径设置 ---
        path_group = QtWidgets.QGroupBox("路径设置")
        path_form = QtWidgets.QFormLayout(path_group)

        self.images_edit = QtWidgets.QLineEdit()
        self.images_edit.setPlaceholderText("选择图片文件夹...")
        btn_images = QtWidgets.QPushButton("浏览")
        btn_images.setFixedWidth(50)
        btn_images.clicked.connect(self._browse_images)
        row_images = QtWidgets.QHBoxLayout()
        row_images.addWidget(self.images_edit)
        row_images.addWidget(btn_images)
        path_form.addRow("图片目录:", row_images)

        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("选择标注文件夹...")
        btn_labels = QtWidgets.QPushButton("浏览")
        btn_labels.setFixedWidth(50)
        btn_labels.clicked.connect(self._browse_labels)
        row_labels = QtWidgets.QHBoxLayout()
        row_labels.addWidget(self.labels_edit)
        row_labels.addWidget(btn_labels)
        path_form.addRow("标注目录:", row_labels)

        self.class_edit = QtWidgets.QLineEdit()
        self.class_edit.setPlaceholderText("可选，每行一个类名的 .txt 文件")
        btn_class = QtWidgets.QPushButton("浏览")
        btn_class.setFixedWidth(50)
        btn_class.clicked.connect(self._browse_class_file)
        row_class = QtWidgets.QHBoxLayout()
        row_class.addWidget(self.class_edit)
        row_class.addWidget(btn_class)
        path_form.addRow("类别文件:", row_class)

        left_layout.addWidget(path_group)

        # --- 参数设置 ---
        param_group = QtWidgets.QGroupBox("参数设置")
        param_form = QtWidgets.QFormLayout(param_group)

        self.num_spin = QtWidgets.QSpinBox()
        self.num_spin.setRange(1, 36)
        self.num_spin.setValue(9)
        self.num_spin.setToolTip("马赛克中展示的图片数量 (最多36张，避免内存占用过大)")
        param_form.addRow("图片数量:", self.num_spin)

        self.cols_spin = QtWidgets.QSpinBox()
        self.cols_spin.setRange(0, 20)
        self.cols_spin.setValue(0)
        self.cols_spin.setSpecialValueText("自动")
        param_form.addRow("网格列数:", self.cols_spin)

        self.cell_spin = QtWidgets.QSpinBox()
        self.cell_spin.setRange(128, 1920)
        self.cell_spin.setValue(640)
        self.cell_spin.setSingleStep(64)
        param_form.addRow("格子大小:", self.cell_spin)

        self.alpha_slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(10, 90)
        self.alpha_slider.setValue(40)
        self.alpha_label = QtWidgets.QLabel("0.40")
        self.alpha_slider.valueChanged.connect(
            lambda v: self.alpha_label.setText(f"{v / 100:.2f}"))
        alpha_row = QtWidgets.QHBoxLayout()
        alpha_row.addWidget(self.alpha_slider)
        alpha_row.addWidget(self.alpha_label)
        param_form.addRow("掩码透明度:", alpha_row)

        self.shuffle_check = QtWidgets.QCheckBox("随机选取")
        self.shuffle_check.setChecked(True)
        param_form.addRow("", self.shuffle_check)

        self.overlay_check = QtWidgets.QCheckBox("显示标注叠加")
        self.overlay_check.setChecked(True)
        self.overlay_check.setToolTip("取消勾选可查看原图，勾选查看标注叠加，便于对比检查贴合度")
        self.overlay_check.stateChanged.connect(self._on_overlay_toggle)
        param_form.addRow("", self.overlay_check)

        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(42)
        param_form.addRow("随机种子（换一批图片）:", self.seed_spin)

        left_layout.addWidget(param_group)

        # --- 操作按钮 ---
        btn_group = QtWidgets.QGroupBox("操作")
        btn_layout = QtWidgets.QVBoxLayout(btn_group)

        self.btn_generate = QtWidgets.QPushButton("生成验证图")
        self.btn_generate.setStyleSheet(
            "QPushButton { background-color: #4CAF50; color: white; font-weight: bold; "
            "padding: 10px; font-size: 14px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #45a049; }"
            "QPushButton:disabled { background-color: #888; }")
        self.btn_generate.clicked.connect(self._on_generate)
        btn_layout.addWidget(self.btn_generate)

        nav_row = QtWidgets.QHBoxLayout()
        self.btn_prev = QtWidgets.QPushButton("◀ 上一张")
        self.btn_prev.clicked.connect(self._on_prev)
        self.btn_next = QtWidgets.QPushButton("下一张 ▶")
        self.btn_next.clicked.connect(self._on_next)
        self.btn_prev.setEnabled(False)
        self.btn_next.setEnabled(False)
        nav_row.addWidget(self.btn_prev)
        nav_row.addWidget(self.btn_next)
        btn_layout.addLayout(nav_row)

        self.nav_label = QtWidgets.QLabel("")
        self.nav_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_layout.addWidget(self.nav_label)

        self.btn_save = QtWidgets.QPushButton("保存当前图片")
        self.btn_save.clicked.connect(self._on_save)
        self.btn_save.setEnabled(False)
        btn_layout.addWidget(self.btn_save)

        left_layout.addWidget(btn_group)

        # --- 日志 ---
        log_group = QtWidgets.QGroupBox("日志")
        log_layout = QtWidgets.QVBoxLayout(log_group)
        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        self.log_text.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        log_layout.addWidget(self.log_text)
        left_layout.addWidget(log_group)

        left_layout.addStretch()
        main_layout.addWidget(left_panel)

        # === 右侧预览区 ===
        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.mode_tabs = QtWidgets.QTabWidget()

        self.preview_mosaic = ImagePreview()
        self.mode_tabs.addTab(self.preview_mosaic, "马赛克视图")

        self.preview_single = ImagePreview()
        self.mode_tabs.addTab(self.preview_single, "单张浏览")

        right_layout.addWidget(self.mode_tabs)
        main_layout.addWidget(right_panel, stretch=1)

    def _log(self, msg, color="black"):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f'<span style="color:{color}">[{ts}] {msg}</span>')
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum())

    def _browse_images(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "选择图片目录")
        if d:
            self.images_edit.setText(d)

    def _browse_labels(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "选择标注目录")
        if d:
            self.labels_edit.setText(d)

    def _browse_class_file(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择类别文件", "", "文本文件 (*.txt);;所有文件 (*)")
        if f:
            self.class_edit.setText(f)

    def _on_generate(self):
        images_dir = self.images_edit.text().strip()
        labels_dir = self.labels_edit.text().strip()

        if not images_dir or not Path(images_dir).is_dir():
            QtWidgets.QMessageBox.warning(self, "错误", "请选择有效的图片目录")
            return
        if not labels_dir or not Path(labels_dir).is_dir():
            QtWidgets.QMessageBox.warning(self, "错误", "请选择有效的标注目录")
            return

        self.btn_generate.setEnabled(False)
        self.btn_generate.setText("正在生成...")
        self._log("开始生成验证图...", "blue")

        cols = self.cols_spin.value()
        params = {
            'images_dir': images_dir,
            'labels_dir': labels_dir,
            'class_file': self.class_edit.text().strip() or None,
            'num': self.num_spin.value(),
            'cell_size': self.cell_spin.value(),
            'cols': cols if cols > 0 else None,
            'alpha': self.alpha_slider.value() / 100.0,
            'seed': self.seed_spin.value(),
            'shuffle': self.shuffle_check.isChecked(),
            'output': '',
        }

        self.worker = VerifyWorker(params)
        self.worker.progress.connect(lambda msg: self._log(msg))
        self.worker.finished.connect(self._on_generate_done)
        self.worker.start()

        # 同时加载文件对供单张浏览
        self._pairs = find_image_label_pairs(images_dir, labels_dir)
        self._class_names = load_class_names(params['class_file'])
        self._current_idx = 0
        if self._pairs:
            self.btn_prev.setEnabled(True)
            self.btn_next.setEnabled(True)
            self._show_single(0)

    def _on_generate_done(self, mosaic, output_path):
        self.btn_generate.setEnabled(True)
        self.btn_generate.setText("生成验证图")

        if mosaic is None:
            self._log("生成失败", "red")
            return

        self._last_mosaic = mosaic
        self.btn_save.setEnabled(True)
        pixmap = cv2_to_qpixmap(mosaic)
        self.preview_mosaic.set_image(pixmap)
        self.mode_tabs.setCurrentIndex(0)
        self._log("验证图生成完成!", "green")

    def _show_single(self, idx):
        if not self._pairs:
            return
        idx = idx % len(self._pairs)
        self._current_idx = idx

        img_path, label_path = self._pairs[idx]
        img = imread_unicode(img_path)
        if img is None:
            self.preview_single.setText(f"无法读取: {img_path.name}")
            return

        labels = parse_label_file(str(label_path))

        if self.overlay_check.isChecked():
            alpha = self.alpha_slider.value() / 100.0
            annotated = draw_labels_on_image(img, labels, self._class_names, alpha)
        else:
            annotated = img

        pixmap = cv2_to_qpixmap(annotated)
        self.preview_single.set_image(pixmap)
        self.nav_label.setText(f"{idx + 1} / {len(self._pairs)}  |  {img_path.name}  |  标注: {len(labels)}")

    def _on_overlay_toggle(self):
        if self._pairs:
            self._show_single(self._current_idx)

    def _on_prev(self):
        if self._pairs:
            self._show_single(self._current_idx - 1)
            self.mode_tabs.setCurrentIndex(1)

    def _on_next(self):
        if self._pairs:
            self._show_single(self._current_idx + 1)
            self.mode_tabs.setCurrentIndex(1)

    def _on_save(self):
        if self._last_mosaic is None:
            return

        default_name = f"verify_labels_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "保存验证图", default_name,
            "JPEG (*.jpg);;PNG (*.png);;所有文件 (*)")
        if path:
            imwrite_unicode(path, self._last_mosaic, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self._log(f"已保存: {path}", "green")

    def _load_settings(self):
        settings = QtCore.QSettings("VerifyDataset", "VerifyDatasetGUI")
        self.images_edit.setText(settings.value("images_dir", ""))
        self.labels_edit.setText(settings.value("labels_dir", ""))
        self.class_edit.setText(settings.value("class_file", ""))

    def closeEvent(self, event):
        settings = QtCore.QSettings("VerifyDataset", "VerifyDatasetGUI")
        settings.setValue("images_dir", self.images_edit.text())
        settings.setValue("labels_dir", self.labels_edit.text())
        settings.setValue("class_file", self.class_edit.text())
        event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")

    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(53, 53, 53))
    palette.setColor(QtGui.QPalette.ColorRole.WindowText, Qt.GlobalColor.white)
    palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(35, 35, 35))
    palette.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(53, 53, 53))
    palette.setColor(QtGui.QPalette.ColorRole.ToolTipBase, Qt.GlobalColor.white)
    palette.setColor(QtGui.QPalette.ColorRole.ToolTipText, Qt.GlobalColor.white)
    palette.setColor(QtGui.QPalette.ColorRole.Text, Qt.GlobalColor.white)
    palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(53, 53, 53))
    palette.setColor(QtGui.QPalette.ColorRole.ButtonText, Qt.GlobalColor.white)
    palette.setColor(QtGui.QPalette.ColorRole.BrightText, Qt.GlobalColor.red)
    palette.setColor(QtGui.QPalette.ColorRole.Link, QtGui.QColor(42, 130, 218))
    palette.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(42, 130, 218))
    palette.setColor(QtGui.QPalette.ColorRole.HighlightedText, Qt.GlobalColor.black)
    app.setPalette(palette)

    window = VerifyDatasetGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
