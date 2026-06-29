# -*- coding: utf-8 -*-
"""
YOLO 模型类别重命名 GUI
传入 .pt 模型 → 自动识别类别名 → 编辑重命名 → 保存

用法:
    python rename_classes.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt


class RenameClassesGUI(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO 模型类别重命名")
        self.setMinimumWidth(520)
        self.model = None
        self.model_path = None
        self.name_edits = {}

        root = QtWidgets.QVBoxLayout(self)

        # --- 模型选择 ---
        model_group = QtWidgets.QGroupBox("模型文件")
        mg = QtWidgets.QHBoxLayout(model_group)
        self.model_edit = QtWidgets.QLineEdit()
        self.model_edit.setPlaceholderText("选择 .pt 模型文件")
        self.model_edit.setReadOnly(True)
        browse_btn = QtWidgets.QPushButton("浏览...")
        browse_btn.clicked.connect(self._browse_model)
        mg.addWidget(self.model_edit, stretch=1)
        mg.addWidget(browse_btn)
        root.addWidget(model_group)

        # --- 类别表格 ---
        table_group = QtWidgets.QGroupBox("类别名称（直接编辑「新名称」列）")
        tg = QtWidgets.QVBoxLayout(table_group)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["ID", "当前名称", "新名称"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        tg.addWidget(self.table)
        root.addWidget(table_group, stretch=1)

        # --- 保存选项 ---
        save_group = QtWidgets.QGroupBox("保存")
        sg = QtWidgets.QVBoxLayout(save_group)

        self.inplace_cb = QtWidgets.QCheckBox("覆盖原文件（不勾选则另存为 *_renamed.pt）")
        sg.addWidget(self.inplace_cb)

        out_row = QtWidgets.QHBoxLayout()
        self.output_edit = QtWidgets.QLineEdit()
        self.output_edit.setPlaceholderText("自动生成（勾选覆盖时忽略此项）")
        out_browse = QtWidgets.QPushButton("另存为...")
        out_browse.clicked.connect(self._browse_output)
        out_row.addWidget(QtWidgets.QLabel("输出路径:"))
        out_row.addWidget(self.output_edit, stretch=1)
        out_row.addWidget(out_browse)
        sg.addLayout(out_row)

        self.inplace_cb.toggled.connect(
            lambda checked: self.output_edit.setEnabled(not checked))

        root.addWidget(save_group)

        # --- 按钮 ---
        btn_row = QtWidgets.QHBoxLayout()
        self.save_btn = QtWidgets.QPushButton("保存修改")
        self.save_btn.setEnabled(False)
        self.save_btn.setMinimumHeight(36)
        self.save_btn.setStyleSheet(
            "QPushButton { background-color: #0078d4; color: white; font-weight: bold; "
            "border-radius: 4px; padding: 6px 20px; }"
            "QPushButton:hover { background-color: #106ebe; }"
            "QPushButton:disabled { background-color: #ccc; color: #888; }"
        )
        self.save_btn.clicked.connect(self._save)
        btn_row.addStretch()
        btn_row.addWidget(self.save_btn)
        root.addLayout(btn_row)

        # --- 状态栏 ---
        self.status = QtWidgets.QLabel("")
        self.status.setStyleSheet("color: gray;")
        root.addWidget(self.status)

    def _browse_model(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择模型文件", "", "YOLO 模型 (*.pt)")
        if path:
            self.model_edit.setText(path)
            self._load_model(path)

    def _browse_output(self):
        start_dir = str(self.model_path.parent) if self.model_path else ""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "另存为", start_dir, "YOLO 模型 (*.pt)")
        if path:
            self.output_edit.setText(path)

    def _load_model(self, path):
        self.table.setRowCount(0)
        self.name_edits.clear()
        self.model = None
        self.model_path = None
        self.save_btn.setEnabled(False)
        self.status.setText("正在加载模型...")
        QtWidgets.QApplication.processEvents()

        try:
            from ultralytics import YOLO
        except ImportError:
            QtWidgets.QMessageBox.critical(
                self, "缺少依赖", "需要安装 ultralytics:\n  pip install ultralytics")
            self.status.setText("")
            return

        try:
            model = YOLO(path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "加载失败", str(e))
            self.status.setText("")
            return

        names = model.model.names
        self.model = model
        self.model_path = Path(path)

        self.table.setRowCount(len(names))
        for row, (idx, name) in enumerate(sorted(names.items())):
            id_item = QtWidgets.QTableWidgetItem(str(idx))
            id_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, 0, id_item)

            old_item = QtWidgets.QTableWidgetItem(name)
            old_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self.table.setItem(row, 1, old_item)

            new_edit = QtWidgets.QLineEdit(name)
            new_edit.setFrame(False)
            self.table.setCellWidget(row, 2, new_edit)
            self.name_edits[idx] = new_edit

        default_out = self.model_path.with_stem(self.model_path.stem + "_renamed")
        self.output_edit.setText(str(default_out))
        self.save_btn.setEnabled(True)
        self.status.setText(f"已加载 {len(names)} 个类别")

    def _save(self):
        if not self.model or not self.model_path:
            return

        names = self.model.model.names
        changes = []
        for idx, edit in self.name_edits.items():
            new_name = edit.text().strip()
            if not new_name:
                QtWidgets.QMessageBox.warning(
                    self, "名称为空", f"类别 {idx} 的新名称不能为空")
                return
            if new_name != names[idx]:
                changes.append((idx, names[idx], new_name))
            names[idx] = new_name

        if not changes:
            QtWidgets.QMessageBox.information(self, "无变化", "所有名称未发生改变，无需保存")
            return

        self.model.model.names = names

        if self.inplace_cb.isChecked():
            out_path = self.model_path
        elif self.output_edit.text().strip():
            out_path = Path(self.output_edit.text().strip())
        else:
            out_path = self.model_path.with_stem(self.model_path.stem + "_renamed")

        try:
            import shutil
            if out_path != self.model_path:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.model_path, out_path)
            self.model.save(str(out_path))
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "保存失败", str(e))
            return

        summary = "\n".join(f"  {idx}: {old} → {new}" for idx, old, new in changes)
        self.status.setText(f"已保存至 {out_path}")
        QtWidgets.QMessageBox.information(
            self, "保存成功",
            f"已修改 {len(changes)} 个类别并保存至:\n{out_path}\n\n{summary}")

        for row in range(self.table.rowCount()):
            idx = int(self.table.item(row, 0).text())
            self.table.item(row, 1).setText(names[idx])


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = RenameClassesGUI()
    window.resize(580, 450)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
