"""Dialog configuring zero-copy ordered-point dataset export options."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QWidget,
)

from ...application.export_service import ExportOptions
from ...domain.models import ExportFormat


class ExportDialog(QDialog):
    """Collects output directory, point format, and review filter before export."""

    def __init__(self, default_output_parent: Path, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("导出训练数据集 (不拷贝原图)")
        self.resize(480, 210)

        layout = QFormLayout(self)

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(str(default_output_parent))
        browse_btn = QPushButton("选择目录...")
        browse_btn.clicked.connect(self._browse)
        dir_row.addWidget(self.dir_edit, stretch=1)
        dir_row.addWidget(browse_btn)
        layout.addRow("导出父目录:", dir_row)

        self.format_combo = QComboBox()
        self.format_combo.addItem(
            "自定义原图像素 (2+2K 列，4点即 10 列)",
            ExportFormat.CUSTOM_POINTS,
        )
        self.format_combo.addItem(
            "标准 YOLO-Pose (5+3K 列归一化，禁止图外点)",
            ExportFormat.YOLO_POSE,
        )
        layout.addRow("关键点格式:", self.format_combo)

        self.reviewed_cb = QCheckBox("仅导出已复核图片")
        self.reviewed_cb.setChecked(True)
        layout.addRow(self.reviewed_cb)

        self.relative_cb = QCheckBox("manifest.json 使用相对路径 image_root (跨机器挂载推荐)")
        self.relative_cb.setChecked(True)
        layout.addRow(self.relative_cb)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择导出父目录", self.dir_edit.text())
        if chosen:
            self.dir_edit.setText(chosen)

    def build_options(self) -> ExportOptions:
        return ExportOptions(
            output_parent=Path(self.dir_edit.text().strip()),
            corner_format=self.format_combo.currentData(),
            reviewed_only=self.reviewed_cb.isChecked(),
            relative_image_root=self.relative_cb.isChecked(),
        )
