"""Virtualized file list panel with folder/labels display, search, filter, and O(1) row refresh."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QAbstractListModel, QModelIndex, QSortFilterProxyModel, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QLabel,
    QLineEdit,
    QListView,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...application.workspace_service import ImageEntry
from ...domain.models import ReviewStatus
from ..theme import STATUS_BADGES

_ROLE_ENTRY = Qt.ItemDataRole.UserRole + 1


class _ImageListModel(QAbstractListModel):
    def __init__(self) -> None:
        super().__init__()
        self._entries: list[ImageEntry] = []
        self._row_by_rel: dict[Path, int] = {}

    def set_entries(self, entries: list[ImageEntry]) -> None:
        self.beginResetModel()
        self._entries = entries
        self._row_by_rel = {e.relative_path: i for i, e in enumerate(entries)}
        self.endResetModel()

    def notify_entry_changed(self, relative_path: Path) -> None:
        row = self._row_by_rel.get(relative_path)
        if row is not None:
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx)

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        if parent is not None and parent.isValid():
            return 0
        return len(self._entries)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._entries)):
            return None
        entry = self._entries[index.row()]
        badge_text, badge_color = STATUS_BADGES[entry.status]
        if role == Qt.ItemDataRole.DisplayRole:
            return f"{badge_text} {entry.relative_path.as_posix()}"
        if role == Qt.ItemDataRole.ToolTipRole:
            tip = str(entry.image_path)
            if entry.error_message:
                tip += f"\n错误：{entry.error_message}"
            return tip
        if role == Qt.ItemDataRole.ForegroundRole:
            return badge_color
        if role == _ROLE_ENTRY:
            return entry
        return None


class _ImageFilterProxy(QSortFilterProxyModel):
    def __init__(self) -> None:
        super().__init__()
        self.search_text = ""
        self.status_filter: ReviewStatus | None = None

    def set_search(self, text: str) -> None:
        self.search_text = text.strip().casefold()
        self.invalidateFilter()

    def set_status_filter(self, status: ReviewStatus | None) -> None:
        self.status_filter = status
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        idx = self.sourceModel().index(source_row, 0, source_parent)
        entry: ImageEntry | None = idx.data(_ROLE_ENTRY)
        if entry is None:
            return False
        if self.status_filter is not None and entry.status != self.status_filter:
            return False
        return not self.search_text or self.search_text in entry.relative_path.as_posix().casefold()


class FileListPanel(QWidget):
    """Left sidebar listing images with search, review filter, stats, and labels-dir switcher."""

    image_selected = Signal(object)  # Path (relative_path)
    change_labels_dir_clicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._model = _ImageListModel()
        self._proxy = _ImageFilterProxy()
        self._proxy.setSourceModel(self._model)
        self._total = 0
        self._reviewed = 0

        self.folder_label = QLabel("未打开图片文件夹")
        self.folder_label.setWordWrap(True)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("筛选文件名…")
        self.search_input.textChanged.connect(self._on_search_changed)

        self.filter_combo = QComboBox()
        self.filter_combo.addItem("全部图片", None)
        self.filter_combo.addItem("未保存标注", ReviewStatus.UNSAVED)
        self.filter_combo.addItem("待复核", ReviewStatus.PENDING)
        self.filter_combo.addItem("已复核", ReviewStatus.REVIEWED)
        self.filter_combo.addItem("损坏标签", ReviewStatus.CORRUPT)
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)

        self.list_view = QListView()
        self.list_view.setUniformItemSizes(True)
        self.list_view.setModel(self._proxy)
        self.list_view.selectionModel().currentChanged.connect(self._on_current_changed)

        self.summary_label = QLabel("0 张图片")
        self.labels_dir_label = QLabel("标签目录：打开图片后选择")
        self.labels_dir_label.setWordWrap(True)
        self.change_labels_btn = QPushButton("更换标签目录…")
        self.change_labels_btn.clicked.connect(self.change_labels_dir_clicked.emit)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.folder_label)
        layout.addWidget(self.search_input)
        layout.addWidget(self.filter_combo)
        layout.addWidget(self.list_view, stretch=1)
        layout.addWidget(self.summary_label)
        layout.addWidget(self.labels_dir_label)
        layout.addWidget(self.change_labels_btn)

    def set_directories(self, images_dir: Path, labels_dir: Path) -> None:
        self.folder_label.setText(str(images_dir))
        if labels_dir == images_dir:
            self.labels_dir_label.setText(f"标签目录：{labels_dir}（同目录 Sidecar）")
        else:
            self.labels_dir_label.setText(f"标签目录：{labels_dir}")

    def set_entries(self, entries: list[ImageEntry], counts: dict[ReviewStatus, int]) -> None:
        self._model.set_entries(entries)
        self.search_input.clear()
        self.filter_combo.setCurrentIndex(0)
        self.update_counts(counts)

    def refresh_entry(self, relative_path: Path, counts: dict[ReviewStatus, int]) -> None:
        self._model.notify_entry_changed(relative_path)
        self._proxy.invalidateFilter()
        self.update_counts(counts)

    def update_counts(self, counts: dict[ReviewStatus, int]) -> None:
        self._total = sum(counts.values())
        self._reviewed = counts[ReviewStatus.REVIEWED]
        self._refresh_stats_text()

    def _refresh_stats_text(self) -> None:
        visible = self._proxy.rowCount()
        self.summary_label.setText(f"{visible} / {self._total} 张 · 已复核 {self._reviewed}")

    def select_relative_path(self, relative_path: Path) -> None:
        for row in range(self._proxy.rowCount()):
            idx = self._proxy.index(row, 0)
            entry: ImageEntry | None = idx.data(_ROLE_ENTRY)
            if entry is not None and entry.relative_path == relative_path:
                self.list_view.setCurrentIndex(idx)
                return

    def step_selection(self, delta: int) -> None:
        count = self._proxy.rowCount()
        if count == 0:
            return
        cur = self.list_view.currentIndex().row()
        nxt = 0 if cur < 0 else max(0, min(count - 1, cur + delta))
        self.list_view.setCurrentIndex(self._proxy.index(nxt, 0))

    def select_next_unreviewed(self, current_relative_path: Path | None = None) -> Path | None:
        """Select the next UNSAVED/PENDING image in the visible list (wrapping around)."""
        count = self._proxy.rowCount()
        if count == 0:
            return None

        cur_row = -1
        if current_relative_path is not None:
            for row in range(count):
                entry: ImageEntry | None = self._proxy.index(row, 0).data(_ROLE_ENTRY)
                if entry is not None and entry.relative_path == current_relative_path:
                    cur_row = row
                    break

        if cur_row >= 0:
            order = list(range(cur_row + 1, count)) + list(range(cur_row))
        else:
            start = max(0, min(self.list_view.currentIndex().row(), count - 1))
            order = list(range(start, count)) + list(range(start))

        for row in order:
            idx = self._proxy.index(row, 0)
            entry = idx.data(_ROLE_ENTRY)
            if entry is not None and entry.status in (
                ReviewStatus.UNSAVED,
                ReviewStatus.PENDING,
            ):
                self.list_view.setCurrentIndex(idx)
                return entry.relative_path
        return None

    def _on_search_changed(self, text: str) -> None:
        self._proxy.set_search(text)
        self._refresh_stats_text()

    def _on_filter_changed(self) -> None:
        self._proxy.set_status_filter(self.filter_combo.currentData())
        self._refresh_stats_text()

    def _on_current_changed(self, current: QModelIndex, _prev: QModelIndex) -> None:
        entry: ImageEntry | None = current.data(_ROLE_ENTRY)
        if entry is not None:
            self.image_selected.emit(entry.relative_path)
