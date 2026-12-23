"""Virtualized file list panel with search and review-status filtering (O(1) single-row refresh)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QAbstractListModel, QModelIndex, QSortFilterProxyModel, Qt, Signal
from PySide6.QtWidgets import QComboBox, QLabel, QLineEdit, QListView, QVBoxLayout, QWidget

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
            return f"{badge_text} [{entry.annotation_count}] {entry.relative_path.as_posix()}"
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
        self.search_text = text.strip().lower()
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
        if self.search_text and self.search_text not in entry.relative_path.as_posix().lower():
            return False
        return True


class FileListPanel(QWidget):
    """Left sidebar listing images with search, review filter, and summary counts."""

    image_selected = Signal(object)  # Path (relative_path)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._model = _ImageListModel()
        self._proxy = _ImageFilterProxy()
        self._proxy.setSourceModel(self._model)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("搜索文件名...")
        self.search_input.textChanged.connect(self._proxy.set_search)

        self.filter_combo = QComboBox()
        self.filter_combo.addItem("全部图片", None)
        self.filter_combo.addItem("未保存", ReviewStatus.UNSAVED)
        self.filter_combo.addItem("待复核", ReviewStatus.PENDING)
        self.filter_combo.addItem("已复核", ReviewStatus.REVIEWED)
        self.filter_combo.addItem("损坏标签", ReviewStatus.CORRUPT)
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)

        self.summary_label = QLabel("未打开目录")
        self.list_view = QListView()
        self.list_view.setUniformItemSizes(True)
        self.list_view.setModel(self._proxy)
        self.list_view.selectionModel().currentChanged.connect(self._on_current_changed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.search_input)
        layout.addWidget(self.filter_combo)
        layout.addWidget(self.summary_label)
        layout.addWidget(self.list_view, stretch=1)

    def set_entries(self, entries: list[ImageEntry], counts: dict[ReviewStatus, int]) -> None:
        self._model.set_entries(entries)
        self.update_counts(counts)

    def refresh_entry(self, relative_path: Path, counts: dict[ReviewStatus, int]) -> None:
        self._model.notify_entry_changed(relative_path)
        self.update_counts(counts)

    def update_counts(self, counts: dict[ReviewStatus, int]) -> None:
        total = sum(counts.values())
        self.summary_label.setText(
            f"共 {total} | 已复核 {counts[ReviewStatus.REVIEWED]} | "
            f"待复核 {counts[ReviewStatus.PENDING]} | 未保存 {counts[ReviewStatus.UNSAVED]}"
        )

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

    def _on_filter_changed(self) -> None:
        self._proxy.set_status_filter(self.filter_combo.currentData())

    def _on_current_changed(self, current: QModelIndex, _prev: QModelIndex) -> None:
        entry: ImageEntry | None = current.data(_ROLE_ENTRY)
        if entry is not None:
            self.image_selected.emit(entry.relative_path)
