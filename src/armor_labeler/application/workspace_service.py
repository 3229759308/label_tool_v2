"""Workspace orchestration: scanning images, symlink safety, dimension checks, and atomic saving."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from ..domain.models import IMAGE_EXTENSIONS, ImageDocument, ReviewStatus
from ..domain.ports import AnnotationRepository
from ..domain.presets import PresetRegistry


@dataclass(slots=True)
class ImageEntry:
    """Lightweight directory index row (avoids decoding full images for list display)."""

    image_path: Path
    relative_path: Path
    status: ReviewStatus = ReviewStatus.UNSAVED
    annotation_count: int = 0
    error_message: str = ""


def scan_image_files(images_dir: Path) -> list[Path]:
    """Recursively discover images, skipping symlinks escaping root and deduplicating targets."""
    root = images_dir.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Images path is not a directory: {root}")
    images: list[Path] = []
    seen: set[Path] = set()
    for item in root.rglob("*"):
        if item.suffix.lower() not in IMAGE_EXTENSIONS or not item.is_file():
            continue
        resolved = item.resolve()
        if not resolved.is_relative_to(root) or resolved in seen:
            continue
        seen.add(resolved)
        images.append(item)
    return sorted(images, key=lambda p: p.relative_to(root).as_posix().casefold())


_WORKSPACE_SIDECAR_SUBDIRS = frozenset({"corpus", "inbox", "quarantine"})


def _is_sidecar_workspace_dir(resolved: Path) -> bool:
    """Return True for canonical workspace/{corpus,inbox,quarantine} paths or any corpus folder."""
    parts = resolved.parts
    if "corpus" in parts:
        return True
    return any(
        parent == "workspace" and child in _WORKSPACE_SIDECAR_SUBDIRS
        for parent, child in pairwise(parts)
    )


def _has_sidecar_labels(images_dir: Path) -> bool:
    """Return True if images_dir already contains any co-located `<image>.json` sidecar file."""
    for item in images_dir.rglob("*.json"):
        if not item.is_file():
            continue
        image_suffix = Path(item.stem).suffix.lower()
        if image_suffix in IMAGE_EXTENSIONS:
            return True
    return False


def default_labels_dir(images_dir: Path, *, shenzhen_suffix: bool = False) -> Path:
    """Resolve labels dir: co-located sidecar in workspace/{corpus,inbox,quarantine} or existing sidecars."""
    resolved = images_dir.expanduser().resolve()
    if resolved.is_dir() and (_is_sidecar_workspace_dir(resolved) or _has_sidecar_labels(resolved)):
        return resolved
    suffix = "_shenzhen_labels" if shenzhen_suffix else "_labels"
    return resolved.with_name(f"{resolved.name}{suffix}")


class WorkspaceService:
    """Manages an opened image workspace, status cache, and safe document persistence."""

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        repository: AnnotationRepository,
        presets: PresetRegistry,
        image_size_reader: Callable[[Path], tuple[int, int]],
    ):
        self.images_dir = images_dir.expanduser().resolve(strict=True)
        self.labels_dir = labels_dir.expanduser().resolve()
        self.repository = repository
        self.presets = presets
        self._read_size = image_size_reader
        self.entries: list[ImageEntry] = []
        self._index_by_rel: dict[Path, int] = {}

    def scan(self) -> list[ImageEntry]:
        """Scan images_dir and index each image's current label/review/corrupt status."""
        self.entries.clear()
        self._index_by_rel.clear()
        for img_path in scan_image_files(self.images_dir):
            rel = img_path.relative_to(self.images_dir)
            entry = self._probe_entry(img_path, rel)
            self._index_by_rel[rel] = len(self.entries)
            self.entries.append(entry)
        return self.entries

    def _probe_entry(self, image_path: Path, relative_path: Path) -> ImageEntry:
        if not self.repository.exists(relative_path):
            return ImageEntry(
                image_path=image_path,
                relative_path=relative_path,
                status=ReviewStatus.UNSAVED,
                annotation_count=0,
            )
        try:
            doc = self.repository.load(image_path, relative_path, self.presets)
            return ImageEntry(
                image_path=image_path,
                relative_path=relative_path,
                status=doc.status,
                annotation_count=len(doc.annotations),
            )
        except Exception as exc:
            return ImageEntry(
                image_path=image_path,
                relative_path=relative_path,
                status=ReviewStatus.CORRUPT,
                annotation_count=0,
                error_message=str(exc),
            )

    def load_document(
        self,
        relative_path: Path,
        *,
        actual_size: tuple[int, int] | None = None,
    ) -> ImageDocument:
        """Load an ImageDocument; validates image dimensions against actual file when supplied."""
        idx = self._index_by_rel[relative_path]
        entry = self.entries[idx]
        if self.repository.exists(relative_path):
            doc = self.repository.load(entry.image_path, relative_path, self.presets)
            if actual_size is not None and (doc.width, doc.height) != actual_size:
                raise ValueError(
                    f"Label image size ({doc.width}x{doc.height}) does not match "
                    f"actual image ({actual_size[0]}x{actual_size[1]}) for {relative_path}"
                )
            self._sync_entry(doc)
            return doc

        width, height = (
            actual_size if actual_size is not None else self._read_size(entry.image_path)
        )
        return ImageDocument(
            image_path=entry.image_path,
            relative_path=relative_path,
            width=width,
            height=height,
            annotations=[],
            reviewed=False,
            saved=False,
        )

    def save_document(self, doc: ImageDocument) -> Path:
        """Persist document atomically and update only that image's entry O(1)."""
        idx = self._index_by_rel.get(doc.relative_path)
        if idx is not None and self.entries[idx].status == ReviewStatus.CORRUPT:
            raise RuntimeError(
                f"Refusing to overwrite corrupt label JSON for {doc.relative_path}. "
                f"Fix or remove it first: {self.entries[idx].error_message}"
            )
        path = self.repository.save(doc, self.presets)
        doc.saved = True
        self._sync_entry(doc)
        return path

    def _sync_entry(self, doc: ImageDocument) -> None:
        idx = self._index_by_rel.get(doc.relative_path)
        if idx is None:
            return
        entry = self.entries[idx]
        entry.status = doc.status
        entry.annotation_count = len(doc.annotations)
        entry.error_message = ""

    def unsaved_entries(self) -> list[ImageEntry]:
        """Return only entries with NO existing label file (protects manual/empty/corrupt labels)."""
        return [
            e
            for e in self.entries
            if e.status == ReviewStatus.UNSAVED and not self.repository.exists(e.relative_path)
        ]

    def summary_counts(self) -> dict[ReviewStatus, int]:
        counts = dict.fromkeys(ReviewStatus, 0)
        for entry in self.entries:
            counts[entry.status] += 1
        return counts
