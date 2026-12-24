"""Command pattern and UndoStack for clean, memory-efficient undo/redo of document edits.

Every geometry/attribute edit automatically clears `doc.reviewed` (restoring the previous
`reviewed` state on undo), matching legacy safety semantics so modified images require re-review.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..domain.models import Annotation, ImageDocument


class Command(ABC):
    """Reversible mutation against an ImageDocument."""

    description: str = ""

    @abstractmethod
    def execute(self, doc: ImageDocument) -> None: ...

    @abstractmethod
    def undo(self, doc: ImageDocument) -> None: ...

    def can_merge(self, other: Command) -> bool:
        return False

    def merge_with(self, other: Command) -> None:
        raise NotImplementedError


class AddAnnotationCommand(Command):
    description = "Add annotation"

    def __init__(self, annotation: Annotation):
        self.annotation = annotation
        self._prev_reviewed: bool = False

    def execute(self, doc: ImageDocument) -> None:
        self._prev_reviewed = doc.reviewed
        doc.annotations.append(self.annotation)
        doc.reviewed = False

    def undo(self, doc: ImageDocument) -> None:
        doc.annotations = [a for a in doc.annotations if a.id != self.annotation.id]
        doc.reviewed = self._prev_reviewed


class AppendAnnotationsCommand(Command):
    """Append multiple annotations atomically (e.g. single-image pre-labeling)."""

    description = "Append annotations"

    def __init__(self, annotations: list[Annotation]):
        self.annotations = list(annotations)
        self._prev_reviewed: bool = False

    def execute(self, doc: ImageDocument) -> None:
        self._prev_reviewed = doc.reviewed
        doc.annotations.extend(self.annotations)
        if self.annotations:
            doc.reviewed = False

    def undo(self, doc: ImageDocument) -> None:
        added_ids = {a.id for a in self.annotations}
        doc.annotations = [a for a in doc.annotations if a.id not in added_ids]
        doc.reviewed = self._prev_reviewed


class ReplaceDocumentAnnotationsCommand(Command):
    """Atomically replace a document's annotation list (e.g. deduped / replaced model predictions)."""

    description = "Merge predictions"

    def __init__(self, before: list[Annotation], after: list[Annotation]):
        self.before = list(before)
        self.after = list(after)
        self._prev_reviewed: bool = False

    def execute(self, doc: ImageDocument) -> None:
        self._prev_reviewed = doc.reviewed
        doc.annotations = list(self.after)
        doc.reviewed = False

    def undo(self, doc: ImageDocument) -> None:
        doc.annotations = list(self.before)
        doc.reviewed = self._prev_reviewed


class DeleteAnnotationCommand(Command):
    description = "Delete annotation"

    def __init__(self, annotation_id: str):
        self.annotation_id = annotation_id
        self._removed: Annotation | None = None
        self._index: int = -1
        self._prev_reviewed: bool = False
        self._prev_empty_preset_id: str | None = None

    def execute(self, doc: ImageDocument) -> None:
        for idx, ann in enumerate(doc.annotations):
            if ann.id == self.annotation_id:
                self._removed = ann
                self._index = idx
                self._prev_reviewed = doc.reviewed
                self._prev_empty_preset_id = doc.empty_preset_id
                doc.empty_preset_id = ann.preset_id
                doc.annotations.pop(idx)
                doc.reviewed = False
                return
        raise KeyError(f"Annotation '{self.annotation_id}' not found")

    def undo(self, doc: ImageDocument) -> None:
        if self._removed is not None:
            pos = min(max(self._index, 0), len(doc.annotations))
            doc.annotations.insert(pos, self._removed)
            doc.reviewed = self._prev_reviewed
            doc.empty_preset_id = self._prev_empty_preset_id


class ReplaceAnnotationCommand(Command):
    """Replace an annotation by ID (covers point move, shape drag, attribute edit, reorder)."""

    description = "Edit annotation"

    def __init__(
        self,
        before: Annotation,
        after: Annotation,
        merge_key: str | None = None,
    ):
        if before.id != after.id:
            raise ValueError("ReplaceAnnotationCommand requires matching annotation IDs")
        self.before = before
        self.after = after
        self.merge_key = merge_key
        self._prev_reviewed: bool = False

    def execute(self, doc: ImageDocument) -> None:
        for idx, ann in enumerate(doc.annotations):
            if ann.id == self.before.id:
                self._prev_reviewed = doc.reviewed
                doc.annotations[idx] = self.after
                doc.reviewed = False
                return
        raise KeyError(f"Annotation '{self.before.id}' not found")

    def undo(self, doc: ImageDocument) -> None:
        for idx, ann in enumerate(doc.annotations):
            if ann.id == self.after.id:
                doc.annotations[idx] = self.before
                doc.reviewed = self._prev_reviewed
                return
        raise KeyError(f"Annotation '{self.after.id}' not found")

    def can_merge(self, other: Command) -> bool:
        return (
            isinstance(other, ReplaceAnnotationCommand)
            and self.merge_key is not None
            and self.merge_key == other.merge_key
            and self.before.id == other.before.id
        )

    def merge_with(self, other: Command) -> None:
        if not isinstance(other, ReplaceAnnotationCommand):
            raise TypeError("Expected ReplaceAnnotationCommand")
        self.after = other.after


class SetReviewedCommand(Command):
    description = "Toggle reviewed"

    def __init__(self, reviewed: bool, empty_preset_id: str | None = None):
        self.new_reviewed = bool(reviewed)
        self.new_empty_preset_id = empty_preset_id
        self._old_reviewed: bool = False
        self._old_empty_preset_id: str | None = None

    def execute(self, doc: ImageDocument) -> None:
        self._old_reviewed = doc.reviewed
        self._old_empty_preset_id = doc.empty_preset_id
        doc.reviewed = self.new_reviewed
        if not doc.annotations and self.new_empty_preset_id is not None:
            doc.empty_preset_id = self.new_empty_preset_id

    def undo(self, doc: ImageDocument) -> None:
        doc.reviewed = self._old_reviewed
        doc.empty_preset_id = self._old_empty_preset_id


class UndoStack:
    """Bounded undo/redo command stack for the active ImageDocument."""

    def __init__(self, max_depth: int = 200):
        self.max_depth = max(1, int(max_depth))
        self._undo: list[Command] = []
        self._redo: list[Command] = []

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def push(self, cmd: Command, doc: ImageDocument) -> None:
        cmd.execute(doc)
        if self._undo and self._undo[-1].can_merge(cmd):
            self._undo[-1].merge_with(cmd)
        else:
            self._undo.append(cmd)
            if len(self._undo) > self.max_depth:
                self._undo.pop(0)
        self._redo.clear()

    def undo(self, doc: ImageDocument) -> bool:
        if not self._undo:
            return False
        cmd = self._undo.pop()
        cmd.undo(doc)
        self._redo.append(cmd)
        return True

    def redo(self, doc: ImageDocument) -> bool:
        if not self._redo:
            return False
        cmd = self._redo.pop()
        cmd.execute(doc)
        self._undo.append(cmd)
        return True
