"""Cross-platform atomic file write with optional .bak backup and Windows antivirus retry."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path


def atomic_write_text(
    path: Path,
    content: str,
    *,
    backup: bool = False,
    retries: int = 3,
) -> None:
    """Write text atomically to path using temp file + fsync + os.replace."""
    target = path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())

        if backup and target.exists():
            bak_path = target.with_name(f"{target.name}.bak")
            shutil.copy2(target, bak_path)

        last_err: OSError | None = None
        for attempt in range(max(1, retries)):
            try:
                os.replace(tmp_path, target)
                return
            except PermissionError as exc:
                # Windows file scanners/indexers can briefly hold a handle during os.replace
                last_err = exc
                time.sleep(0.02 * (2**attempt))
        if last_err is not None:
            raise last_err
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
