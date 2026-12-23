"""PyInstaller frozen-bundle entrypoint using absolute package import."""

from __future__ import annotations

from armor_labeler.main import main

if __name__ == "__main__":
    raise SystemExit(main())
