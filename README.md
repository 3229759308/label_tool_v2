# Armor Labeler v2 (`label_tool_v2`)

High-cohesion, low-coupling, cross-platform 4-corner & bounding-box annotation studio built from one codebase for both **Lite (manual-only)** and **Full (auto-labeling)** distributions on **Windows 10/11** and **Ubuntu 24.04/26.04 & Debian 12/13+**.

## Architecture

- **`domain/`** — Pure Python + NumPy entities (`Annotation`, `ImageDocument`, `PresetSpec`, `geometry`, `validators`, `ports`). Zero Qt/OpenCV/inference dependencies.
- **`application/`** — `Command` pattern `UndoStack`, `WorkspaceService`, `ExportService` (zero-copy `manifest.json` directly consumable by `model_train_v2`), `AutoLabelService`, `SettingsService`.
- **`infrastructure/`** — Cross-platform Unicode-safe image I/O, atomic JSON repository (100% backward-compatible with legacy v1 JSONs + `.bak` protection), pluggable exporters, and optional Full-tier `inference/` plugin (`OpenVINOBackend`, `OnnxRuntimeBackend` for CUDA/DirectML/CPU, and `ModelAdapterRegistry` supporting `model_train_v2` 11-col ONNX/OV IR, legacy `v8n-0726`, and standalone `shenzhen-0526`).
- **`ui/`** — Thin PySide6 presentation layer with `CanvasTool` state machine (`SelectAndEditTool`, `CreateCornersTool`, `CreateBoxTwoClickTool`, `CreateBoxDragTool`), virtualized `FileListPanel`, `InspectorPanel`, and dynamically mounted `InferencePanel` (excluded in Lite builds).

## Docker Dev, Test & Linux Packaging (`debian:12`, glibc 2.36)

```bash
# Build reproducible Debian 12 Docker image
make build

# Run ruff lint + ruff format check + full pytest & offscreen Qt6 GUI suite
make check

# Verify Full & Lite headless smoke tests
make smoke-full
make smoke-lite

# Package Linux Lite / Full (.deb + portable .tar.gz + SHA256SUMS)
make dist-linux-lite
make dist-linux-full
```

## Windows 10/11 Packaging

```powershell
.\packaging\windows\build_windows.ps1 -Tier lite
.\packaging\windows\build_windows.ps1 -Tier full
```
## 本项目为纯vibe-coding所以没有基础设施建设，方便ai工作就行