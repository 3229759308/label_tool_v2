"""Full-tier inference tests: synthetic ONNX models across OpenVINO & ORT + all 3 model adapters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from armor_labeler.application import InferenceSettings
from armor_labeler.domain import PresetRegistry
from armor_labeler.infrastructure.inference import InferencePlugin

onnx = pytest.importorskip("onnx")
pytestmark = pytest.mark.full


def _make_constant_output_onnx(
    path: Path,
    input_hw: tuple[int, int],
    output_array: np.ndarray,
    props: dict[str, str] | None = None,
) -> Path:
    """Create a tiny valid ONNX graph taking images [1,3,H,W] and emitting a constant tensor."""
    in_h, in_w = input_hw
    inp = onnx.helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, [1, 3, in_h, in_w])
    out = onnx.helper.make_tensor_value_info(
        "output", onnx.TensorProto.FLOAT, list(output_array.shape)
    )

    const_node = onnx.helper.make_node(
        "Constant",
        inputs=[],
        outputs=["const_out"],
        value=onnx.helper.make_tensor(
            "const_val",
            onnx.TensorProto.FLOAT,
            list(output_array.shape),
            output_array.astype(np.float32).ravel().tolist(),
        ),
    )
    # Keep images connected via zero-scaled ReduceSum so OpenVINO/ORT preserve input cleanly
    reduce_node = onnx.helper.make_node(
        "ReduceSum", inputs=["images"], outputs=["sum_in"], keepdims=0
    )
    zero_const = onnx.helper.make_node(
        "Constant",
        inputs=[],
        outputs=["zero_f"],
        value=onnx.helper.make_tensor("zero_val", onnx.TensorProto.FLOAT, [], [0.0]),
    )
    mul_node = onnx.helper.make_node("Mul", inputs=["sum_in", "zero_f"], outputs=["zero_term"])
    add_node = onnx.helper.make_node("Add", inputs=["const_out", "zero_term"], outputs=["output"])

    graph = onnx.helper.make_graph(
        [const_node, reduce_node, zero_const, mul_node, add_node],
        "synthetic_detector",
        [inp],
        [out],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    if props:
        onnx.helper.set_model_props(model, props)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize("backend_name", ["openvino", "onnxruntime"])
def test_armor_v2_11col_adapter_and_coordinate_recovery(tmp_path: Path, backend_name: str):
    # Original image 1280x720 -> letterboxed to 640x640 (scale=0.5, pad_left=0, pad_top=140)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Expected original corners: (100,200), (100,300), (200,300), (200,200)
    # In 640x640 letterbox coords: x*0.5 + 0, y*0.5 + 140
    row_valid = [50.0, 240.0, 50.0, 290.0, 100.0, 290.0, 100.0, 240.0, 1.0, 0.0, 0.92]
    row_low = [10.0, 150.0, 10.0, 180.0, 30.0, 180.0, 30.0, 150.0, 0.0, 1.0, 0.20]
    arr = np.array([[row_valid, row_low]], dtype=np.float32)

    onnx_path = _make_constant_output_onnx(
        tmp_path / f"v2_{backend_name}.onnx",
        (640, 640),
        arr,
        props={"output_fields": "xLT,yLT,xLB,yLB,xRB,yRB,xRT,yRT,class_id,color_id,confidence"},
    )

    plugin = InferencePlugin()
    presets = PresetRegistry()
    settings = InferenceSettings(
        backend=backend_name,
        adapter="auto",
        model_path=str(onnx_path),
        confidence=0.70,
        providers=["CPUExecutionProvider"],
    )

    anns, provider = plugin.predict(frame, settings, presets.get("armor_v2"))
    assert len(anns) == 1
    assert anns[0].class_id == 1
    assert anns[0].color_id == 0
    assert abs((anns[0].confidence or 0.0) - 0.92) < 1e-4
    np.testing.assert_allclose(
        anns[0].points,
        [[100.0, 200.0], [100.0, 300.0], [200.0, 300.0], [200.0, 200.0]],
        atol=1e-3,
    )
    assert provider

    # With ONNX class_names metadata, decoding into unified rm_armor maps class 1 ("前哨站") -> 6 automatically!
    onnx_meta_path = _make_constant_output_onnx(
        tmp_path / f"v2_meta_{backend_name}.onnx",
        (640, 640),
        arr,
        props={
            "output_fields": "xLT,yLT,xLB,yLB,xRB,yRB,xRT,yRT,class_id,color_id,confidence",
            "class_names": '{"0": "3 号步兵", "1": "前哨站"}',
            "color_names": '{"0": "蓝", "1": "红", "2": "暗"}',
        },
    )
    anns_rm, _ = plugin.predict(
        frame,
        InferenceSettings(
            backend=backend_name,
            adapter="auto",
            model_path=str(onnx_meta_path),
            confidence=0.70,
            providers=["CPUExecutionProvider"],
        ),
        presets.get("rm_armor"),
    )
    assert len(anns_rm) == 1
    assert anns_rm[0].preset_id == "rm_armor"
    assert (anns_rm[0].color_id, anns_rm[0].class_id) == (0, 6)


def test_v8n_0726_and_shenzhen_0526_adapters(tmp_path: Path):
    presets = PresetRegistry()
    plugin = InferencePlugin()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. v8n_0726: [1, 21, 2] -> color_id=1 (0.95), class_id=3 (0.90), product=0.855
    v8n_out = np.zeros((1, 21, 2), dtype=np.float32)
    v8n_out[0, 1, 0] = 0.95
    v8n_out[0, 4 + 3, 0] = 0.90
    v8n_out[0, 13:21, 0] = [100.0, 100.0, 100.0, 160.0, 160.0, 160.0, 160.0, 100.0]
    v8n_onnx = _make_constant_output_onnx(tmp_path / "v8n.onnx", (480, 640), v8n_out)

    anns_v8, _ = plugin.predict(
        frame,
        InferenceSettings(
            backend="onnxruntime",
            adapter="auto",
            model_path=str(v8n_onnx),
            confidence=0.70,
            preprocess="stretch",
            providers=["CPUExecutionProvider"],
        ),
        presets.get("armor_corners"),
    )
    assert len(anns_v8) == 1
    assert (anns_v8[0].color_id, anns_v8[0].class_id) == (1, 3)

    # 2. shenzhen_0526: [1, 2, 22] -> row 0 valid red 3-infantry, row 1 unknown class (skipped)
    sz_out = np.zeros((1, 2, 22), dtype=np.float32)
    sz_out[0, 0, :8] = [50.0, 50.0, 50.0, 100.0, 100.0, 100.0, 100.0, 50.0]
    sz_out[0, 0, 8] = 4.0  # sigmoid(4) > 0.98
    sz_out[0, 0, 10] = 5.0  # color index 1 (Red)
    sz_out[0, 0, 13 + 3] = 5.0  # class index 3 (3号步兵)

    sz_out[0, 1, :8] = [200.0, 200.0, 200.0, 250.0, 250.0, 250.0, 250.0, 200.0]
    sz_out[0, 1, 8] = 4.0
    sz_out[0, 1, 13:22] = -1.0  # all <= 0 -> unknown class -> must be filtered out
    sz_onnx = _make_constant_output_onnx(tmp_path / "sz.onnx", (640, 640), sz_out)

    anns_sz, _ = plugin.predict(
        frame,
        InferenceSettings(
            backend="onnxruntime",
            adapter="auto",
            model_path=str(sz_onnx),
            confidence=0.70,
            providers=["CPUExecutionProvider"],
        ),
        presets.get("rm_armor"),
    )
    assert len(anns_sz) == 1
    assert (anns_sz[0].color_id, anns_sz[0].class_id) == (1, 3)

    # Same shenzhen-0526 model decoded into 2-class armor_v2 maps "3 号步兵" (3) -> 0 without dropping!
    anns_sz_v2, _ = plugin.predict(
        frame,
        InferenceSettings(
            backend="onnxruntime",
            adapter="auto",
            model_path=str(sz_onnx),
            confidence=0.70,
            providers=["CPUExecutionProvider"],
        ),
        presets.get("armor_v2"),
    )
    assert len(anns_sz_v2) == 1
    assert (anns_sz_v2[0].color_id, anns_sz_v2[0].class_id) == (1, 0)


def test_external_drop_in_6point_model_plugin_loads_and_decodes(tmp_path: Path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "six_point_plugin.py").write_text(
        """
from armor_labeler.domain.models import Annotation, AnnotationSource
from armor_labeler.domain.presets import PresetSpec
from armor_labeler.infrastructure.inference.preprocess import prepare_blob

SIX_PT_PRESET = PresetSpec(
    preset_id="future_armor_6pt",
    name="未来异形装甲板 (6点)",
    color_names=("蓝", "红"),
    class_names=("新装甲",),
    point_names=("P0", "P1", "P2", "P3", "P4", "P5"),
    closed=True,
)


class SixPointAdapter:
    adapter_id = "future_armor_6pt"
    display_name = "未来 6 点插件"
    description = "输出 [1, N, 15]：6 个有序关键点"
    default_preset_id = "future_armor_6pt"
    supports_custom_geometry = False
    provided_presets = (SIX_PT_PRESET,)

    def can_decode(self, raw_output, metadata):
        return raw_output.ndim == 3 and raw_output.shape[0] == 1 and raw_output.shape[2] == 15

    def preprocess(self, image_bgr, input_hw, config):
        blob, meta = prepare_blob(image_bgr, input_hw=input_hw, mode="stretch", rgb=True, normalize=True)
        return blob, {"meta": meta}

    def decode(self, raw_output, preprocess_meta, config, preset):
        row = raw_output[0, 0]
        pts = [(float(row[i * 2]), float(row[i * 2 + 1])) for i in range(6)]
        return [
            Annotation(
                preset_id=preset.preset_id,
                color_id=int(round(float(row[13]))),
                class_id=int(round(float(row[12]))),
                points=tuple(pts),
                confidence=float(row[14]),
                source=AnnotationSource.MODEL,
            )
        ]


ADAPTERS = [SixPointAdapter()]
""",
        encoding="utf-8",
    )

    plugin = InferencePlugin(plugin_dirs=[plugin_dir])
    assert "future_armor_6pt" in plugin.adapters.available_ids()
    presets = PresetRegistry()
    for spec in plugin.adapters.provided_presets():
        presets.register(spec)
    assert "future_armor_6pt" in presets

    out_6pt = np.array(
        [[[10, 10, 10, 40, 30, 60, 60, 40, 60, 10, 30, 0, 0, 1, 0.94]]], dtype=np.float32
    )
    onnx_6pt = _make_constant_output_onnx(tmp_path / "future_6pt.onnx", (480, 640), out_6pt)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    anns, _ = plugin.predict(
        frame,
        InferenceSettings(
            backend="onnxruntime",
            adapter="auto",
            model_path=str(onnx_6pt),
            providers=["CPUExecutionProvider"],
        ),
        presets.get("future_armor_6pt"),
    )
    assert len(anns) == 1
    assert len(anns[0].points) == 6
    assert (anns[0].color_id, anns[0].class_id) == (1, 0)


def test_real_legacy_openvino_xml_inference_if_mounted():
    xml_path = Path("/data/models/baselines/yolo26n_pose_color_qat_int8.xml")
    if not xml_path.is_file():
        pytest.skip(f"Baseline OpenVINO IR not mounted at {xml_path}")

    plugin = InferencePlugin()
    presets = PresetRegistry()
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    anns, provider = plugin.predict(
        frame,
        InferenceSettings(backend="openvino", adapter="auto", model_path=str(xml_path)),
        presets.get("armor_v2"),
    )
    assert "OpenVINO" in provider
    assert isinstance(anns, list)
