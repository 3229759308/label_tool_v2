# 外挂模型解释器插件目录

将任意实现 `ModelAdapter` 协议的 `.py` 文件放入本目录、`/data/models/plugins/` 或环境变量 `ARMOR_LABELER_PLUGINS_DIR` 指定的目录，Full 档启动时会自动加载并出现在右侧“解释器插件”下拉框中（无需修改主程序代码）。

## 最小插件示例（例如今年新 6 点异形装甲板）

```python
from armor_labeler.domain.models import Annotation, AnnotationSource
from armor_labeler.domain.presets import PresetSpec


class CustomSixPointPlugin:
    adapter_id = "rm_armor_6pt"
    display_name = "新异形装甲板 (6 点插件)"
    description = "输出 [1, N, 15]：6 个有序关键点 (x0..y5) + class_id + color_id + conf"
    default_preset_id = "rm_armor_6pt"
    supports_custom_geometry = False
    provided_presets = (
        PresetSpec(
            preset_id="rm_armor_6pt",
            name="异形装甲板 · 6点",
            color_names=("蓝", "红", "暗"),
            class_names=("步兵", "英雄", "前哨站"),
            point_names=("P0", "P1", "P2", "P3", "P4", "P5"),
            closed=True,
        ),
    )

    def can_decode(self, raw_output, metadata) -> bool:
        return raw_output.ndim == 3 and raw_output.shape[0] == 1 and raw_output.shape[2] == 15

    def preprocess(self, image_bgr, input_hw, config):
        from armor_labeler.infrastructure.inference.preprocess import prepare_blob
        blob, meta = prepare_blob(image_bgr, input_hw=input_hw, mode="letterbox", rgb=True, normalize=True, pad_value=114)
        return blob, {"meta": meta}

    def decode(self, raw_output, preprocess_meta, config, preset):
        ...


ADAPTERS = [CustomSixPointPlugin()]
```
