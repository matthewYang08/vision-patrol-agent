# 本地模型回放清单

公开的合成检测 JSON 可直接给 ``judge`` 使用。``detect`` 接收另一个 JSON 清单：顶层 ``weights`` 将检测器名称映射为本地权重相对路径，``frames`` 为样本数组。每条样本包含 ``id``、``visit``、``location``、``scene``、``detectors`` 和 ``image``。权重和图片都以 ``--assets`` 指定的目录为根。输出路径需尚未存在。场景支持 ``normal``、``night``、``rain``、``low_light``。

```json
{
  "weights": {"fire": "weights/fire.pt", "building": "weights/building.pt"},
  "frames": [
    {"id": "fire-01", "visit": "demo-01", "location": "block-a", "scene": "normal", "detectors": ["fire", "building"], "image": "images/demo.jpg"}
  ]
}
```

其他检测器和需要的模型标签见 [DETECTORS](../app/agent/patrol.py)。只有确认多帧包含同一目标且取自同一状态采集窗口时，才在这些条目里提供相同的 ``review_group``。JSON 写回请运行 ``python app/replay_patrol.py resume-review --help``。
