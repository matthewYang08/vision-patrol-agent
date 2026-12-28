# 视觉巡检 Agent

基于 2024 年获全国二等奖的智慧社区巡检机器人项目改造。原竞赛项目中，我负责 YOLOv8 检测全流程，包括数据处理与增强、模型训练、小车部署和调优。2026 年作品复用竞赛权重，将交通标识、人偶、火情、电动车、红绿灯接入统一巡检事件协议，再做分级、去重、证据关联和自动复核。

## 一分钟复跑

Python 3.10+。以下合成检测样例无需下载模型、联网或访问竞赛素材。

```sh
python app/replay_patrol.py judge --observations eval/public_observations.json --out demo-report.json
```

报告中，火情生成紧急工单并关联同帧楼宇框；低置信红灯进入复核队列。完整回归测试的图片基线需要 Pillow 和 NumPy。

```sh
python -m pip install pillow numpy
python -m unittest discover -s tests -v
python eval/run_eval.py
```

## 复核怎么走

规则 Agent 对待复核项先找同巡检、同点位、同目标组的额外帧。有冲突则转人工；证据不足时，可裁剪原图重新调用 YOLO。候选框回投后经 IoU 匹配，再用类别与置信度判断是否支持原结果。仍无足够证据时进入人工队列。JSON 记录每次动作、证据和状态，人工回写通过原报告指纹绑定，保留初判和原始证据。

| 部分 | 入口 |
| --- | --- |
| 准备并运行本地检测、导出标注图 | [app/replay_patrol.py](app/replay_patrol.py) 的 ``detect --manifest … --assets … --out … --review`` |
| 纯 JSON 初判 | [app/agent/patrol.py](app/agent/patrol.py) |
| 自动复核与人工回写 | [app/agent/review.py](app/agent/review.py) |

如有已授权的自备图片及各模块 Ultralytics 检测权重，可以安装 ``requirements-yolo.txt``，参考 [清单字段](docs/manifest.md) 使用 CPU 回放。Ultralytics 为独立第三方依赖，使用和分发遵循 [Ultralytics 许可条款](https://www.ultralytics.com/license)。

## 验证范围

本地竞赛资产的 Windows CPU 回放覆盖 6 张样图及 5 个模块。16 个框归并为 8 条事件、3 张工单，1 张紧急。4 个低置信检测框触发裁剪重推理，结果均进入人工队列。样例结果用于说明链路和异常处置；ROS 实车联调、云端部署及独立样本效果仍待验证。公开版提供自造样例，竞赛权重、原图和本地原始报告由项目所有者保管。复核的状态、工具轨迹和人工接管参考了 [LangGraph](https://github.com/langchain-ai/langgraph) 与 [Pydantic AI](https://github.com/pydantic/pydantic-ai)，实现采用 Python 规则。
