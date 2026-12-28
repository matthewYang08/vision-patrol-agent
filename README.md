# 视觉巡检 Agent｜2026 工程化延伸

将 YOLOv8 五模块检测结果转成可回查的巡检工单，按证据复检或转人工，展示 AI 应用集成与测试评测能力。项目基于 2024 年获全国二等奖的智慧社区巡检机器人团队项目。

## 演示 · 合成示例

| 输入证据 | 系统判断 |
| --- | --- |
| 火情框中心位于同帧楼宇框内 | 生成 L3 紧急工单，并保存两个框的关联 |
| 红灯置信度 0.64，低于 0.65 | 加入待复核队列 |

[查看合成检测输入](eval/public_observations.json)。初判输出的计数节选如下。

```json
{"images": 2, "detections": 3, "events": 3, "tickets": 1, "urgent": 1, "review": 1}
```

## 流程

交通标识、人偶、火情、电动车、红绿灯 → 统一事件 → 分级、同点位去重和关联 → 查询同目标补充帧或裁剪重推理 → 证据不足转人工 → JSON 回写审核结论。

规则 Agent 使用 Python 实现。自备有使用授权的图片和权重时，检测入口还可导出逐框标注及工具调用记录。[模型回放清单与入口](docs/manifest.md)

## 快速运行

Python 3.10+，在仓库根目录执行。Pillow 和 NumPy 用于图片回归测试，合成检测 JSON 初判可单独用标准库运行。输出文件名需尚未存在。

```sh
python -m pip install Pillow numpy
python -B app/replay_patrol.py judge --observations eval/public_observations.json --out demo-report.json
python -B -m unittest discover -s tests -v
```

## 验证结果与边界

- **本地 Windows CPU 回放**：6 张竞赛样图，16 个检测框归并为 8 条事件，生成 3 张工单，其中 1 张紧急。4 个低置信框触发二次推理，结果全部转人工。
- **验证代码**：25 项回归测试通过。原判断规则的 7 条样例另外通过，可运行 `python -B eval/run_eval.py`。回放数量说明链路覆盖范围。
- **范围**：2026 版本实测为离线回放，无本地大模型、ROS 实车联调或云端部署实测。公开仓库仅提供合成输入和测试图，竞赛权重、原图和完整回放记录保留在本地。自备权重回放可安装 `requirements-yolo.txt`，并遵守 [Ultralytics 的使用条款](https://www.ultralytics.com/license)。

## 个人职责

在 2024 年团队竞赛项目中负责 YOLOv8 检测全流程，包括数据集处理与增强、模型训练、ROS 小车 CPU 部署与调优。2026 年复用原竞赛权重，将检测扩展为事件判断和证据复核。状态和人工接管的设计参考 [LangGraph](https://github.com/langchain-ai/langgraph) 与 [Pydantic AI](https://github.com/pydantic/pydantic-ai)。
