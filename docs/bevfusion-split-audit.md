# BEVFusion / nuScenes split audit

[中文版](#中文核验结论)

## Verified findings

The original converter [nuscenes_converter.py](../models/bevfusion/tools/data_converter/nuscenes_converter.py#L47) uses official nuScenes scene lists: `splits.train` and `splits.val` for `v1.0-trainval`. Scenes are not randomly split by individual frames. The official full dataset has 700 training, 150 validation and 150 test scenes; the trainval release contains the first two groups. Mini uses a separate 8/2 debug split and should not be treated as a new held-out dataset for a full-train pretrained checkpoint.

Official source: [nuScenes devkit split definitions](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/utils/splits.py). The audit downloads the file, parses literal lists with AST, never executes the downloaded Python, and records its SHA256.

The two existing preview runs are both **scene-0001, official TRAIN**. They are valid execution checks, not held-out generalization evidence. This should have been checked before selecting samples for demonstrating unseen performance. The result gallery now prominently identifies the training-scene status.

Export intersection:

| Split | Scenes | Samples |
|---|---:|---:|
| Train | 18 | 716 |
| Validation | 8 | 320 |
| Test | 0 | 0 |

Validation scenes in this export: `scene-0003`, `scene-0012`, `scene-0013`, `scene-0014`, `scene-0015`, `scene-0016`, `scene-0017`, `scene-0018`.

The local checkpoint contains only `state_dict`, without an exact training manifest. Standard repository training follows the official split, and its README presents this checkpoint for validation evaluation, but weights alone cannot prove exactly which samples its creator used. No official-val inference or metric has been added as part of this split audit.

The current inference code uses RGB, raw LiDAR, calibration and poses as inputs. Teacher label arrays are loaded after prediction for visualization. This does not remove the separate pretrained-training-set exposure issue. Future-frame scene-fused labels are another distinct protocol issue: valid as offline static-map supervision if isolated by scene, not as causal sensor inputs or current-frame visibility ground truth.

Recommended protocol: train/fine-tune only on the 716 official-train exported samples, preserve the 320 validation samples for evaluation, and reserve an untouched subset or official test for final claims after tuning. Replacing the task head or freezing the backbone does not erase the backbone's pretraining exposure. Predictions on official training scenes cannot become unseen-data evidence by renaming a local split.

Artifacts: [machine-readable audit](../outputs/bevfusion_split_audit/official_verified/split_audit.json), [train sample tokens](../outputs/bevfusion_split_audit/official_verified/train_sample_tokens.txt), [validation sample tokens](../outputs/bevfusion_split_audit/official_verified/val_sample_tokens.txt), [saved official source](../outputs/bevfusion_split_audit/official_verified/official_splits_source.py.txt). Audit code: [Python](../scripts/audit_bevfusion_splits.py), [WSL](../scripts/audit_bevfusion_splits.sh), [Windows](../scripts/audit_bevfusion_splits.bat).

## 中文核验结论

原版 BEVFusion 使用 nuScenes 官方按 **scene** 划分的列表，而不是随机拆帧。完整版为 train 700、val 150、test 150 个场景；`v1.0-trainval` 是 train 与 val 的数据发布包名称，不表示两组都参与训练。mini 的 8/2 是调试划分，不是完整预训练模型的新独立测试集。`train_detect`、`train_track` 是训练集内部子集，标准 `train` 是二者并集。

**之前两次预览都来自 scene-0001，属于官方 train。** 因此只能说明权重加载及推理流程跑通，不能证明未见场景泛化。先前选样本前应检查这一点；结果总览已补上明确标记。

当前导出中：18 个 train 场景、716 帧；8 个 val 场景、320 帧；没有 test。val 是 scene-0003 与 scene-0012 至 scene-0018，不能将编号连续性当成划分规则。完整清单见上方机器报告与 token 文件。

权重只有 state_dict，无训练日志或样本清单，所以不能仅凭权重断言作者实际训练来源。仓库标准流程使用官方划分，README 将该分割权重列在验证集结果下；这与“拥有可独立核验的该权重训练清单”仍有区别。本次划分核验未新增 val 推理或指标。

推理脚本中，自己的标签只在模型预测后用于画图，不是输入。这不排除预训练阶段见过同一场景。整场景前后帧融合标签属于另一类问题：作为离线静态地图监督可以合理使用，但必须隔离场景来源，不能当作实时输入或当前可见性真值。

后续建议只用官方 train 的716帧训练任务头，官方 val 的320帧用于验证；阈值和超参数调完后，最终结论另保留未触碰数据或用官方test协议。换头、冻结骨干都不会消除预训练场景暴露，不能把官方train重新命名为本地test就认为独立。
