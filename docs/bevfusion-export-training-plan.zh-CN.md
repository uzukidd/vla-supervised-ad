# 使用导出的路面 BEV 数据训练与测试 BEVFusion：实施方案

[English version](bevfusion-export-training-plan.en.md) | **中文版**

本方案基于本地真实代码与导出文件制定，并已执行全量只读数据核验。**当前完成的是方案与数据核验工具，尚未实现训练适配，也未启动 GPU 训练。**

## 1. 当前实际状况

项目根目录：`D:\wsl_workplace\vla-supervised-ad`；WSL 对应 `/mnt/d/wsl_workplace/vla-supervised-ad`。

已确认用户所指的是项目内的 [BEVFusion 代码](../models/bevfusion/README.md)，不是另一个 `D:\Workplace\bevfusion` 副本。

本次默认使用 [20261026_095449_949291_60a8 导出](../output/bev_dataset/20261026_095449_949291_60a8/dataset.json)。这是发现的较新且完整的导出，后续应显式固定这一版本，不自动混入其他导出。

| 检查项 | 实际结果 |
|---|---|
| 数据格式 | `nuscenes-surface-bev`，format_version=1 |
| 原始数据版本 | `v1.0-trainval` |
| 数量 | 26 个场景，1036 个唯一 sample |
| 每帧媒体 | 六相机当前图像 + 一帧原始 LiDAR |
| 导出网格 | 500×500；0.2 m；100 m×100 m |
| 源标签分辨率 | 全部来自 0.5 m 源网格；导出 0.2 m 只是重采样 |
| 类别 | 0 未分配；1 sidewalk；2 road；3 vegetation；4 crosswalk |
| 有效标签覆盖率 | 最低 12.2544%，平均 27.2985%，最高 50.2384% |
| 媒体引用 | 7252 个逐帧引用在 WSL 中均可解析 |
| 标签数组 | 未发现形状、类别 ID、valid 一致性问题 |
| 未来帧标签证据 | 1010 帧明确标记包含未来帧证据 |
| 划分 | 导出未指定 train/val/test；WSL 未安装 devkit，尚未核算官方划分交集 |

核验报告：[export_audit.json](../outputs/bevfusion_training_plan/export_audit.json)。核验覆盖结构、数组和媒体路径，不等于标签语义已正确、所有图像已完整解码、标定已验证或模型 CUDA 算子已通过。

每帧 NPZ 的真实字段：

```text
labels         uint8  [500,500]   # 0 表示未知，不是背景
valid_mask     bool   [500,500]
observed_mask  bool   [500,500]   # 场景融合中有观测，不保证当前帧可见
inferred_mask  bool   [500,500]   # 这一版均为 false
support_count  uint64 [500,500]   # 源格支持数重采样，不是独立观测次数
```

标签来源是整个场景的染色点云融合后压平，数据中没有训练检测所需的完整物体 3D 框。第一阶段应做 **BEV 路面/地表语义分割**。另外 vegetation 不一定是地面，应准确称为压平后的语义区域，而不是每类都对应物理地平面。

## 2. 推荐第一版训练目标

采用现有 Camera+LiDAR 编码和 BEV 融合结构，训练四通道分割头：

```text
输入：当前帧六相机图像 + 原始、未染色 LiDAR
监督：sidewalk / road / vegetation / crosswalk + 有效性掩码
模型网格：原生 LiDAR XY，两个轴 [-50,50) m，0.5 m/格，200×200
损失：masked sigmoid focal 或 masked BCE
输出：四类概率图；按验证集确定的阈值生成二值图
```

第一版沿用四个独立 sigmoid 输出，最贴近原 BEVFusion 分割头。虽然当前导出标签互斥，这条路线并不强制输出互斥；若最终必须单类别输出，可另做 softmax+交叉熵实验，同时更换评估协议。

**0 未分配只作 ignore，不作为第五个待学习类别。** 当前 72.7% 左右格子缺少有效标签，将它们当负样本会错误地训练模型。

下游若需要道路层，可显式将 `road OR crosswalk` 合并，训练时保留 crosswalk 独立类别。sidewalk 默认不并入车辆道路；这仍然不是无障碍 free space，需要独立障碍物层。

**先用 0.5 m 而不是直接训练 500×500。** 源标签本身是 0.5 m，0.2 m 导出没有增加真实边界细节。先完成原分辨率基线，再决定是否需要高分辨率预测及更精细标签。

SAM3 染色、支持数和未来帧融合点云都只作为教师监督/诊断，不能作为单帧学生输入。输入点字段按选定 loader 的真实处理方式组织；原始 nuScenes 文件有五字段，标准 loader 还会按 use_dim 和 sweep 处理生成强度/时间等输入，不能把语义 ID 填入其中冒充原始特征。

## 3. 第一优先级：解决运行环境

本机实测：RTX 5070 Ti，约 16 GB 显存，compute capability 12.0。WSL 的 `vla-supervised` 环境是 Python 3.12.14、PyTorch 2.14.1+cu132，包含 sm_120，基本 CUDA 矩阵乘法成功。

但该环境没有 MMCV、MMDetection、torchpack、mpi4py、nuScenes devkit 和外部 spconv。BEVFusion 原仓库要求 Python 3.8、PyTorch 1.9–1.10.2、MMCV 1.4.0、MMDetection 2.20.0；[原 Dockerfile](../models/bevfusion/docker/Dockerfile) 是 CUDA 11.3.1。**这套旧环境不能直接作为 Blackwell 显卡的训练方案，套 Docker 也不能消除架构兼容问题。**

两条可执行路线：

| 路线 | 需要的工作 |
|---|---|
| 本机 5070 Ti | 检查是否已有匹配环境，再建立独立 BEVFusion 环境；选择支持 Blackwell 的 torch/toolkit，移植或替换框架依赖与 CUDA 算子。它是一次兼容移植，不只是 pip 安装。 |
| 兼容旧栈的远端/其他 GPU | 在受原依赖支持的硬件上复现旧环境，修复当前 checkout 的接口问题，再接数据适配。这通常更快得到原代码基线。 |

保留现有 SAM3/EFFOcc 环境，避免直接降级破坏已有生成流程。若用新版 MMDetection3D 的 BEVFusion，需要确认地图分割头是否存在，并迁移本任务的分割适配，不能假设检测实现自动具有同样的 map 功能或权重兼容性。

源码 setup 还硬编码了较旧的 GPU 编译目标；只修改架构参数，不能使 CUDA 11.3 获得 sm_120 支持。正式训练前必须分别验证 voxelization、稀疏卷积、BEV pooling 和整个融合 batch 的前向/反向。当前只验证了基础 torch 运算，没有验证这些扩展。通过后再冻结完整依赖版本、nvcc 和编译器，不把未经实测的新版本列表宣称为可用环境。

## 4. 第二优先级：标签坐标适配

[真实帧元数据](../output/bev_dataset/20261026_095449_949291_60a8/frames/e93e98b63d3b40209056d129dc53ceee/frame.json) 规定：

```text
标签参考系：LiDAR 时间戳的 ego XY/yaw，压平在 global Z=0
列方向：+x，自车前方
行方向：-y
x = x_min + (col+0.5) × resolution
y = y_max - (row+0.5) × resolution
```

BEVFusion 原生标签布局是 `C×Nx×Ny`，两个索引沿原生 LiDAR 的 x、y 递增，不能按普通图片的 `H=y,W=x` 直接传入。

第一帧实际变换中，两者存在接近 90° 水平旋转和约 0.90 m 平移；**仅 transpose、旋转 90° 或 resize 都不够。**

建议保持模型和传感器原生 LiDAR 参考系，对标签做逆采样：

1. 构建模型输出格子中心，单位为米。
2. 若有三维增强，先使用 `lidar_aug_matrix` 的逆变换恢复原坐标。
3. 结合 `lidar_to_global` 与 `grid_to_global`，找到该位置在导出标签网格中的坐标。
4. 用最近邻读取原类别与 valid；越界一律无效。
5. 输出四通道 one-hot 与独立 valid mask。

源标签明确是 global Z=0 虚拟压平图。使用完整 3D 变换时，应为目标 XY 选取与该虚拟面一致的高度，或者明确实现并验证 yaw-only 二维仿射约定；不要把 LiDAR 的 z=0、global 的 Z=0 和真实路面视为同一平面。坡道/立交已经损失的高度无法由该标签恢复。

标签和 valid 必须完全同步变换；类别 ID 不能双线性插值。保留原导出，转换缓存另存。验收时用非对称 L 形标签、已知地标、真实点云进行叠加，并覆盖旋转、平移、缩放、翻转与像素中心；正方形数组的 shape 一致不能证明坐标正确。

## 5. 需要实现的代码清单

下表是 **待实施改动**，本方案未修改模型和训练代码。

| 模块 | 具体改动 |
|---|---|
| [数据集](../models/bevfusion/mmdet3d/datasets/nuscenes_dataset.py) | 增加读取导出 JSONL/frame 的 SurfaceBEVDataset，或将自定义标签按 sample_token 接入 NuScenesDataset。推荐直接读导出，避免纯分割还被检测 infos、地图扩展、框注释绑定。 |
| [标签加载](../models/bevfusion/mmdet3d/datasets/pipelines/loading.py) | 新增栅格标签 loader，替换原 LoadBEVSegmentation；按米制坐标逆采样，生成 one-hot 和 valid。原 loader 读的是官方 map layer，不能直接读 road/vegetation 自定义类。 |
| [格式化与收集](../models/bevfusion/mmdet3d/datasets/pipelines/formating.py) | 将新 valid 字段加入 Collect3D，明确张量/容器格式；原标签数组可走通用 collate，不能误认为它必然丢失。 |
| [增强](../models/bevfusion/mmdet3d/datasets/pipelines/transforms_3d.py) | 三维增强必须与标签同步；原 RandomFlip3D 只处理既有 mask，新 valid 也要翻；按实际加载顺序防止二次翻转。 |
| [分割头](../models/bevfusion/mmdet3d/models/heads/segm/vanilla.py) | 四类输出；对 unreduced focal/BCE 做 valid 加权；处理全无效样本。原实现会对全图求均值，没有 ignore。 |
| [融合模型](../models/bevfusion/mmdet3d/models/fusion_models/bevfusion.py) | 显式接受 valid 并传给 head；测试回传 valid；无标签推理只输出预测，不能强制取 GT。放进 kwargs 不会自动产生监督。 |
| [评估器](../models/bevfusion/mmdet3d/datasets/nuscenes_dataset.py) | TP/FP/FN 仅在 valid 上统计；验证选阈值、测试冻结，不能仅报告每个测试集上挑出的 iou@max。 |
| [训练配置](../models/bevfusion/configs/nuscenes/seg/fusion-bev256d2-lss.yaml) | 增加同级自定义叶配置，明确替换 train/val/test 数据集与 pipeline，关闭 object head、检测增强和框依赖。 |

源码静态核验还发现以下阻断项，必须早于正式训练解决：

1. [camera vtransform 调用](../models/bevfusion/mmdet3d/models/fusion_models/bevfusion.py#L133) 额外位置传入 img_metas，但 [BaseTransform.forward](../models/bevfusion/mmdet3d/models/vtransforms/base.py#L179) 无对应参数，标准 LSS 路径接口不一致。
2. [BaseTransform](../models/bevfusion/mmdet3d/models/vtransforms/base.py#L222) 调用 `get_cam_feats(img,mats_dict)`，但 [LSSTransform](../models/bevfusion/mmdet3d/models/vtransforms/lss.py#L62) 仅接收 x。需统一签名，并检查其他子类兼容性。
3. [BEVFusion.forward](../models/bevfusion/mmdet3d/models/fusion_models/bevfusion.py#L230) 强制 depths；不使用 depth loss 的 LSS 路径应允许 None。
4. [测试返回](../models/bevfusion/mmdet3d/models/fusion_models/bevfusion.py#L377) 无条件访问 gt_masks_bev，无 GT 推理会失败，应分开处理。
5. GTDepth 中对点坐标切片做原地修改；如保留需 clone，非 depth-loss 路径可去掉不必要的 GTDepth。

这些属于源码确认的问题，尚未通过完整模型运行复现；**只改 loader 不足以使此 checkout 可训练。**

此外，原 NuScenesDataset 读取 infos 时仍要求框字段，训练默认可能按空框过滤，父配置还用了检测类别均衡的 CBGSDataset。纯分割应使用普通自定义数据集，关闭空框过滤，移除 ObjectPaste/框范围过滤/框 Collect；GlobalRotScaleTrans 中无条件使用框的部分也要放宽。不能只删除检测头、仍沿用全部检测 pipeline。

## 6. 输入数据适配契约

输入使用导出里的相对媒体链接，固定六相机顺序。各相机有独立时间戳，应直接利用各自的 camera_to_global 与 LiDAR 的 lidar_to_global：

```text
camera2lidar = inverse(lidar_to_global) @ camera_to_global
lidar2camera = inverse(camera2lidar)
lidar2image  = padded_K @ lidar2camera
```

按模型要求构造 camera_intrinsics、camera2ego、lidar2ego、camera2lidar、lidar2camera、lidar2image、图像和 LiDAR 增强矩阵、metas。若沿用原 dataset 的矩阵定义，需同时核对其传感器时间戳约定与 ego 参考系；矩阵维度按实际后端验证。

当前导出只有当前 LiDAR 引用，没有完整打包历史 sweeps 元数据。第一版关闭标准九 sweep 加载；需要历史输入时再从原始 nuScenes 补记录，不能拿场景融合标签点云代替输入。

## 7. 损失与标签协议

四类 ID 1–4 转为四通道 one-hot，在有效格子内监督。示意：

```python
# loss_map 是逐元素 BCE/focal，形状 [B,4,Nx,Ny]
weights = valid_mask[:, None].to(loss_map.dtype).expand_as(loss_map)
loss = (loss_map * weights).sum() / weights.sum().clamp_min(1)
```

无有效标签样本可在训练前筛除，或返回可求导零损失。加类别权重时明确归一化方式。

仅把 valid 加进 loader 或 Collect 不够：原 forward 的 kwargs 并未消费它，必须贯通 **loader→增强→Collect→forward→head→evaluator**。不能给四通道填全 0 来冒充未知。

这个协议只在已标注地表证据上约束模型，不能保证在墙、车辆、未知区域自动输出“不可通行”。若要学习完整背景或可见性，需要补可靠负类/可见性标注，不能把网络高概率直接解释为已观测安全空间。

support_count 不是概率，也不是当前帧可见性，不可直接作为独立点数累加或无上限置信度权重；同一源格支持已重复采样。先用均匀有效权重做基线。

## 8. 划分与前后帧监督协议

不能按帧随机 8:1:1。相邻帧共享整场景融合标签，且输入高度相似。

- 安装 devkit 后先核对当前 26 个场景与官方 train/val 的交集。
- 自定义开发划分按 scene，并进一步检查 log、相邻路线和地理重叠。比如 18/4/4 只是数量建议，不是已确认无泄漏的划分。
- 同一 scene 的所有帧及标签融合来源必须留在同一集合。
- 官方 val 的伪标签若参与训练，该场景不能再宣称为未接触的官方验证集。
- 固定导出版本、划分文件、随机种子、类别表、教师配置。

未来帧用来生成**离线静态地图训练标签**是合理的，前提是学生实时输入不含未来信息，并明确评估目标。本数据的 observed_mask 表示场景融合中的直接支持，不是当前帧可见性。因果可见空间/free-space 需要另行定义标签。

留出一部分人工核验测试标签；否则指标主要表示“学生与 SAM3 伪标签一致程度”，不是对真实道路的准确率。

## 9. 分阶段训练测试步骤

| 阶段 | 工作 | 验收条件 |
|---|---|---|
| 0 数据核验 | 执行已提供的只读脚本、抽检预览 | 数量/类别/路径通过，人工确认典型标签 |
| 1 环境与接口 | 决定现代移植或兼容硬件旧栈，修接口，编译算子 | 关键算子与融合模型单 batch 前后向成功 |
| 2 数据适配 | JSONL 数据集、split、坐标转换、masked loss/eval | 非对称图形与点云叠加正确，valid 不丢失 |
| 3 小样本过拟合 | 8–16 帧、先关随机增强和 AMP | loss 降低、已标注结构可记忆；否则先排查对齐 |
| 4 开发训练 | 分场景验证，先训练头再谨慎解冻 | 有限损失、逐类指标合理、显存与速度可接受 |
| 5 正式评估 | 固定 checkpoint 与阈值，留出场景测试 | 保存逐类指标、距离分组、困难/未知区域可视化 |
| 6 输出部署数据 | 概率、二值图与坐标元数据 | 下游无需猜测轴向就能转换为米制区域 |

建议起步配置（不是已实测最优参数）：单 GPU batch=1、图像 256×704、四输出通道、200×200 BEV、2–4 workers、无历史 sweeps；微调参考原 AdamW 1e-4，骨干可用更低学习率。先跑几百步测显存/耗时，再决定 epoch；FP32 单批稳定后验证混合精度。原八卡默认不能直接照搬到 16 GB 单卡。

六类别官方 map checkpoint 与四类输出的最后分类层不兼容。应显式移除/重建不匹配分类层并审计权重加载结果，或只初始化兼容的编码器/decoder。`strict=False` 不会自动解决同名 tensor 尺寸冲突；也不能默认 road 与官方 drivable_area、sidewalk 与 walkway 的语义完全等价。类别变化后不应盲目恢复旧优化器状态。

## 10. 训练和测试入口

当前真实入口是 [train.py](../models/bevfusion/tools/train.py) 与 [test.py](../models/bevfusion/tools/test.py)。建议未来自定义配置放到原 seg 层级的同级叶配置 `custom-surface-fusion.yaml`，保留父配置递归机制，显式替换数据 pipeline。

以下是 **适配完成后的调用模板**，当前未创建此配置，不能在未改代码时直接运行：

```bash
# 在已验证的独立训练环境中、models/bevfusion 目录执行。
torchpack dist-run -np 1 python tools/train.py \
  configs/nuscenes/seg/custom-surface-fusion.yaml \
  --run-dir runs/custom-surface/dev

torchpack dist-run -np 1 python tools/test.py \
  configs/nuscenes/seg/custom-surface-fusion.yaml \
  runs/custom-surface/dev/epoch_XX.pth \
  --eval map --out runs/custom-surface/dev/heldout_predictions.pkl
```

`epoch_XX.pth` 是占位符。若选择现代后端，launcher 和配置格式应按实际移植调整。

当前 train 的覆盖参数在 recursive_eval 前展开，test 的 --cfg-options 在展开后修改。测试时只改顶层 map_classes/dataset_root，不会更新已展开的 head/dataset/pipeline 配置。建议统一展开顺序，或使用检查过的完整实验配置。

今后数据准备、训练、测试、推理等可复用入口放到项目 scripts，提供 `.sh` 与 `.bat`；Windows 入口调用 WSL，不尝试原生编译 Linux CUDA 训练栈。

## 11. 本次已经可运行的内容

已新增并运行全量核验：

- [核验逻辑](../scripts/audit_bevfusion_export.py)
- [WSL 入口](../scripts/audit_bevfusion_export.sh)
- [Windows 入口](../scripts/audit_bevfusion_export.bat)

它们使用已有 WSL `vla-supervised` 环境，读取导出，不安装包、不新建环境、不修改原标签、不训练模型。报告同名存在时会拒绝覆盖，重跑换一个报告名。

WSL 中，从项目根目录运行：

```bash
bash scripts/audit_bevfusion_export.sh \
  --export-root /mnt/d/wsl_workplace/vla-supervised-ad/output/bev_dataset/20261026_095449_949291_60a8 \
  --runtime \
  --output /mnt/d/wsl_workplace/vla-supervised-ad/outputs/bevfusion_training_plan/export_audit_repeat.json
```

Windows 中，从项目根目录运行，参数仍使用 WSL 路径：

```bat
scripts\audit_bevfusion_export.bat --export-root /mnt/d/wsl_workplace/vla-supervised-ad/output/bev_dataset/20261026_095449_949291_60a8 --runtime --output /mnt/d/wsl_workplace/vla-supervised-ad/outputs/bevfusion_training_plan/export_audit_repeat.json
```

## 12. 后续实施交付

1. 已验证的独立训练环境、完整版本锁定和 CUDA 算子检查报告。
2. 数据适配器、米制坐标采样器、按场景/路线划分文件。
3. mask-aware head/model/evaluator 和修正后的 LSS 接口。
4. 数据准备、训练、评估、预测双端脚本。
5. 小样本过拟合结果、留出集指标、checkpoint、叠加图。
6. 每帧概率数组、语义图、坐标元数据；可另输出 road 合并层及障碍层。

当前数据可以成为训练监督来源，但仍需完成环境、坐标和 ignore-aware 训练适配。数据核验通过不等于训练已就绪；本方案没有修改模型代码，也没有启动正式训练。
