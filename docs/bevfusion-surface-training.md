# BEVFusion: trained four-class surface head

[中文版 / Chinese version](#中文使用说明)

The adaptation has been implemented and **a complete six-epoch run finished** on the exported dataset. This is frozen-backbone task-head training, not end-to-end training of BEVFusion and not an official nuScenes benchmark score.

## Completed run

- Export: [dataset definition](../output/bev_dataset/20261026_095449_949291_60a8/dataset.json).
- Official scene split: 18 train scenes / 716 frames; 8 validation scenes / 320 frames. Every training epoch used all 716 frames. No debug truncation was enabled. Validation samples never entered optimizer updates or training BN statistics.
- Inputs: current-frame six RGB cameras and raw LiDAR, no previous/future LiDAR sweeps and no semantic painting in student inputs.
- Frozen: camera encoder, LiDAR encoder, fusion module and BEV decoder, all loaded from the original 465-tensor checkpoint and evaluated without gradients or running-statistic updates.
- Features cached as FP16 `[512,128,128]`, ~16 MiB per sample / ~16.2 GiB for 1,036 samples. Head inputs are cast back to FP32. Raw-input inference reproduces this quantization boundary.
- Trained: the entire map head, **4,722,692 trainable parameters**. Two Conv512/BN/ReLU blocks inherit map-head weights; the new Conv512→4 classifier is randomly initialized. Four classes are sidewalk, road, vegetation, crosswalk.
- Target: metric-reprojected native LiDAR `[class,X,Y]`, `[4,200,200]`, 0.5 m/cell over ±50 m. Source remains unchanged. Full rigid transforms and intersection with exported global Z=0 are used, not an image resize.
- Unknown 0 excluded from both positive and negative supervision. Masked sigmoid focal loss, alpha=.25, gamma=2. Independent evaluation masks use fixed threshold .5.
- AdamW, learning rate 1e-4, weight decay .01, batch 1, seed 42, 6 epochs, AMP off, TF32 off. Two loader workers; existing WSL `vla-supervised` environment, RTX 5070 Ti.
- Feature preparation: ~636 s. Six-epoch training/reporting: ~489 s as recorded. These are local run timings, not throughput benchmarks.

## Results

Open the [training report](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/index.html), [best checkpoint](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/best.pth), [last checkpoint](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/last.pth), [fixed-checkpoint evaluation](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/evaluation_best/metrics.json), or [raw-sensor inference](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/raw_inference_scene0003/index.html).

Best epoch: **5**. Reloading the saved checkpoint and separately evaluating all 320 validation frames reproduced exactly the recorded aggregate metrics.

| Class | Validation IoU | Precision | Recall |
|---|---:|---:|---:|
| sidewalk | 38.14% | 83.49% | 41.25% |
| road | 73.25% | 92.30% | 78.02% |
| vegetation | 69.40% | 87.92% | 76.72% |
| crosswalk | 3.85% | 42.90% | 4.05% |
| Four-class macro IoU | **46.16%** | — | — |

These are valid-cell metrics against scene-fused teacher labels; unknown regions are excluded, not treated as correctly classified background. They are not independently human-annotated accuracy, and they do not establish correctness outside labeled surfaces. Validation was also used to select the best epoch, so it is not an untouched final test. The independent masks may overlap or leave cells unassigned. Separate argmax metrics in the report use a different protocol.

Crosswalk is currently weak. It accounts for only about .54% of known training cells (41,387 of 7,685,734); this imbalance is a plausible contributor, not proof of the only cause. The sixth epoch did not improve validation macro IoU. More epochs alone are not established as a remedy; class-balanced training/quality review should be tested in a separate experiment. No class-specific threshold was tuned to inflate the current result.

## Execution commands

Run from the project root. The `.bat` entries invoke WSL and the existing Conda environment; supplied absolute paths use WSL `/mnt/d/...` notation. A new output directory is required for every training/evaluation/inference run.

### Train again from the existing complete cache

```bat
scripts\train_bevfusion_surface_head.bat --cache-root outputs/bevfusion_surface_cache/full_trainval_v1 --output-dir outputs/bevfusion_surface_training/my_new_run --epochs 6 --batch-size 1 --lr 0.0001 --num-workers 2
```

```bash
bash scripts/train_bevfusion_surface_head.sh \
  --cache-root outputs/bevfusion_surface_cache/full_trainval_v1 \
  --output-dir outputs/bevfusion_surface_training/my_new_run \
  --epochs 6 --batch-size 1 --lr 0.0001 --num-workers 2
```

Default `--trainable full` trains the whole map head. `--trainable final` instead trains only the last classifier and freezes inherited head parameters/BN. It still starts a new experiment, not a resume of this run. The code saves optimizer state in last.pth, but automatic resume training is not implemented by the current CLI.

### Evaluate the saved best head

```bat
scripts\evaluate_bevfusion_surface_head.bat --cache-root outputs/bevfusion_surface_cache/full_trainval_v1 --head-checkpoint outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/best.pth --output-dir outputs/bevfusion_surface_training/eval_repeat
```

The command performs no optimization and reports aggregate and per-scene validation metrics.

### Infer a selected scene using raw sensors

```bat
scripts\infer_bevfusion_surface_head.bat --head-checkpoint outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/best.pth --scene scene-0003 --sample-index 0 --sweeps 0 --output-dir outputs/bevfusion_surface_training/predict_new_scene0003
```

WSL uses the same arguments with `bash scripts/infer_bevfusion_surface_head.sh`. `--sample-index` is zero-based within `--scene`; only one selected frame is inferred. The new head file must be supplied together with its hash-matching base checkpoint, resolved from saved provenance by default. It is **not a standalone full-model checkpoint**. The original default six-class inference entry is preserved and still runs its original head.

Prediction output includes unmasked full-grid probabilities/argmax, a full-prediction image, valid-only comparison/error images, coordinate metadata and a bilingual HTML report. Unknown-label areas are shown in the full-prediction image so evaluation masking cannot hide arbitrary extrapolation.

### Rebuild frozen features if inputs/checkpoint change

```bat
scripts\cache_bevfusion_surface_features.bat --cache-root outputs/bevfusion_surface_cache/my_new_cache
```

WSL entry: `bash scripts/cache_bevfusion_surface_features.sh`. Pass `--resume` only with an interrupted compatible cache. Checkpoint/export/split/settings hashes are checked. Do not reuse a cache after unfreezing the backbone, changing preprocessing or supplying a different checkpoint. Existing complete cache need not be rebuilt for the commands above.

## Files and responsibilities

| File | Role |
|---|---|
| [bevfusion_surface_data.py](../scripts/bevfusion_surface_data.py) | Official split checks, taxonomy and metric-coordinate label reprojection |
| [cache_bevfusion_surface_features.py](../scripts/cache_bevfusion_surface_features.py) | Frozen raw-sensor backbone execution, feature cache and source hashes |
| [train_bevfusion_surface_head.py](../scripts/train_bevfusion_surface_head.py) | Custom head, masked focal, optimizer, metrics, checkpoint and report |
| [evaluate_bevfusion_surface_head.py](../scripts/evaluate_bevfusion_surface_head.py) | Saved checkpoint validation and per-scene metrics |
| [infer_bevfusion_surface_head.py](../scripts/infer_bevfusion_surface_head.py) | Reload base + trained head, raw-input prediction and complete/valid-only displays |
| [bevfusion_native_camera.py](../scripts/bevfusion_native_camera.py) | Previously verified camera/fusion/decoder/head reference components |
| [bevfusion_native_lidar.py](../scripts/bevfusion_native_lidar.py) | Previously verified sparse LiDAR reference operators |
| [test_bevfusion_surface_data.py](../tests/test_bevfusion_surface_data.py) | Eight geometry, unknown and split tests |
| [training configuration](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/run_config.json) | Reproducible hyperparameters, provenance and selected sample lists |
| [history](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/history.jsonl) | All six train/validation epochs |

Each user-facing preparation/training/evaluation/inference script has matching `.sh` and `.bat` launchers in project scripts. No packages were installed or existing SAM3 environment downgraded. Original model checkout, base checkpoint, exported labels and unrelated user changes remain intact.

## Validation performed

1. Eight meaningful data tests: asymmetric native XY orientation; yaw/translation/tilt with the global-Z plane; out-of-bounds/unknown handling; taxonomy remapping; official split/token/source-hash rejection; round-trip comparison with the existing display sampler.
2. All 1,036 real labels validated. Known native cells: train 7,685,734, val 3,550,740. Source hashes recorded with cached entries.
3. CUDA loss/gradient tests: all-unknown loss and gradients exactly zero; ignored regions in a mixed batch have zero gradients; full native-size head backward and AdamW parameter update succeed.
4. Real 4+4 smoke run and independent raw-input checkpoint reload succeed.
5. Full train716/val320 six epochs complete with finite loss and gradients. A separate saved-best validation reproduces macro IoU 0.46159388577657545.
6. Final saved-best raw-input inference on official-val scene-0003 succeeds.

This uses the previously verified pure-PyTorch compatibility backend, not the original compiled sparse-convolution/MMCV backend. Component checks exist; complete parity against the legacy compiled model has not been established. Future-frame evidence exists in scene-fused targets, but not student inputs. Official scene split isolation is enforced; geographical overlap and the pretrained checkpoint's exact historical training manifest are not independently proven by this experiment.

## 中文使用说明

**已经适配，并完成一次完整训练。** 采用前面商定的“冻结主干，只训练任务头”，不是全网重训。打开[训练结果](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/index.html)查看曲线、四类对照和权重。

### 实际训练内容

- 官方train：18场景716帧；val：8场景320帧。没有随机拆相邻帧，也没有截断正式训练数据。
- 冻结相机、点云、融合器、BEV decoder；只训练四类map head，共4,722,692个参数。
- 原六类头前两组卷积/BN继承权重，最后四类分类层重新初始化。新类别为sidewalk、road、vegetation、crosswalk。
- 先用当前帧六相机+原始LiDAR提取冻结特征，共1036帧，FP16缓存约16.2GiB。未来帧融合标签不进入网络输入。
- 标签在加载时按完整位姿映射到原生LiDAR XY；200×200、0.5m；不重写原标签。未知0在损失与指标中都忽略。
- 完整训练6轮，AdamW、lr=1e-4、batch1、seed42、AMP关闭；缓存约10.6分钟，训练和报告约8.1分钟（仅为本机记录）。

### 结果与限制

最佳第5轮，320帧验证集固定0.5阈值的IoU：人行道38.14%、道路73.25%、植被69.40%、人行横道3.85%，四类平均46.16%。单独重新载入最佳权重再评估，结果一致。

**人行横道还没训好。** 该类仅占有效训练格约0.54%，类别不平衡可能是原因之一，但没有证明唯一原因。第6轮没有继续改善，不能直接承诺多训就会好。下一步可另做少数类采样/加权与标签质量实验。

这些指标只在有效格子对比你现有整场景融合伪标签，不是独立人工真值精度；未知区不算正确，也不保证预测可靠。val用于挑选最佳轮次，不能当作未触碰的最终test。四个sigmoid掩码可以重叠/留空，报告内argmax混淆矩阵是另一种协议。

### 如何继续用

项目根目录运行上方Windows命令，或将入口换成`bash scripts/<同名>.sh`在WSL运行。

- 继续做新实验：`train_bevfusion_surface_head.bat`，复用完整缓存，指定新的output-dir。
- 验证已训练头：`evaluate_bevfusion_surface_head.bat`。
- 指定场景推理：`infer_bevfusion_surface_head.bat --head-checkpoint .../best.pth --scene scene-0003 --sample-index 0 --sweeps 0 --output-dir <新目录>`。
- 基础checkpoint与四类head分开保存；推理会校验哈希并同时加载。**best.pth不是完整BEVFusion模型**，不能当原官方六类权重直接喂给旧入口。
- 当前入口支持新实验，不提供自动断点续训CLI；last.pth已保存optimizer供后续扩展。改变主干/输入设置后需重建缓存。

查看[最佳头](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/best.pth)、[独立验证指标](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/evaluation_best/metrics.json)、[原始传感器推理](../outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/raw_inference_scene0003/index.html)。完整预测图不遮住未知区；GT/误差图才将未知标灰，避免只看有监督区域误以为整图准确。

所有新入口、源码和职责已在上方表格列出。复用已有WSL `vla-supervised`环境，没有降级安装依赖，没有修改原始导出、基础权重或原模型代码。兼容算子已做独立检查，但仍未完成对原旧编译后端的完整数值复现。
