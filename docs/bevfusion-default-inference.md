# BEVFusion default-checkpoint inference

[中文版 / Chinese below](#中文说明)

The default checkpoint has been executed on real exported nuScenes inputs, without training or fine-tuning. Open the [result gallery](../outputs/bevfusion_default/index.html), [first-frame report](../outputs/bevfusion_default/scene0001_default_verified/index.html) or [frame-10 report](../outputs/bevfusion_default/scene0001_frame10_single_sweep/index.html).

## What ran

- Checkpoint: the `models/bevfusion_checkpoints` WSL symlink resolves to `D:\model_zoo\bevfusion\bevfusion-seg.pth`.
- All **465 checkpoint tensors** load strictly: 339 camera/fusion/decoder/head tensors and 126 LiDAR tensors. No random task head or missing-branch substitution is used for the real inference runs.
- Original six classes: `drivable_area`, `ped_crossing`, `walkway`, `stop_line`, `carpark_area`, `divider`.
- Original output: `[6,200,200]`, native LiDAR X/Y increasing axes, ±50 m, 0.5 m/cell.
- Inputs: raw RGB and unpainted LiDAR; custom labels are read only after model prediction for visualization.
- Existing WSL environment: `vla-supervised`, torch 2.14.1+cu132, RTX 5070 Ti. No environment downgrade or dependency installation was needed.

The legacy MMCV/custom CUDA stack is not installed. The inference uses checkpoint-compatible **PyTorch reference components**, including sparse gather/GEMM convolution and scatter BEV pooling. This is a compatibility preview, not a reproduction of the legacy backend's exact numerics, speed or official benchmark results. Original model sources and checkpoint are unchanged.

## Data settings and a missing-file finding

1. First frame (`sample-index 0`): no preceding sweep in metadata. It repeats the current sweep nine times after close-point removal, following the original empty-sweep padding behavior.
2. Frame 10: an attempt to load nine historical sweeps failed because the corresponding local `.bin` file is missing. The [failed attempt record](../outputs/bevfusion_default/scene0001_frame10_default_verified/run.json) remains. The successful second report uses **`--sweeps 0`**, explicitly current-frame LiDAR only. Do not describe it as a nine-sweep benchmark.

The exporter audit checked current sensor files, not all historical sweep files. Download the required sweeps before attempting the full historical-input protocol on arbitrary frames.

## Reproduce

From the project root in WSL:

```bash
bash scripts/infer_bevfusion_default.sh --sample-index 0
```

From the project root on Windows:

```bat
scripts\infer_bevfusion_default.bat --sample-index 0
```

For other frames when historical files are unavailable:

```bash
bash scripts/infer_bevfusion_default.sh --sample-index 10 --sweeps 0 --self-check
```

Select a scene with `--scene scene-0003`; `--sample-index 0` then means the first frame **within that scene**, ordered by timestamp. This selects one frame, not an entire scene. The scene must be present in the export; missing scenes and out-of-range indices fail before loading weights.

```bash
bash scripts/infer_bevfusion_default.sh --scene scene-0003 --sample-index 0 --sweeps 0
```

Optional flags: `--scene`, `--sample-token`, `--export-root`, `--dataset-root`, `--checkpoint`, `--output-dir`, `--threshold`. Paths passed to Windows wrappers must use WSL form (`/mnt/d/...`). Output directories must be new; existing results are not overwritten.

`--self-check` runs the sparse/dense convolution comparison, independent torchvision Swin comparison, and LSS geometry/pooling checks. The inference components themselves need torch/numpy/Pillow; the optional Swin check also uses the already installed torchvision. A future environment migration should lock its tested versions instead of installing legacy MMCV into this environment.

## Artifacts

Each successful run contains:

| Artifact | Contents |
|---|---|
| `index.html` | Offline bilingual report |
| `drivable_bev.png` | Drivable probability and thresholded mask |
| `all_map_layers.png` | Six separate default map layers |
| `comparison.png` | Custom surface labels, default road prediction and current LiDAR overlay |
| `cameras.png` | Six original input images |
| `prediction.npz` | Native probabilities/masks/class names and probabilities resampled to the export grid |
| `run.json` | Checkpoint hash, strict-load counts, input settings, runtime, statistics and limitations |

All visualization panels use the same ego-yaw reference with **front up, left left**. The native tensor stays in original model coordinates; display probabilities are bilinearly resampled using stored transforms. The display grid is 0.2 m because it matches the export; the prediction's effective output remains 0.5 m. No ground-truth accuracy is claimed against the custom four-class taxonomy.

## Verification and limits

- Sparse reference operators: four kernel/stride/padding cases match dense torch convolution and active-site sets; maximum observed absolute difference about 2.03e-6 with TF32 disabled.
- Swin: independent torchvision comparison of three output levels, max absolute error ≤3.82e-6 in the recorded run.
- LSS: independent pinhole geometry, asymmetric XY bins, repeated-index addition and empty output pass; float32 accumulation order can produce small differences between full and chunked pooling.
- Full loaded model produces finite six-class predictions on both real samples.
- No complete comparison against the original compiled legacy model was performed.
- Threshold 0.5 is for preview, not validation-calibrated. A static drivable map is not obstacle-free space.

## 中文说明

本次已实际读取默认六类分割权重，使用导出数据中的原始图像与 LiDAR 推理，没有训练或微调。打开[结果总览](../outputs/bevfusion_default/index.html)、[首帧完整报告](../outputs/bevfusion_default/scene0001_default_verified/index.html)或[第10帧报告](../outputs/bevfusion_default/scene0001_frame10_single_sweep/index.html)。

权重的全部465个张量严格加载：相机、融合、decoder和head共339个，LiDAR共126个。六类为可行驶区域、人行横道、步道、停止线、停车区、分隔线。原始输出200×200、0.5 m/格；显示时才根据标定重投影到你的0.2 m ego-yaw网格，车头向上、左侧向左。你的四类标签仅作对照，不作为模型输入，也不据此直接计算准确率。

为兼容5070 Ti，新增了纯PyTorch参考推理组件，复用已有WSL `vla-supervised` 环境，没有安装降级包、没有修改原模型目录或checkpoint。它保持原权重结构，稀疏卷积、Swin和LSS分别完成了数值/几何验证；但尚未与旧版编译后端做完整逐层对照，因此不宣称官方精度和速度复现。

**输入差异需注意：** 首帧没有历史sweep，按照原版规则用当前点云补齐9份；第10帧尝试读取真实历史sweeps时发现本地文件缺失，失败记录保留，成功结果明确采用`--sweeps 0`当前帧模式。后续要跑完整九sweep协议，需先补齐对应原始文件。

Windows使用 [批处理入口](../scripts/infer_bevfusion_default.bat)，WSL使用 [Shell入口](../scripts/infer_bevfusion_default.sh)。运行示例见上方，路径参数使用`/mnt/d/...`。默认每次新建结果目录；指定目录已存在会拒绝覆盖。

指定场景可加 `--scene scene-0003 --sample-index 0 --sweeps 0`。此时序号按该场景的时间戳排序，从0开始，仅运行选定的一帧，不是整个场景。场景须已包含在所选导出中；不存在的场景和越界帧会在加载权重前报错。已实测 scene-0003 首帧推理通过，可查看[场景选择验证结果](../outputs/bevfusion_default/scene0003_first_scene_selector/index.html)。

`--self-check`会额外运行算子校验；输出概率数组、六类图、道路概率/二值图、输入相机、点云叠加和完整执行记录。预览阈值为0.5，未做验证集校准。默认模型预测的是静态地图可行驶区域，不等于当前无障碍空间。
