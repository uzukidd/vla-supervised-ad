# BEVFusion training and testing with the exported surface dataset

[中文版 / Chinese version](bevfusion-export-training-plan.zh-CN.md)

This is an implementation plan based on the local checkout and an actual read-only audit. Training integration and GPU training have **not** been executed. The audit scripts are implemented and have been run successfully.

## 1. Scope and verified inputs

Project root: `D:\wsl_workplace\vla-supervised-ad` (WSL: `/mnt/d/wsl_workplace/vla-supervised-ad`).

The inspected checkout is [models/bevfusion](../models/bevfusion/README.md), the MIT BEVFusion implementation, not the separate checkout under `D:\Workplace\bevfusion`.

The baseline export is [20261026_095449_949291_60a8](../output/bev_dataset/20261026_095449_949291_60a8/dataset.json). Other exports must be selected explicitly rather than silently mixed.

| Item | Verified value |
|---|---|
| Format | `nuscenes-surface-bev`, version 1 |
| nuScenes release | `v1.0-trainval` |
| Scenes / samples | 26 scenes, 1,036 unique samples |
| Sensors | Six current-frame camera images and one LiDAR file per sample |
| Exported raster | 500 × 500, 0.2 m/cell, 100 × 100 m |
| Effective source grid | 0.5 m/cell for all 1,036 samples; 0.2 m export is resampling |
| Classes | 0 unassigned; 1 sidewalk; 2 road; 3 vegetation; 4 crosswalk |
| Valid coverage | min 12.2544%, mean 27.2985%, max 50.2384% |
| Media references | All 7,252 frame references resolve in WSL |
| Array/class/shape checks | No issues found by the audit |
| Future evidence in targets | 1,010 frames explicitly report future-frame label evidence |
| Dataset split | No assignment in the export; official split intersection not computed because the WSL devkit is absent |

The saved report is [export_audit.json](../outputs/bevfusion_training_plan/export_audit.json). It checks labels and references, not the semantic correctness of teacher labels, decoding of every media file, calibration accuracy, or model operator compatibility.

NPZ contract:

```text
labels         uint8  [500,500]   # 0 = unknown, not background
valid_mask     bool   [500,500]
observed_mask  bool   [500,500]   # observed in fused scene, not necessarily current frame
inferred_mask  bool   [500,500]   # false in this export
support_count  uint64 [500,500]   # repeated source-cell support, not independent evidence
```

Labels come from scene-wide fused, flattened semantic point clouds. The current export does not include instance/detection ground-truth boxes and is suitable first for **surface BEV segmentation**, not direct detection training. It also contains vegetation, so not every class denotes a ground surface.

## 2. Recommended first experiment

Train the existing camera + LiDAR fusion architecture with a four-channel surface segmentation head:

```text
Inputs: current-frame six cameras + raw, unpainted LiDAR
Targets: sidewalk / road / vegetation / crosswalk, plus a validity mask
Grid: native LiDAR XY, [-50,50) m on both axes, 0.5 m/cell → 200 × 200
Loss: masked sigmoid focal or masked BCE
Output: four probability layers, plus optional thresholded masks
```

Keep `0=unassigned` out of the four semantic channels. Ignore it in both losses and metrics. Predicting a background/unknown class requires an independently defined supervision protocol; absence of teacher evidence is not a negative label.

For an application-level road layer, the explicit mapping `road OR crosswalk` may be useful. Keep crosswalk separate during training so that the mapping is a downstream decision. Sidewalk is not drivable road by default. This is not yet a collision-free-space predictor.

Starting at 0.5 m preserves the original head output resolution and matches the source labels. It avoids spending compute on a 500 × 500 target with no added label detail. A 0.2 m experiment can follow after the baseline; changing output sampling alone does not create finer underlying geometry.

Do not supply semantic colors, teacher support counts, future-frame scene clouds, or teacher masks as student sensor inputs. Raw sensor input features must match the model contract; nuScenes raw LiDAR has five stored fields, while the standard loader typically uses XYZ, intensity and the sweep-time feature according to its `use_dim` processing.

## 3. Runtime decision before training

The actual WSL `vla-supervised` environment has Python 3.12.14 and PyTorch 2.14.1+cu132. RTX 5070 Ti has 16 GB-class VRAM and compute capability 12.0. A tiny CUDA matrix multiplication succeeds, and the torch build lists `sm_120`.

However, MMCV, MMDetection, torchpack, mpi4py, nuScenes devkit and external spconv are not installed in that environment. The original repository requests Python 3.8, PyTorch 1.9–1.10.2, MMCV 1.4.0 and MMDetection 2.20.0; its [Dockerfile](../models/bevfusion/docker/Dockerfile) starts from CUDA 11.3.1. That documented legacy stack is not a usable native Blackwell training recipe. Merely putting it in Docker does not resolve GPU architecture support.

Choose one execution track:

| Track | Recommendation and acceptance gate |
|---|---|
| Local RTX 5070 Ti | Create a separate BEVFusion environment after checking for an existing matching environment. Use a Blackwell-capable torch/toolkit stack and port BEVFusion to compatible framework/operators, or use a maintained compatible backend and attach the segmentation adapter. Treat this as a port, not a pip-only setup. |
| Compatible older GPU / remote host | Reproduce the legacy stack on hardware supported by that stack, fix the verified interface issues in this checkout, then add the custom-data adapter. This is generally the shorter path to an original-code baseline. |

Keep the existing SAM3/EFFOcc environment unchanged. A maintained MMDetection3D BEVFusion implementation may supply detection infrastructure but does not automatically include this repository's map segmentation head, configuration conventions or equivalent pretrained weights.

Before any long training, validate GPU forward/backward for voxelization, sparse convolutions, BEV pooling and an entire fusion batch. No compiled extension was verified by the current audit. Freeze exact tested package/compiler/CUDA versions in a dedicated environment file after this gate; do not claim a new dependency matrix is already validated.

## 4. The coordinate conversion is mandatory

The export [frame metadata example](../output/bev_dataset/20261026_095449_949291_60a8/frames/e93e98b63d3b40209056d129dc53ceee/frame.json) defines:

```text
Grid frame: LiDAR-timestamp ego XY/yaw, horizontal global Z=0
Columns: +x (forward)
Rows: -y
x = x_min + (column + 0.5) * resolution
y = y_max - (row + 0.5) * resolution
```

BEVFusion's native target convention is channels × increasing-X-index × increasing-Y-index in the reference LiDAR frame, not an ordinary display image. The first sample's LiDAR-to-export transform includes nearly 90° horizontal rotation and about 0.90 m translation. A transpose or resize alone cannot align it.

Recommended adapter: keep the sensor/model reference frame unchanged and **inverse-sample the custom raster into the model's metric BEV grid**. Use `grid_to_global`, `lidar_to_global`, and the accumulated `lidar_aug_matrix`.

For each target cell centre in augmented LiDAR coordinates, undo the augmentation, transform to global, then to the exported grid coordinates; read the source class/validity using nearest-neighbour sampling. Because the source is explicitly flattened on global Z=0, choose the target point's height consistently with that virtual plane before full 3D transformation, or use a documented/tested yaw-only 2D affine convention. Do not silently treat LiDAR local z=0, global Z=0, and physical ground as the same plane. For slopes or stacked roads this export cannot recover lost height information.

Reject out-of-bounds samples as invalid. Apply the identical map to labels and validity. Do not bilinearly interpolate categorical IDs. Preserve the unmodified export and cache converted labels as a separate derived version.

Geometry acceptance checks: project an asymmetric L-shaped synthetic label, one known landmark, and raw LiDAR into the same view. Verify orientation, cell centres, translation, scale and flip with and without augmentations. Visual agreement of square array sizes is insufficient.

## 5. Required code work, grounded in this checkout

These are **proposed modifications**, not implemented by this plan.

| Component | Required work |
|---|---|
| [Dataset loader](../models/bevfusion/mmdet3d/datasets/nuscenes_dataset.py) | Add a custom surface dataset reading export JSONL/frame metadata, or extend NuScenesDataset with a label-index join on `sample_token`. A direct export reader avoids requiring official detection infos, map extension and box annotations for a segmentation-only experiment. |
| [BEV label loader](../models/bevfusion/mmdet3d/datasets/pipelines/loading.py) | Replace `LoadBEVSegmentation` with a custom raster loader; original reads official map layers and rejects custom class names. Inverse-warp to native target coordinates and return four one-hot channels plus validity. |
| [Formatting](../models/bevfusion/mmdet3d/datasets/pipelines/formating.py) | Explicit tensor/container treatment for new fields, and add them to Collect3D keys. Existing generic collation can handle the original arrays, but new masks must be deliberately propagated. |
| [Augmentation](../models/bevfusion/mmdet3d/datasets/pipelines/transforms_3d.py) | GlobalRotScaleTrans does not warp an already loaded BEV raster; loading after it must incorporate its inverse transform. RandomFlip3D flips only original mask fields, so new validity/weights must also flip. Prevent double application of a flip. |
| [Map head](../models/bevfusion/mmdet3d/models/heads/segm/vanilla.py) | Add masked unreduced BCE/focal and zero-valid handling; original averages over all cells. Configure four classes and native target scope. |
| [Fusion model](../models/bevfusion/mmdet3d/models/fusion_models/bevfusion.py) | Forward must explicitly accept validity and pass it to the map head; kwargs alone do not do this. Include validity in evaluation outputs. Return predictions without requiring GT at inference. |
| [Map evaluator](../models/bevfusion/mmdet3d/datasets/nuscenes_dataset.py) | Compute TP/FP/FN only where valid. Fix thresholds on validation; original `iou@max` chooses the best threshold per evaluated set and should not be the only final metric. |
| [Segmentation config](../models/bevfusion/configs/nuscenes/seg/fusion-bev256d2-lss.yaml) | Add a sibling custom config, explicitly replace train/val/test datasets and pipelines. Keep fusion architecture; disable object head and detection-only transforms. |

Additional interface problems confirmed statically in this checkout:

1. [Fusion camera call](../models/bevfusion/mmdet3d/models/fusion_models/bevfusion.py#L133) passes `img_metas` positionally, while [BaseTransform.forward](../models/bevfusion/mmdet3d/models/vtransforms/base.py#L179) has no corresponding positional argument. Standard LSSTransform configuration needs these signatures reconciled.
2. [BaseTransform](../models/bevfusion/mmdet3d/models/vtransforms/base.py#L222) calls `get_cam_feats(img, mats_dict)`, while [LSSTransform](../models/bevfusion/mmdet3d/models/vtransforms/lss.py#L62) accepts only `x`. Make signatures compatible, checking all vtransform subclasses.
3. [Fusion forward](../models/bevfusion/mmdet3d/models/fusion_models/bevfusion.py#L230) requires `depths` even for the LSS path. Default it to None when no depth-loss path is used rather than keeping unnecessary GT depth processing.
4. [Evaluation output](../models/bevfusion/mmdet3d/models/fusion_models/bevfusion.py#L377) unconditionally dereferences `gt_masks_bev`; separate labeled evaluation from unlabeled inference.
5. GTDepth uses a view of point XYZ and in-place arithmetic in this checkout. If it remains in any pipeline, clone before mutation and verify raw points are not changed accidentally.

These findings are from source inspection, not a successful model execution. Data-loader replacement alone cannot fix them.

## 6. Sensor and sample adapter contract

Read raw images and `.bin` files through the export's relative links. Preserve a fixed six-camera order. For each camera, construct transforms from its own timestamp, not from an assumed synchronous pose:

```text
camera2lidar = inverse(lidar_to_global) @ camera_to_global
lidar2camera = inverse(camera2lidar)
lidar2image  = padded_K @ lidar2camera
```

Populate the model's `camera_intrinsics`, `camera2ego`, `lidar2ego`, `camera2lidar`, `lidar2camera`, `lidar2image`, image and LiDAR augmentation matrices and metadata consistently. Reconcile sensor-time ego transforms if adapting the inherited NuScenesDataset representation rather than using absolute transforms directly. Camera intrinsic/augmentation matrices must have the shapes expected by the selected backend.

Use the current LiDAR frame only for the first experiment: the export does not package previous sweep records. Set sweep loading off, rather than leaving the standard nine-sweep pipeline and assuming the export supplies them. Exporting references for past sweeps is a later enhancement. Neither test labels nor fused source clouds belong in the input path.

Remove official map loading, ObjectPaste, detection-specific annotation/range filters, and the detection-oriented CBGS wrapper. Segmentation does not need fabricated 3D boxes. Replace pipeline lists explicitly because config inheritance may retain unexpected parent stages.

## 7. Unknown-aware supervision

For each valid class ID 1–4, map to one of four one-hot channels. Let the per-cell unreduced focal/BCE tensor be `loss_map`:

```python
# Schematic, not an implemented training entry.
weights = valid_mask[:, None].to(loss_map.dtype).expand_as(loss_map)
loss = (loss_map * weights).sum() / weights.sum().clamp_min(1)
```

For samples with no valid cells, skip them during training or return a differentiable zero. Never replace unknowns with four valid zeros: that teaches the student to reject unobserved regions. If class weights are used, define normalization explicitly.

Masked four-class supervision still constrains predictions **only within labeled surface evidence**. It does not teach rejection of arbitrary walls/vehicles/unknown areas. A free-space/background/observability objective needs extra reliable labels. Do not interpret sigmoid confidence as calibrated evidence of observed free space.

`support_count` may be used for diagnostics or cautiously capped weighting after analysis. It is not a probability, not current-frame visibility, and not a count of independent observations. The same source support is repeated by resampling.

## 8. Split and future-frame protocol

The export currently has no train/val/test split. Do not randomly split its 1,036 frames: adjacent frames share fused scene labels and near-identical sensor content.

1. Intersect scene names with official train/val lists after installing the devkit in the training environment.
2. For a small development run, if using a custom split, group by log/route/geographic overlap before assigning scenes. An illustrative 18/4/4 scene allocation is only a proposed size; it is not a verified leakage-free assignment.
3. Keep all frames and label-fusion sources from one scene in one split. Check nearby scenes from the same drive; scene separation alone may not remove geographical overlap.
4. If pseudo-labels from official validation scenes were used for training, those scenes cannot later be presented as untouched official validation results.
5. Record split lists, seeds, taxonomy, export IDs and teacher settings.

Future frames may legitimately improve **offline training targets** for a static-map task. They must not enter student inputs at inference. Document that this is a scene-fused target protocol. Use a manually checked held-out subset to evaluate teacher errors; pseudo-label agreement is not ground-truth accuracy. For causal visibility/free-space evaluation, build a separate target protocol rather than claiming the current scene-fused observed_mask means current visibility.

## 9. Staged execution and acceptance criteria

| Stage | Work | Exit criterion |
|---|---|---|
| 0 — Audit | Run the supplied read-only script | Counts/schema/media paths pass; inspect semantic label samples manually |
| 1 — Runtime | Choose compatible hardware/stack, isolate environment, fix interfaces | Required CUDA operators and full one-batch forward/backward pass |
| 2 — Adaptation | Build sample index, splits, label warp, masked loss/evaluator | Correct overlays and synthetic geometry checks; valid mask survives every stage |
| 3 — Overfit | 8–16 frames, no random augmentation, initially no AMP | Loss decreases and visible labeled structures are memorized; verify label alignment if not |
| 4 — Development | Scene-disjoint split, train segmentation head then cautiously unfreeze | Finite losses, meaningful per-class held-out metrics, acceptable VRAM/time |
| 5 — Evaluation | Freeze chosen threshold/checkpoint, evaluate held-out scenes | Saved metrics and prediction overlays, including difficult/unknown regions |
| 6 — Export | Save probability tensors, masks and coordinate metadata | Downstream can map every cell into metric space without guessing axes |

Suggested starting settings, not measured optima: batch size 1 on 16 GB VRAM; images 256 × 704; four surface channels; 200 × 200 output; 2–4 workers; no past sweeps; AdamW near the repository baseline 1e-4 when fine-tuning, with smaller backbone LR if needed. Test a few hundred steps, measure VRAM and time, then decide epoch count. AMP follows a stable FP32 smoke test. Do not assume eight-GPU reference defaults fit one GPU.

If using a six-class pretrained map checkpoint, the final classifier is shape-incompatible with four classes. Explicitly exclude/reinitialize its final classifier and audit missing/unexpected keys, or initialize only compatible encoders/decoder. A strict=False load does not automatically resolve shape mismatches. Do not assume custom `road` equals original `drivable_area` or `sidewalk` equals original `walkway`.

## 10. Train/test commands and their status

The existing [train entry](../models/bevfusion/tools/train.py) uses torchpack and `--run-dir`; the existing [test entry](../models/bevfusion/tools/test.py) uses a positional config/checkpoint plus `--eval map` and `--out`.

The future adapter config can live at `configs/nuscenes/seg/custom-surface-fusion.yaml`, as a sibling of the existing fusion config so parent defaults are intentionally inherited. The following are **post-adaptation invocation templates**, not commands that work on the untouched checkout:

```bash
# Run inside the verified, dedicated training environment and models/bevfusion.
torchpack dist-run -np 1 python tools/train.py \
  configs/nuscenes/seg/custom-surface-fusion.yaml \
  --run-dir runs/custom-surface/dev

torchpack dist-run -np 1 python tools/test.py \
  configs/nuscenes/seg/custom-surface-fusion.yaml \
  runs/custom-surface/dev/epoch_XX.pth \
  --eval map --out runs/custom-surface/dev/heldout_predictions.pkl
```

`epoch_XX.pth` is a placeholder. Modern backend ports may require different launchers. In this checkout train-time overrides are applied before recursive config evaluation, whereas test `--cfg-options` are applied afterward. Changing only a top-level class list or root at test time does not update already-expanded nested settings; use a fully resolved and checked experiment config.

When implementing repeatable preparation/training/testing/prediction commands, put them in project `scripts/` with both `.sh` and `.bat` front ends. Windows front ends should call WSL, not attempt native compilation of the Linux CUDA stack.

## 11. What is already executable now

Read-only audit entry points:

- [Python audit](../scripts/audit_bevfusion_export.py)
- [WSL shell entry](../scripts/audit_bevfusion_export.sh)
- [Windows batch entry](../scripts/audit_bevfusion_export.bat)

They reuse the existing WSL `vla-supervised` environment; they do not create environments, install packages, change exported labels or train a model. If the report output path already exists, choose a new path.

```bash
bash scripts/audit_bevfusion_export.sh \
  --export-root /mnt/d/wsl_workplace/vla-supervised-ad/output/bev_dataset/20261026_095449_949291_60a8 \
  --runtime \
  --output /mnt/d/wsl_workplace/vla-supervised-ad/outputs/bevfusion_training_plan/export_audit_repeat.json
```

```bat
scripts\audit_bevfusion_export.bat --export-root /mnt/d/wsl_workplace/vla-supervised-ad/output/bev_dataset/20261026_095449_949291_60a8 --runtime --output /mnt/d/wsl_workplace/vla-supervised-ad/outputs/bevfusion_training_plan/export_audit_repeat.json
```

## 12. Deliverables for the implementation phase

1. Versioned environment and CUDA operator smoke report.
2. Export-to-training adapter, metric-coordinate raster sampler and scene/log split manifests.
3. Mask-aware head/model/evaluator integration and corrected LSS signatures.
4. Training/evaluation/prediction scripts with Windows/WSL front ends.
5. Overfit run, held-out metrics, checkpoint and overlays.
6. Per-sample probability array, thresholded semantic map and coordinate metadata; optional road layer and separate obstacle layer.

No model code was modified for this plan. Current checks establish that the dataset is a viable supervision source, while environment compatibility, spatial adaptation and unknown-aware training remain required work before a genuine training run.
