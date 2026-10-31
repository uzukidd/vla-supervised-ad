# Adjacent-image relabeling for unassigned LiDAR points

[中文版 / Chinese version](#中文说明)

Implemented as an **optional, disabled-by-default** labeling step in the nuScenes generator. It projects each originally unassigned current-frame LiDAR point into the immediately previous/next sample's available camera images, reads saved semantic class masks and fills the current point's semantic label. It does not copy semantic labels from neighboring point clouds.

## Enable in the generator

Restart the generator backend if it was already running, then refresh its page. In **Adjacent-image temporal relabeling / 邻帧图像补标**, check **Use adjacent-frame images to label unassigned points / 邻帧图像补标未分配点**. Defaults:

| Parameter | Default | Meaning |
|---|---:|---|
| Max time gap | 0.75 s | Both adjacent LiDAR timestamp and each camera's timestamp must be close enough |
| Absolute depth tolerance | 0.75 m | Agreement with projected raw neighbor LiDAR depth |
| Relative depth tolerance | 0.02 | Extra tolerance × current point's camera-depth |
| Pixel radius | 2 px | Neighborhood for finding raw depth evidence, not searching semantic labels |
| Min votes | 1 | One accepted camera observation can fill; any nonzero class conflict vetoes filling |

Semantic sampling is at the projected pixel itself. Pixel-neighborhood search is used **only for depth evidence**. Maximum camera distance is 80 m, minimum camera z is >1 m, and a one-pixel image margin is excluded.

- Fresh generation: first save target-frame masks; missing adjacent target-external masks are generated into `segmentation/temporal_context/<sample_token>/`. This may run extra camera segmentation but does not increase the requested output frame count.
- Saved-input export: reuse available saved neighbor masks. Missing images, masks, LiDAR depth files or scene-boundary neighbors are skipped and recorded; saved-input reuse does not rerun SAM3.
- Only direct `sample.prev` and `sample.next` within the same scene are used. No recursive label propagation, cross-scene search or nearest-point semantic transfer is performed.

Existing UI class definitions/colors, point filtering, plane selection and grid projection remain available. The new checkbox affects scene generation, not the separate operation that exports a previously generated scene to a training dataset. To export temporally enriched training labels, first generate/re-export an enriched scene and then use that scene's occupancy as the source.

## Geometry and decisions

```text
Current raw LiDAR point (original class == 0)
    → current LiDAR calibration + its ego pose → global XYZ
    → inverse(neighbor camera calibration + camera-time ego pose)
    → pinhole projection → neighbor image semantic pixel
    → raw neighbor LiDAR depth / current-point occlusion checks
    → consistent nonzero class evidence → current point semantic label
```

Both sensor timestamps use their own poses. Neighbor raw LiDAR is used only to construct a camera-depth buffer. A point must agree with the nearest raw LiDAR depth in the configured pixel patch; absence of depth evidence is not accepted. Current-frame points projected into that camera provide another same-pixel foreground check. These sparse checks reduce errors but do not prove dense visibility or compensate object motion.

Original nonzero labels never change. Points removed by instance filtering do not become temporal candidates if they originally had a nonzero label. Their filtered rejection remains. New semantic-only points do not get invented instance IDs, tracking IDs or bounding boxes. Point positions and original indices never change.

All supported classes can be filled. Moving objects are **not motion-compensated**; their labels can still be wrong even after depth checks. This is especially appropriate for static surfaces and a short time window. Future-frame use is an offline annotation operation, not a causal runtime perception input.

## CLI

Project root, WSL fresh generation:

```bash
bash tasks/nuscenes_sam3/scripts/run_scenes.sh \
  --dataset-dir /mnt/d/datasets/nuscenes --version v1.0-trainval --split all \
  --scenes scene-0003 --samples 3 \
  --temporal-relabel \
  --output-dir outputs/my_temporal_generation
```

Saved segmentation reuse (tested path; choose a new output directory):

```bash
bash tasks/nuscenes_sam3/scripts/run_scenes.sh \
  --input-dir outputs/nuscenes_generator/20261023_161839_581787_e559/output/segmentation \
  --dataset-dir /mnt/d/datasets/nuscenes --version v1.0-trainval \
  --scenes scene-0003 --samples 3 --temporal-relabel \
  --output-dir outputs/my_temporal_reexport
```

The existing Windows counterpart is [run_scenes.bat](../tasks/nuscenes_sam3/scripts/run_scenes.bat), using the same flags and WSL-form absolute paths. Additional flags are `--temporal-max-time-gap`, `--temporal-depth-tolerance`, `--temporal-depth-relative`, `--temporal-pixel-radius`, `--temporal-min-votes`. Omit `--temporal-relabel` to keep prior behavior.

## Outputs and actual verification

Real saved-image run on the first three frames of scene-0003:

| Frame | Originally unassigned | Filled from adjacent images |
|---|---:|---:|
| 0 | 24,329 | 149 |
| 1 | 24,444 | 372 |
| 2 | 24,408 | 279 |

[Open the real scene result](../outputs/temporal_image_relabel/scene0003_three_frames_visual_v2/index.html) or [the second-frame before/after comparison](../outputs/temporal_image_relabel/scene0003_three_frames_visual_v2/scene-0003/temporal/6eb8a3ff0abf4f3a9380a48f2a0b87ef/index.html). These numbers establish that labeling ran; they are not semantic accuracy gains. The second frame had one conflicting candidate, which stayed unassigned.

Per scene export:

```text
<scene>/<sample_token>.npz
    xyz_lidar, labels                   # original geometry and original semantics
    filtered_labels                     # final labels, including accepted temporal additions
    temporal_prediction                 # original semantics plus temporal fills, before instance filtering merge
    temporal_filled_mask
    temporal_source_neighbor / temporal_source_camera / temporal_source_pixel
    temporal_vote_count / temporal_conflict_mask

<scene>/temporal/<sample_token>/
    temporal_relabel.npz                 # point-aligned provenance and original_prediction
    temporal_relabel.json                # config, source sample/camera tokens, timestamps, counts, skipped reasons
    comparison.png / index.html         # original, after, and new-label-only views
```

Final `filtered_labels` feed scene visualization, surface rendering, semantic occupancy and unassigned occupancy. Original segmentation source files are not overwritten. Scene metadata/frame manifest record the enabled method and provenance link. Existing cleaning reports describe the original cleaning stage; temporal sidecars describe the subsequent semantic additions.

Passed checks: 29 projection/label tests, 13 saved/context/export integration tests, 33 generator backend tests, 8 existing scene-export tests, 9 plane/class compatibility tests, and real Chromium checkbox/default/parameter interaction regression. Fresh adjacent-mask scheduling was tested with a fake segmenter; actual real-data verification reused already saved SAM3 masks, without rerunning a full fresh SAM3 job.

## Implementation files

| File | Role |
|---|---|
| [temporal_semantics.py](../tasks/nuscenes_sam3/python/temporal_semantics.py) | Projection, depth checks, conflict veto, unchanged-label invariant, config/CLI |
| [temporal_saved.py](../tasks/nuscenes_sam3/python/temporal_saved.py) | Same-scene neighbor discovery, saved image/mask and raw depth loading, reports |
| [temporal_context.py](../tasks/nuscenes_sam3/python/temporal_context.py) | Generate missing adjacent camera masks for fresh tasks |
| [scene_export.py](../tasks/nuscenes_sam3/python/scene_export.py) | Optional final-label, occupancy and scene integration |
| [six_class.py](../tasks/nuscenes_sam3/python/six_class.py) | Fresh context preparation and argument forwarding |
| [generator_ui.py](../tasks/nuscenes_sam3/python/generator_ui.py) | Validated optional backend configuration and command generation |
| [generator.html](../tasks/nuscenes_sam3/web/generator.html) | Checkbox, parameter controls and explanations |

No dependencies were installed; existing WSL `vla-supervised` is used. No training/checkpoint changes were made for this annotation feature.

## 中文说明

已实现为**默认关闭、可勾选**的“邻帧图像补标未分配点”。如果生成器服务已运行，请重启后刷新页面，勾选该项即可。默认取同场景直接前一帧和后一帧，时间差不超过0.75秒；只处理原始标签为0的当前点。

方法为：当前LiDAR点按标定和当前位姿变到全局，再用邻帧相机自己的时间戳位姿投到图像，在原始语义mask像素取类别。邻帧点云只用于深度校验，**不传播邻帧点云的语义标签**。已有标签、点坐标、点序号保持不变；过滤器移除的原已标注点也不会被当作新未分配点重新填回。

前后帧有一侧可用也可补；没有图像/mask/深度支持时跳过；任何不同非零类别冲突保持未知。默认深度绝对容差0.75米、相对容差0.02、像素深度搜索半径2、至少1票，可在界面展开调整。半径只搜索深度，不搜索附近语义标签。静态点假设仍存在，车辆/行人没有运动补偿，不能保证补标正确；用下一帧属于离线标注。

新生成任务会额外生成必要的相邻关键帧图像语义，保存在独立context目录，不增加你勾选的输出帧数。复用保存结果时只用已有相邻mask，缺失就记录并跳过，不偷偷重新跑模型。当前直接six_class的原始分割文件保持原样，补标在scene导出阶段合入最终filtered_labels，之后用于3D/BEV、路面和occupancy输出。不会伪造instance/track ID或检测框。

真实scene-0003三帧已补149、372、279个点；第二帧1个冲突候选保持未知。可打开上方真实场景与对比链接。新增点数不是精度提升证明。CLI示例和所有来源数组/统计路径见上方；关闭勾选或不传`--temporal-relabel`即保持原行为。

本次未安装依赖、未修改训练权重。几何/冲突/边界/缺失/保存回读/过滤交互与UI均有测试；实际验证使用旧SAM3图像结果，新鲜任务额外分割的调度用模拟segmenter验证，没有再跑一遍完整SAM3生成。
