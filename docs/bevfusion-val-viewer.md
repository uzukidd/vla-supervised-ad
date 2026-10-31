# Interactive BEVFusion validation viewer

[中文版 / Chinese version](#中文说明)

Open [the offline viewer](../outputs/bevfusion_val_viewer/best_epoch5_full_val_v1/index.html) directly in Chrome or Edge. No web server, model service, CDN or additional inference environment is required for browsing. Keep the entire result directory together; its local frame scripts, camera JPEGs and NPZ downloads are required.

## Data and inference

- All **320 official validation frames from eight scenes** are included, ordered within each scene by sensor timestamp.
- Uses the custom four-class head, best epoch 5, with the frozen BEVFusion base checkpoint verified by SHA256.
- The head was executed again over every validation sample's frozen decoder features. These caches originate from current-frame six-camera images and raw LiDAR; no semantic labels or future sensor observations are network inputs. No backbone recomputation is claimed for this viewer generation.
- Exact float32 probability arrays are saved, not screenshot-only or 8-bit probability approximations. Script payloads use explicit little-endian float32 and are decoded accordingly in the browser.
- Native grid: classes × increasing X × increasing Y, 200×200, 0.5 m/cell, ±50 m. Display uses **+Y forward/up, +X right**, following the requested vehicle-front convention; native arrays and metrics are unchanged.
- Recomputed TP/FP/FN/support for every class exactly match the previously saved best-head evaluation. Four-class macro IoU at threshold .5 is **46.1594%**.

The scenes are scene-0003 and scene-0012 through scene-0018. The validation set also selected the best checkpoint and is not an untouched test. Metrics compare scene-fused teacher labels only on valid known cells, not independent human ground truth.

## Controls

| Control | Behavior |
|---|---|
| Scene selector | Browse the eight validation scenes |
| Timeline / arrows | Select frames or use keyboard left/right |
| Play | Advance through the current scene, with selectable playback speed |
| Class | All classes, sidewalk, road, vegetation or crosswalk |
| Mask mode | Four independent probability thresholds; overlaps are allowed and marked |
| Argmax mode | One class per cell, no threshold; explicitly separate metrics protocol |
| Probability mode | Inspect one class's continuous probability and valid-only probability residual |
| Threshold slider | Immediately redraw current-frame masks and recompute its metrics |
| Show unknown predictions | Enabled by default: display the model's full prediction, including unsupervised areas |
| Map drag / wheel | Linked pan and zoom on all three panels; reset/double click restores |
| Hover | Native cell index, metric XY, teacher class, validity, all four probabilities |
| Summary scope | Fixed .5 threshold whole-validation or current-scene metrics |
| Camera tile | Enlarge one of the six input context thumbnails |
| PNG / NPZ | Export current three-panel view or download the frame's raw prediction arrays |
| 中文 | Switch main interface labels to Chinese; #zh contains detailed Chinese usage |

Changing the slider changes **only the current-frame interactive statistics**, not the precomputed whole-validation/scene baseline. Predictions default to full-grid display; teacher labels and error evaluation always identify invalid regions. Masked visualization is optional and must not be mistaken for good predictions outside the evaluated area.

## Artifacts

Result root: `outputs/bevfusion_val_viewer/best_epoch5_full_val_v1/`.

| Item | Contents |
|---|---|
| [index.html](../outputs/bevfusion_val_viewer/best_epoch5_full_val_v1/index.html) | Offline interactive frontend with embedded sample index |
| [manifest.json](../outputs/bevfusion_val_viewer/best_epoch5_full_val_v1/manifest.json) | Scene/frame lists, fixed metrics, checkpoint identity, coordinate metadata |
| [generation.json](../outputs/bevfusion_val_viewer/best_epoch5_full_val_v1/generation.json) | Generation completion and counts |
| `data/<token>.js` | Per-frame lossless probabilities, labels and valid mask; loaded on demand |
| `predictions/<token>.npz` | Per-frame raw probability/teacher/valid arrays for Python |
| `cameras/` | Six 480×270-or-smaller local context JPEGs per frame |
| [browser_check/browser_check.json](../outputs/bevfusion_val_viewer/best_epoch5_full_val_v1/browser_check/browser_check.json) | Real-Chromium offline interaction checks |

In all-class independent-mask mode the highest active probability determines the display color, with overlap highlighting. The underlying four masks and per-class metrics remain independent. In argmax mode every cell receives a class regardless of confidence; this is a different display/metric and does not establish free space.

## Rebuild

From the project root, using a **new** output directory:

```bat
scripts\build_bevfusion_val_viewer.bat --output-dir outputs/bevfusion_val_viewer/my_new_viewer
```

```bash
bash scripts/build_bevfusion_val_viewer.sh \
  --output-dir outputs/bevfusion_val_viewer/my_new_viewer
```

The defaults point to the full frozen feature cache and trained best head. Optional `--cache-root`, `--head-checkpoint`, `--export-root`, `--split-audit`, `--checkpoint`, `--template`, `--reference-metrics` configure another compatible run. If evaluating a different head, supply matching reference metrics (or a deliberately nonexistent reference path to skip that comparison); mismatched known references are rejected. Incomplete/debug caches are rejected for the full-val viewer. Existing output directories are not overwritten.

Core files: [builder](../scripts/build_bevfusion_val_viewer.py), [HTML template](../templates/bevfusion_val_viewer.html), [browser test](../tests/bevfusion_val_viewer_browser.cjs). The builder uses the existing WSL `vla-supervised` Conda environment. The browser test is native Node and connects to an isolated Chrome CDP instance; it is not required for end-user browsing.

## 中文说明

直接打开[验证集交互页面](../outputs/bevfusion_val_viewer/best_epoch5_full_val_v1/index.html)。可以离线浏览，无需启动模型或Web服务。请保留整个输出目录，不能只复制HTML而丢失data、cameras、predictions子目录。

这次覆盖官方val全部8个场景、320帧，使用已训练最佳第5轮四类头。逐帧重新执行任务头推理，复用先前由原始当前帧图像/点云生成的冻结特征缓存，不输入语义标签或未来帧传感器。所有类别的TP/FP/FN/support与既有完整验证逐项一致，固定0.5阈值平均IoU为46.1594%。

主要操作：选择场景，拖动时间轴或前后切帧/播放；选择类别；查看独立掩码、互斥argmax或单类概率；调整阈值；三图同步缩放平移；悬停查看米制坐标和四类概率；点击相机放大；下载当前帧NPZ或导出三图PNG。顶部中文按钮切换主要界面。

**预测默认完整显示未知区**，教师标签未知区为灰色，误差和指标只计算有效格。阈值调整只改变当前帧交互指标，右侧全量/场景汇总仍固定0.5。argmax是另一套互斥协议，不能与阈值掩码混同。val已用于挑选最佳轮次、标签为整场景教师伪标签，结果不代表未触碰test或独立人工真值精度；道路预测不等于无障碍空间。

如需重建，在项目根目录执行上方bat或sh命令，指定新的output-dir。源码分别是builder、模板和浏览器检查脚本，上方均有链接。未更改训练权重和原始数据，也没有启动新的模型服务。
