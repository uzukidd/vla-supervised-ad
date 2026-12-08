# Occ3D: What does it fit on the ground?

[中文版](#中文调研结论)

**Occ3D documents local ground-surface mesh fitting, not a specified plane-fitting algorithm.** The authors use a uniform set of virtual grid points and fit local surface meshes from nearby points. They do not specify that a patch is estimated as a plane, how its parameters are solved, or whether RANSAC is used. This is an offline ground-truth construction step, not part of the CTF-Occ prediction network. [NeurIPS paper, §3.3.1, pp. 4–5][paper]; [arXiv HTML, §3.3.1][densification]; [CTF-Occ, §5][network].

## What the original Occ3D describes

1. **Aggregate and label the LiDAR points.** Split static scene points from moving objects. Accumulate static points in global coordinates and dynamic points in each object's box coordinates, then fuse them in the target frame. For non-keyframes, KNN transfers the majority semantic label from neighboring keyframe points. [§3.3.1, pp. 4–5][paper].
2. **Reconstruct surfaces to fill gaps.** For **non-ground** classes, use VDBFusion, a volumetric reconstruction method based on truncated signed distance functions (TSDF). For **ground**, the authors say small ray angles cause incorrect TSDF values. They instead “establish uniform virtual grid points and fit each local surface mesh using points within a small region.” The fit is described as local and yields a mesh; this does not establish a global ground plane or a piecewise plane-fitting solver. After reconstruction they sample the meshes densely and use KNN to assign semantics to the sampled points. [§3.3.1, p. 5][paper]; [Supplement §B, pp. 1–2, Fig. 1][supp-mesh].
3. **Assign visibility and refine occupancy, separately from the fit.** LiDAR and camera visibility use ray traversal. Image-guided refinement sets voxels before the first semantic match along a ray to free. The supplement's Algorithms 1–3 are ray casting, aggregated LiDAR visibility, and camera visibility—not ground-fit pseudocode. [§§3.3.2–3.3.3][refinement]; [Supplement §D, pp. 2–4][supp-rays].

The paper presents this as the construction pipeline for **Occ3D-nuScenes and Occ3D-Waymo**; it does not provide separate fit algorithms or parameter sets for the two. The mesh and refinement ablation in §4.2, Table 2 is on a **Waymo subset** and evaluates overall mesh reconstruction, not an isolated ground-fit experiment on either benchmark. Supplement §B illustrates gap filling and resampling but does not give a surface model, ground class selection rule, virtual-grid spacing, neighborhood size, fitting loss/solver, or patch connectivity. The public materials therefore support a description of the method, not an exact implementation of its ground reconstruction. [§§3.2–3.3][dataset]; [§4.2, p. 7][ablation]; [Supplement §B][supp-mesh].

## Public release check

- In the [official branch list][branches], [`master` at `6e8563a`][master-tree] contains data documentation and utilities; [`page` at `f6864e7`][page-tree] hosts the project site. [`code` at `e6e1764`][code-tree] contains prediction model and dataset code. In particular, the official [nuScenes converter][converter] records the existing `gt_path`, and the [Waymo loader][waymo-load] and [nuScenes loader][nusc-load] read already generated label arrays with `np.load`. These are not the mesh generation code.
- [Supplement §A][supp-mesh] says that the label generation code would be released on acceptance. In an [August 2023 reply about the `code` branch][maintainer], a repository contributor said the GT construction code was not being released at that time and the repository contained model code. The follow-up [CVT-Occ dataset guide][cvt] likewise instructs users to download the existing GT. No original ground-fit implementation was found in the checked public releases; this does not establish what solver or settings were used privately.

## What not to confuse with Occ3D

- **SurroundOcc:** this is a different label-generation pipeline, even though it also starts with separately aggregated static and dynamic nuScenes LiDAR points. Its paper [§§4.1–4.3][surround-paper] describes normal estimation and **Poisson surface reconstruction**. The released nuScenes generator [calls Open3D's Poisson routine][surround-poisson], then [voxelizes the reconstructed mesh vertices][surround-voxels]. It is not the Occ3D ground-mesh implementation; Occ3D §3.3.1 mentions Poisson as a comparison for non-ground reconstruction.
- **This repository's Occ3D-style export:** the [standalone nuScenes entry point](../tasks/nuscenes_sam3/python/occ3d_pipeline.py#L154-L171) calls the SAM3 labeling stage with `--points-only`, which [skips BEV output](../tasks/nuscenes_sam3/python/six_class.py#L243-L255). The [standalone generator](../tasks/nuscenes_sam3/python/occ3d_generator.py#L726-L737) and [VLA route](../tasks/nuscenes_sam3/python/occ3d_vla_pipeline.py#L267-L278) both use the shared [point-to-voxel routine](../tasks/nuscenes_sam3/python/occ3d_generator.py#L377-L404), after [pooling static points and building object templates](../tasks/nuscenes_sam3/python/occ3d_generator.py#L338-L374). `surface_ids` limits [static KNN label donors](../tasks/nuscenes_sam3/python/occ3d_generator.py#L281-L297), not a geometric fit. Neither export path reconstructs the ground mesh described in the paper.
- **This repository's BEV `ground_planes`:** it rasterizes **XY** observations, triangulates observed cells separately per ground class, limits triangle edge lengths, and vetoes fills with observed non-ground evidence. It fills a **2D semantic map**, not an estimated 3D height field or plane. [Implementation and limitations](../tasks/nuscenes_sam3/python/ground_regions.py#L73-L147).

## 中文调研结论

**Occ3D 在生成真值阶段确实拟合地面，但论文只公开到“局部曲面网格拟合”，没有公开一个明确的平面拟合算法。** 作者说明先建立均匀的虚拟网格点，再用小邻域内的点拟合局部曲面网格。公开材料没有说明每个局部块是否用平面回归、如何求参数，也不能据此说它用了 RANSAC 或一张全局地面平面。这是离线标注步骤，不是 CTF-Occ 网络预测的一部分。[NeurIPS 正文 §3.3.1，第 4–5 页][paper]；[arXiv 对应段落][densification]；[CTF-Occ §5][network]。

### 原版流程怎么做

1. **先把点云聚密并补语义。** 静态背景点在全局坐标系跨帧累积；动态对象点在各自包围盒坐标系内累积，再与静态背景融合到目标帧。对未标注帧的点，查找附近的关键帧点，通过 KNN 多数票补语义。[正文 §3.3.1，第 4–5 页][paper]。
2. **网格补洞时，地面与非地面分开处理。** 非地面用基于截断有符号距离函数（TSDF）的 VDBFusion。地面上，论文给出的换法理由是：射线夹角小会导致 TSDF 值不准。因此改用**均匀的虚拟网格点，并根据小区域内的点拟合局部地表网格**。重建后在网格表面密集采样，再用 KNN 给采样点赋语义。这里的 KNN 是语义传播，不是几何拟合的求解器。[正文 §3.3.1，第 5 页][paper]；[补充材料 §B，第 1–2 页，图 1][supp-mesh]。
3. **之后才做可见性与图像引导修正。** LiDAR 和相机通过射线遍历处理可见性；图像语义引导的修正把射线上首次语义匹配之前的体素置为 `free`。补充材料的算法 1–3 是射线遍历、聚合 LiDAR 可见性和相机可见性，不是地面拟合伪代码。[正文 §§3.3.2–3.3.3][refinement]；[补充材料 §D，第 2–4 页][supp-rays]。

正文把这些步骤作为 **Occ3D-nuScenes 和 Occ3D-Waymo** 共用的构建流程来描述，没有分别给出地面拟合算法或参数；§4.2 表 2 的重建及精修消融来自 **Waymo 子集**，衡量的是整体网格重建效果，不是对任一数据集的地面拟合步骤的单独验证。补充材料 §B 有网格补洞与重采样的效果图，但没有公开曲面模型、地面点的类别选取规则、虚拟网格步长、邻域大小、目标函数、求解器或网格拼接细节。公开资料可以复述思路，不能据此精确复现作者实现。[正文 §§3.2–3.3][dataset]；[§4.2，第 7 页][ablation]；[补充材料 §B][supp-mesh]。

### 官方代码核验与易混淆项

- **官方放出了什么？** [官方分支][branches]的 [`master` `6e8563a`][master-tree] 是数据说明和工具，[`page` `f6864e7`][page-tree] 是项目网页，[`code` `e6e1764`][code-tree] 是模型和数据加载代码。可核验的例子是：[nuScenes 转换器][converter] 记录已有的 `gt_path`，[Waymo 加载器][waymo-load]和 [nuScenes 加载器][nusc-load]直接读取已生成的标签数组。补充材料写明标注代码计划在录用后公开；另据[仓库贡献者 2023 年 8 月的回复][maintainer]，当时不公开真值生成代码，该仓库放出的是模型代码；后续 [CVT-Occ 的数据指南][cvt] 也是下载现成真值。本次核查的公开版本未找到原版地面拟合实现；不据此推断作者的非公开实现。
- **SurroundOcc 不是这套做法。** 它也是先分别累积静态、动态点云，但随后估计点法向并做**泊松曲面重建**。[SurroundOcc 论文 §4.1–4.3][surround-paper]；官方 nuScenes 脚本[调用 Open3D 的 Poisson 接口][surround-poisson]，再[把重建网格的顶点体素化][surround-voxels]。这不是原版 Occ3D 地面拟合的实现。
- **当前仓库的 Occ3D 风格导出也不是这套做法。** [nuScenes 独立入口](../tasks/nuscenes_sam3/python/occ3d_pipeline.py#L154-L171)给 SAM3 标注阶段传 `--points-only`，[跳过 BEV 输出](../tasks/nuscenes_sam3/python/six_class.py#L243-L255)。[独立生成器](../tasks/nuscenes_sam3/python/occ3d_generator.py#L726-L737)和 [VLA 入口](../tasks/nuscenes_sam3/python/occ3d_vla_pipeline.py#L267-L278)都调用[同一体素化函数](../tasks/nuscenes_sam3/python/occ3d_generator.py#L377-L404)，处理[合并后的静态点和对象模板](../tasks/nuscenes_sam3/python/occ3d_generator.py#L338-L374)。`surface_ids` 在这里限定的是[静态 KNN 的标签来源](../tasks/nuscenes_sam3/python/occ3d_generator.py#L281-L297)，不是几何拟合；这两条导出路径都没有实现论文描述的地面网格重建。
- **当前仓库的 `ground_planes` 只是 BEV 补区域。** 它将点投到 **XY** 栅格，对各个地面语义类的观测格分别做 Delaunay 三角剖分，限制边长，并阻止填充有非地面观测的格子。输出是二维语义栅格，不会估计三维地面高度或平面参数。[实现和限制](../tasks/nuscenes_sam3/python/ground_regions.py#L73-L147)。

[paper]: https://proceedings.neurips.cc/paper_files/paper/2023/file/cabfaeecaae7d6540ee797a66f0130b0-Paper-Datasets_and_Benchmarks.pdf#page=5
[densification]: https://arxiv.org/html/2304.14365v3#S3.SS3.SSS1
[network]: https://arxiv.org/html/2304.14365v3#S5
[refinement]: https://arxiv.org/html/2304.14365v3#S3.SS3.SSS2
[dataset]: https://arxiv.org/html/2304.14365v3#S3.SS2
[ablation]: https://proceedings.neurips.cc/paper_files/paper/2023/file/cabfaeecaae7d6540ee797a66f0130b0-Paper-Datasets_and_Benchmarks.pdf#page=7
[supp-mesh]: https://proceedings.neurips.cc/paper_files/paper/2023/file/cabfaeecaae7d6540ee797a66f0130b0-Supplemental-Datasets_and_Benchmarks.pdf#page=1
[supp-rays]: https://proceedings.neurips.cc/paper_files/paper/2023/file/cabfaeecaae7d6540ee797a66f0130b0-Supplemental-Datasets_and_Benchmarks.pdf#page=2
[branches]: https://api.github.com/repos/Tsinghua-MARS-Lab/Occ3D/branches
[master-tree]: https://github.com/Tsinghua-MARS-Lab/Occ3D/tree/6e8563ac4a8b8c9a7352092118663a914f12bec9
[page-tree]: https://github.com/Tsinghua-MARS-Lab/Occ3D/tree/f6864e7ab3ae8b7839341281f0ed92eae7241a3b
[code-tree]: https://github.com/Tsinghua-MARS-Lab/Occ3D/tree/e6e1764ae2dd46d9ffcb0df1fcd5e9a3cdd8a19a
[converter]: https://github.com/Tsinghua-MARS-Lab/Occ3D/blob/e6e1764ae2dd46d9ffcb0df1fcd5e9a3cdd8a19a/tools/data_converter/nuscenes_occ_converter_own.py#L249-L263
[waymo-load]: https://github.com/Tsinghua-MARS-Lab/Occ3D/blob/e6e1764ae2dd46d9ffcb0df1fcd5e9a3cdd8a19a/projects/mmdet3d_plugin/datasets/pipelines/loading.py#L113-L130
[nusc-load]: https://github.com/Tsinghua-MARS-Lab/Occ3D/blob/e6e1764ae2dd46d9ffcb0df1fcd5e9a3cdd8a19a/projects/mmdet3d_plugin/datasets/pipelines/loading.py#L169-L179
[maintainer]: https://github.com/Tsinghua-MARS-Lab/Occ3D/issues/4#issuecomment-1692919823
[cvt]: https://github.com/Tsinghua-MARS-Lab/CVT-Occ/blob/42c1d4e49d5f170840e991db1c3d73f56791d53f/docs/dataset.md
[surround-paper]: https://arxiv.org/html/2303.09551v2#S4
[surround-poisson]: https://github.com/weiyithu/SurroundOcc/blob/419bf5b47ee07ef0610950cce5ba99168c506753/tools/generate_occupancy_nuscenes/generate_occupancy_nuscenes.py#L26-L43
[surround-voxels]: https://github.com/weiyithu/SurroundOcc/blob/419bf5b47ee07ef0610950cce5ba99168c506753/tools/generate_occupancy_nuscenes/generate_occupancy_nuscenes.py#L388-L411
