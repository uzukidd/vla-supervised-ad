"""Infer with an adapted four-class surface head and frozen BEVFusion backbone.

English: run via shared/scripts/run_vla.sh; default inputs use current LiDAR only.
中文：四类新头独立推理入口；默认仅当前帧激光雷达，不改变原六类推理脚本。
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from bevfusion_native_camera import NativeBEVFusionSeg
from bevfusion_native_lidar import ReferenceSparseEncoder, hard_voxel_mean
from bevfusion_surface_data import load_native_target, load_split_rows
from infer_bevfusion_default import DEFAULT_EXPORT, PROJECT, load_sweeps, prepare_images, read_json
from train_bevfusion_surface_head import (CLASSES, GRID, THRESHOLD, MetricAccumulator,
    comparison_png, digest_file, dump_json, make_head, masked_focal_loss, require_finite)

RUN_OUTPUT = None
COLORS = np.asarray([[215, 85, 180], [65, 165, 95], [80, 130, 40], [245, 220, 75]], dtype=np.uint8)


def full_predictions(path, probability):
    """Show every native cell; supervision validity never alters predictions."""
    size, header = 420, 48
    canvas = Image.new("RGB", (3 * size, 2 * (size + header)), "#111820")
    draw = ImageDraw.Draw(canvas)
    argmax = probability.argmax(0)
    confidence = probability.max(0)
    images = [(COLORS[argmax], "Argmax: all cells / separate protocol")]
    for index, name in enumerate(CLASSES):
        mask = probability[index] >= THRESHOLD
        rgb = np.full((200, 200, 3), 25, dtype=np.uint8)
        rgb[mask] = COLORS[index]
        images.append((rgb, f"{name}: independent mask >=0.5"))
    confidence_rgb = np.stack((confidence * 255, confidence * 200, confidence * 90), -1).astype(np.uint8)
    images.append((confidence_rgb, "Maximum sigmoid probability: all cells"))
    for index, (array, title) in enumerate(images):
        x, y = (index % 3) * size, (index // 3) * (size + header)
        oriented = np.flip(array, axis=(0, 1)).copy()
        image = Image.fromarray(oriented).resize((size, size), Image.Resampling.NEAREST)
        canvas.paste(image, (x, y + header))
        draw.text((x + 8, y + 6), title, fill="white")
        draw.text((x + 8, y + 25), "+X up, +Y left | GT unknown regions NOT hidden", fill="#c4d0dd")
    canvas.save(path)


def write_report(output, report):
    metadata = html.escape(json.dumps(report, indent=2, ensure_ascii=False))
    document = f'''<!doctype html><html lang="en" id="top"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Adapted BEVFusion surface prediction</title>
<style>body{{background:#111820;color:#e6edf3;font:16px/1.65 sans-serif;max-width:1260px;margin:30px auto;padding:0 20px}}a{{color:#8acbff}}img{{width:100%;height:auto}}pre{{background:#1c2630;white-space:pre-wrap;overflow-wrap:anywhere;padding:18px}}</style>
<h1>Adapted BEVFusion surface prediction</h1><a href="#zh">中文说明</a>
<p>Scene {html.escape(report['scene'])}; sample {html.escape(report['sample_token'])}; official split: {report['split']}. Checkpoint relationship: {html.escape(report['sample_relationship'])}.</p>
<p>Frozen camera, LiDAR, fuser and decoder; adapted head class order: sidewalk, road, vegetation, crosswalk. The adapted head inherited two Conv/BN/ReLU blocks; its final four-class layer was randomly initialized before training. Base checkpoint SHA256 was verified against the head checkpoint before inference; every base and adapted head tensor was strictly loaded.</p>
<p>Current-frame input plus {report['sweeps_requested']} requested previous sweeps; no future LiDAR input. The training cache used {report['training_input_sweeps']} previous sweeps. Input distribution changed: {report['input_settings_changed']}. Native output: 4 × 200 × 200 at 0.5 m over ±50 m; row=+X, column=+Y. Display flips both axes for +X up, +Y left.</p>
<h2>Complete model predictions</h2><p>Every native cell is shown, including cells where GT is unknown. Four independent masks use fixed threshold 0.5; overlaps and unassigned cells are possible. Argmax is a separate mutually exclusive protocol and assigns every cell a class. Predictions in GT-unknown regions have no verified correctness.</p>
<img src="full_prediction.png" alt="Complete argmax, four independent masks and confidence without GT masking">
<h2>GT / threshold mask / error</h2><p>Only this comparison masks unknown GT grey. Orange is false positive, blue false negative, green agreement on valid cells; unknown cells never count as correct. Each row is an independent class. Scene-fused teacher labels are supervision rather than independently annotated ground truth.</p>
<img src="comparison.png" alt="Four class rows with GT, independent prediction and valid-only error">
<p><a href="prediction.npz">Raw native prediction + GT + validity NPZ</a> · <a href="run.json">Metadata and metrics</a></p>
<p>Single-frame metrics are descriptive. They do not establish whole-validation-set performance. Independent-mask class IoU is null for GT-absent classes; macro IoU ignores them and false positives remain recorded. Argmax confusion is valid-only, rows=GT and columns=prediction.</p><pre>{metadata}</pre>
<section lang="zh-CN" id="zh"><h2>中文说明</h2><a href="#top">English / 返回顶部</a>
<p>冻结相机、激光雷达、融合器及解码器，使用训练后的四类地图头。两组卷积/BN继承原预训练头；最后四类分类层在训练前随机初始化。推理前校验基础权重 SHA256 与新头保存的冻结权重哈希一致，并严格载入全部基础参数和新头参数。</p>
<p>仅使用当前帧与请求数量的历史激光雷达帧，不读取未来点云。默认历史帧数为0，与训练缓存保持一致；修改历史帧数量会记录输入设置差异。输出原生轴为递增X、递增Y，显示时双轴翻转为X向上、Y向左。</p>
<p>第一张图显示完整预测，未知真值区域也不遮盖；四个独立掩码阈值固定为0.5，可以有重叠或空缺。argmax属于另一套互斥协议，每格分配一类，不能与阈值掩码混同。未知真值区域预测不代表已验证正确。</p>
<p>第二张对比图为四行三列：真值、独立阈值预测、误差。未知区域灰色，不参与损失和指标、不自动算正确；误报橙色、漏报蓝色、有效区一致为绿色。类别顺序为人行道、道路、植被、人行横道。</p>
<p>场景融合教师标签并非独立人工真值；单帧指标仅供描述，不能代替完整验证集指标。真值缺失类IoU为null、从宏平均排除，误报计数仍保留。混淆矩阵只计算有效区，行为真值、列为预测。样本与训练/验证清单的关系记录于上方元数据。</p></section></html>'''
    (output / "index.html").write_text(document, encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional base checkpoint override; must match the head's frozen SHA256")
    parser.add_argument("--export-root", type=Path, help="Defaults to training export root recorded in the head checkpoint")
    parser.add_argument("--split-audit", type=Path, help="Defaults to official split audit recorded during training")
    parser.add_argument("--scene", help="Only a scene present in the export is allowed")
    parser.add_argument("--sample-index", type=int, default=0, help="Zero-based within selected scene, otherwise export order")
    parser.add_argument("--sample-token")
    parser.add_argument("--sweeps", type=int, default=0, help="Number of PREVIOUS LiDAR sweeps; default matches current-only training")
    parser.add_argument("--dataset-root", type=Path, default=Path("/mnt/d/datasets/nuscenes"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.sweeps < 0 or args.sample_index < 0:
        parser.error("sweeps and sample-index must be nonnegative")
    return parser, args


@torch.inference_mode()
def main():
    parser, args = parse_args()
    start = time.monotonic()
    torch.set_num_threads(8)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use shared/scripts/run_vla.sh")
    head_file = args.head_checkpoint.resolve(strict=True)
    adapted = torch.load(head_file, map_location="cpu", weights_only=True)
    if adapted.get("format") != "bevfusion-surface-head-v1" or tuple(adapted["classes"]) != CLASSES:
        raise ValueError("Unsupported adapted checkpoint format/classes")
    if adapted["model_grid"] != GRID:
        raise ValueError("Adapted head grid differs from the native model grid")
    provenance = adapted.get("run_config", {}).get("provenance", {})
    root = (args.export_root or Path(provenance.get("export_root", DEFAULT_EXPORT))).resolve(strict=True)
    audit_value = args.split_audit or provenance.get("split_audit")
    if audit_value is None:
        parser.error("Head checkpoint lacks split audit; provide --split-audit")
    audit = Path(audit_value).resolve(strict=True)
    split_rows = load_split_rows(root, audit)
    all_rows = [json.loads(line) for line in (root / read_json(root / "dataset.json")["sample_index"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    available = sorted({row["scene"] for row in all_rows})
    if args.scene:
        if args.scene not in available:
            parser.error(f"Scene {args.scene!r} is not exported. Available scenes: {', '.join(available)}")
        rows = sorted((r for r in all_rows if r["scene"] == args.scene), key=lambda r: (r["timestamp_us"], r["sample_token"]))
    else:
        rows = all_rows
    if args.sample_token:
        matches = [r for r in rows if r["sample_token"] == args.sample_token]
        if len(matches) != 1:
            parser.error("Sample token must occur exactly once in the selected scene/export")
        row = matches[0]
    else:
        if args.sample_index >= len(rows):
            parser.error(f"--sample-index must be in [0,{len(rows)-1}]")
        row = rows[args.sample_index]
    membership = {r["sample_token"]: split for split, members in split_rows.items() for r in members}
    split = membership[row["sample_token"]]
    selected = adapted["train_split_identity"]["selected_sample_tokens"]
    token = row["sample_token"]
    relationship = ("selected training sample" if token in selected["train"] else
                    "validation sample used for checkpoint selection" if token in selected["val"] else
                    "official training scene outside selected head-training samples" if split == "train" else
                    "official validation scene outside checkpoint-selection samples")
    base = (args.checkpoint or Path(adapted["frozen_checkpoint"])).resolve(strict=True)
    print(f"[provenance] hashing base checkpoint {base}", flush=True)
    base_hash = digest_file(base)
    if base_hash != adapted["frozen_checkpoint_sha256"]:
        raise ValueError("Base checkpoint hash differs from the adapted head's frozen backbone")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    global RUN_OUTPUT
    RUN_OUTPUT = output
    train_sweeps = provenance.get("cache_settings", {}).get("input_sweeps", 0)
    loss_alpha = float(adapted['run_config']['loss']['alpha'])
    report = {"status": "running", "classes": list(CLASSES), "scene": row["scene"], "sample_token": token,
              "split": split, "sample_relationship": relationship, "export_root": str(root), "split_audit": str(audit),
              "head_checkpoint": str(head_file), "head_checkpoint_sha256": digest_file(head_file),
              "head_epoch": adapted["epoch"], "head_trainable_mode": adapted["trainable"],
              "head_initialization": adapted["initialization"], "checkpoint": str(base), "checkpoint_sha256": base_hash,
              "model_grid": GRID, "sweeps_requested": args.sweeps, "training_input_sweeps": train_sweeps,
              "input_settings_changed": args.sweeps != train_sweeps,
              "torch_version": str(torch.__version__), "device": args.device, "num_threads": torch.get_num_threads(),
              "tf32": {"cudnn": False, "matmul": False},
              "gpu": torch.cuda.get_device_name(args.device) if torch.device(args.device).type == "cuda" else None,
              "backend": "checkpoint-compatible native PyTorch; compiled end-to-end numerical parity not established"}
    dump_json(output / "run.json", report)
    print(f"[selected] scene={row['scene']} token={token} split={split}", flush=True)
    weights = torch.load(base, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in weights.get("state_dict", weights).items()}
    model = NativeBEVFusionSeg(camera_batch_size=1, pool_depth_chunk=16)
    report["dense_load"] = model.load_checkpoint(state)
    lidar = ReferenceSparseEncoder()
    prefix = "encoders.lidar.backbone."
    lidar_state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    lidar.load_state_dict(lidar_state, strict=True)
    if report["dense_load"]["loaded_tensors"] + len(lidar_state) != len(state):
        raise ValueError("Unconsumed base checkpoint tensor")
    if len(state) != 465:
        raise ValueError(f"Expected the verified 465-tensor base checkpoint; got {len(state)}")
    report["loaded_tensor_count"] = len(state)
    report["lidar_loaded_tensor_count"] = len(lidar_state)
    head, _ = make_head()
    head.load_state_dict(adapted["head_state_dict"], strict=True)
    model.heads["map"] = head
    model.requires_grad_(False).eval().to(args.device)
    lidar.requires_grad_(False).eval().to(args.device)
    del weights, state, lidar_state, adapted, head
    frame = read_json(root / row["frame"])
    images, c2l, intrinsics, augmentation, _ = prepare_images(root, frame, args.device)
    points, _, sweep_details = load_sweeps(root, frame, args.dataset_root, args.sweeps)
    report["sweep_details"] = sweep_details
    report["point_count"] = len(points)
    voxels, coordinates = hard_voxel_mean(points)
    report["voxel_count"] = len(coordinates)
    print(f"[lidar] points={len(points)} voxels={len(coordinates)}", flush=True)
    lfeat = lidar(torch.as_tensor(voxels, dtype=torch.float32, device=args.device),
                  torch.as_tensor(coordinates, dtype=torch.long, device=args.device), verbose=False)
    print("[camera] extracting frozen features", flush=True)
    cfeat = model.extract_camera_features(images, c2l, intrinsics, augmentation, torch.eye(4, device=args.device)[None])
    fused = model.fuser(torch.cat((cfeat, lfeat), dim=1))
    decoder = model.decoder["neck"](model.decoder["backbone"](fused))[0]
    if decoder.shape != (1, 512, 128, 128):
        raise ValueError("Unexpected decoder shape")
    # Training sees FP16 torch-saved decoder caches cast back to float32.
    # Reproduce that quantization boundary for inference parity.
    decoder = decoder.to(torch.float16).to(torch.float32)
    logits = model.heads["map"](decoder, return_logits=True)
    require_finite(logits, "adapted surface logits")
    probability = logits.float().sigmoid()[0].cpu().numpy()
    if probability.shape != (4, 200, 200):
        raise ValueError("Unexpected four-class output shape")
    # Supervision is read AFTER feature extraction and prediction.
    data = load_native_target(root, row)
    target = torch.as_tensor(data["target"], device=args.device)[None]
    valid = torch.as_tensor(data["valid"], dtype=torch.bool, device=args.device)[None]
    labels = torch.as_tensor(data["labels"], dtype=torch.uint8, device=args.device)[None]
    valid &= labels != 0
    loss = masked_focal_loss(logits, target, valid, alpha=loss_alpha)
    report['loss_alpha'] = loss_alpha
    meter = MetricAccumulator()
    meter.update(logits, target, valid, labels, loss)
    report["single_frame_metrics"] = meter.result()
    report["threshold"] = THRESHOLD
    report["decoder_quantization"] = "FP32 -> FP16 -> FP32, matching the frozen training cache boundary"
    report["gt_used_as_model_input"] = False
    report["full_prediction_gt_masked"] = False
    report["native_valid_cells"] = int(valid.sum().item())
    np.savez_compressed(output / "prediction.npz", probabilities=probability,
                        masks=probability >= THRESHOLD, argmax_labels=probability.argmax(0).astype(np.uint8) + 1,
                        classes=np.asarray(CLASSES), target=np.asarray(data["target"]),
                        valid=valid[0].cpu().numpy(), labels=np.asarray(data["labels"]),
                        sample_token=np.asarray(token), scene=np.asarray(row["scene"]), split=np.asarray(split),
                        threshold=np.asarray(THRESHOLD), grid_json=np.asarray(json.dumps(GRID)))
    comparison_png(output / "comparison.png", np.asarray(data["target"]), probability, valid[0].cpu().numpy())
    full_predictions(output / "full_prediction.png", probability)
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize()
        report["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated(args.device) / 1024**3
    report.update(status="completed", elapsed_seconds=time.monotonic() - start)
    dump_json(output / "run.json", report)
    write_report(output, report)
    print(f"[done] prediction={output / 'prediction.npz'} report={output / 'index.html'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if RUN_OUTPUT is not None:
            path = RUN_OUTPUT / "run.json"
            record = read_json(path) if path.exists() else {}
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            dump_json(path, record)
        raise
