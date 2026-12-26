"""Generate an Occ3D preview directly from raw nuScenes keyframes."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from shared.python.runtime import save_json
from tasks.nuscenes_sam3.python.occ3d_grid import add_grid_args, grid_config
from tasks.nuscenes_sam3.python.occ3d_kinematics import tracking_profiles
from tasks.nuscenes_sam3.python.occ3d_modules import add_module_args, module_config
from tasks.nuscenes_sam3.python.occ3d_sam3_video import (
    add_tracking_args, road_classes, tracking_classes,
)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--version', choices=('v1.0-mini', 'v1.0-trainval'), required=True)
    parser.add_argument('--scenes', nargs='+', required=True)
    parser.add_argument('--samples', type=int, required=True, help='Maximum number of output keyframes. Fusion uses complete source scenes.')
    parser.add_argument('--start-index', type=int, default=0, help='Offset of the first output keyframe')
    parser.add_argument('--classes-file', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--box-model-root', type=Path)
    parser.add_argument('--box-checkpoint', type=Path, default=Path('data/checkpoints/bevfusion-det.pth'))
    parser.add_argument('--box-config', type=Path, default=Path('config/convfuser.yaml'))
    parser.add_argument('--box-backend', choices=('auto', 'cuda', 'reference', 'compatible'), default='auto')
    parser.add_argument('--box-score-threshold', type=float, default=.3)
    parser.add_argument('--no-occlusion', action='store_true')
    parser.add_argument('--knn', action='store_true')
    parser.add_argument('--refine', action='store_true')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    add_grid_args(parser)
    add_module_args(parser)
    add_tracking_args(parser)
    return parser


def _build_scene_sources(work, sam3_dir, dataset_dir, version, scenes, detector):
    """Adapt newly inferred SAM3 labels and detector boxes to the preview schema."""
    import numpy as np

    from tasks.flat_ground.python.geometry import pose_matrix
    from tasks.flat_ground.python.project_semantics import CameraFrames
    from tasks.nuscenes_sam3.python.occ3d_generator import _component
    from tasks.nuscenes_sam3.python.scene_export import lidar_records, source_frames

    dataset = CameraFrames(dataset_dir, version=version)
    classes = json.loads((sam3_dir / 'classes.json').read_text(encoding='utf-8'))
    names = {row['id']: row['name'] for row in classes}
    sources = source_frames(sam3_dir, dataset, scenes)
    lidars = lidar_records(dataset)
    scene_sizes = Counter(sample['scene_token'] for sample in dataset.tables['sample'].values())
    groups = {}
    for row in sources:
        scene = _component(row['scene']['name'])
        groups.setdefault(scene, []).append(row)

    stage = 'bevfusion' if detector is not None else 'prepare_points'
    print(f'OCC3D_STAGE {stage} {len(sources)} frames across {len(groups)} scenes', flush=True)
    scene_root = work / 'scenes'
    scene_root.mkdir(exist_ok=True)
    for scene, rows in groups.items():
        rows.sort(key=lambda row: int(lidars[row['sample']['token']]['timestamp']))
        directory = scene_root / scene
        directory.mkdir()
        first_cameras = dataset.cameras(rows[0]['sample']['token'])
        scene_to_global = pose_matrix(first_cameras[0]['ego_pose'])
        global_to_scene = np.linalg.inv(scene_to_global)
        frames = []
        for row in rows:
            frame = row['path']
            token = _component(row['sample']['token'])
            scan = lidars[token]
            calibration = dataset.tables['calibrated_sensor'][scan['calibrated_sensor_token']]
            ego = dataset.tables['ego_pose'][scan['ego_pose_token']]
            lidar_to_global = pose_matrix(ego) @ pose_matrix(calibration)
            raw_path = dataset.root / scan['filename']
            raw_bytes = raw_path.stat().st_size
            if not raw_bytes or raw_bytes % (5 * np.dtype('<f4').itemsize):
                raise ValueError(f'Expected a nonempty float32 Nx5 LiDAR file: {raw_path}')
            raw_points = np.fromfile(raw_path, dtype='<f4').reshape(-1, 5)
            with np.load(frame / 'points.npz', allow_pickle=False) as archive:
                xyz = archive['xyz']
                labels = archive['prediction']
                filtered_labels = archive['filtered_prediction']
            if not np.array_equal(xyz, raw_points[:, :3]):
                raise ValueError(f'SAM3 points do not match the raw LiDAR scan for {token}')

            box_file = None
            if detector is not None:
                boxes = detector.detect(
                    points=raw_points, cameras=dataset.cameras(token), lidar_to_global=lidar_to_global,
                    lidar_to_scene=global_to_scene @ lidar_to_global, names=names,
                )
                box_file = f'{token}_boxes.json'
                save_json(directory / box_file, boxes)
                print(f'OCC3D_BEVFUSION {scene} {token} {len(boxes["boxes"])} boxes', flush=True)
            np.savez_compressed(directory / f'{token}.npz', xyz_lidar=xyz, labels=labels,
                                filtered_labels=filtered_labels, lidar_to_global=lidar_to_global)
            frames.append({
                'sample_token': token, 'lidar_token': scan['token'], 'lidar_timestamp': scan['timestamp'],
                'source_dir': frame.relative_to(work).as_posix(),
                **({'bounding_box_file': box_file} if box_file else {}),
            })

        save_json(directory / 'manifest.json', {
            'scene': scene, 'version': version, 'classes': classes, 'frames': frames,
            'metadata': {'scene_to_global': scene_to_global.tolist(),
                         'complete_scene': len(rows) == scene_sizes[rows[0]['sample']['scene_token']]},
        })
    return scene_root, list(groups)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.samples < 1 or args.start_index < 0:
        parser.error('--samples must be positive and --start-index must be nonnegative')
    if len(set(args.scenes)) != len(args.scenes):
        parser.error('--scenes must contain unique names')
    if (args.sam3_tracking or args.road_instances) and args.device != 'cuda':
        parser.error('SAM 3 跨帧跟踪需要 CUDA')
    if args.motion_smoothing and args.disable_bevfusion and not args.sam3_tracking:
        parser.error('KF/EKF + RTS 需要开启 BEVFusion 或 SAM 3 跟踪')
    if not args.disable_bevfusion and args.box_model_root is None:
        parser.error('--box-model-root is required unless --disable-bevfusion is set')
    if not args.disable_bevfusion and not 0 <= args.box_score_threshold <= 1:
        parser.error('--box-score-threshold must be in [0,1]')
    if args.refine and args.no_occlusion:
        parser.error('--refine requires occlusion')

    try:
        grid_config(args.grid_lower, args.grid_upper, args.voxel_size)
        modules = module_config(vars(args))
    except ValueError as error:
        parser.error(str(error))

    output = args.output_dir.resolve()
    work = args.work_dir.resolve()
    sam3_dir = work / 'sam3'
    if output.is_relative_to(work) or work.is_relative_to(output):
        parser.error('--work-dir and --output-dir must be separate directories')
    for directory in (output, sam3_dir, work / 'scenes'):
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise FileExistsError(f'Choose an empty directory: {directory}')

    from tasks.flat_ground.python.project_semantics import CameraFrames
    from tasks.nuscenes_sam3.python import occ3d_generator, six_class
    from tasks.nuscenes_sam3.python.occ3d_modules import build_detector

    dataset = args.dataset_dir.resolve(strict=True)
    classes_file = args.classes_file.resolve(strict=True)
    if args.sam3_tracking or args.road_instances:
        from tasks.nuscenes_sam3.python.semantic_schema import categories_from_txt, taxonomy_from_categories
        try:
            categories = categories_from_txt(classes_file)
            names = taxonomy_from_categories(categories)
            if args.road_instances:
                modules['road_classes'] = road_classes(args.road_classes, names)
            if args.sam3_tracking:
                modules['video_classes'] = tracking_classes(args.sam3_track_classes, names)
                modules['sam3_track_profiles'] = tracking_profiles(modules['video_classes'], args.sam3_track_profiles)
            modules['video_categories'] = categories
            modules['video_dir'] = work / 'sam3_video'
        except ValueError as error:
            parser.error(str(error))
    available = CameraFrames(dataset, version=args.version).frames('all', args.scenes)
    targets = available[args.start_index:args.start_index + args.samples]
    if not targets:
        parser.error('--start-index is outside the selected scenes')
    target_tokens = [row['sample_token'] for row in targets]
    source_scenes = sorted({row['scene_name'] for row in targets})
    source_count = sum(row['scene_name'] in source_scenes for row in available)
    detector = build_detector(args)
    print(f'OCC3D_STAGE sam3 {source_count} fusion keyframes, {len(target_tokens)} output keyframes', flush=True)
    code = six_class.main([
        '--dataset-dir', str(dataset), '--version', args.version, '--split', 'all',
        '--scenes', *source_scenes, '--samples', str(source_count), '--start-index', '0',
        '--classes-file', str(classes_file), '--points-only',
        '--device', args.device, '--precision', 'bf16' if args.device == 'cuda' else 'fp32',
        '--output-dir', str(sam3_dir),
    ])
    if code:
        return code

    source, scenes = _build_scene_sources(work, sam3_dir, dataset, args.version, source_scenes, detector)
    del detector
    print(f'OCC3D_STAGE preview {len(target_tokens)} frames across {len(scenes)} scenes', flush=True)
    occ3d_generator.preview(source, output, dataset, args.version, scenes, target_tokens=target_tokens,
                            occlusion=not args.no_occlusion, knn=args.knn, refine=args.refine,
                            grid_lower=args.grid_lower, grid_upper=args.grid_upper, voxel_size=args.voxel_size,
                            **modules)
    print(f'OCC3D_DONE {output}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
