"""Generate an Occ3D preview directly from synchronized VLA sensor frames."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from shared.python.runtime import ROOT, ensure_environment, save_json
from tasks.nuscenes_sam3.python.occ3d_grid import VLA_GRID_FRAME, add_grid_args, grid_config
from tasks.nuscenes_sam3.python.occ3d_modules import add_module_args, module_config


CAMERA_CHANNELS = {
    'front': 'CAM_FRONT', 'left_front': 'CAM_FRONT_LEFT', 'right_front': 'CAM_FRONT_RIGHT',
    'rear': 'CAM_BACK', 'left_rear': 'CAM_BACK_LEFT', 'right_rear': 'CAM_BACK_RIGHT',
}
CAMERA_LIDAR = {
    'front': 'front', 'rear': 'back',
    'left_front': 'left', 'left_rear': 'left',
    'right_front': 'right', 'right_rear': 'right',
}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--version', choices=('vla',), required=True)
    parser.add_argument('--scenes', nargs='+', required=True)
    parser.add_argument('--samples', type=int, required=True, help='Maximum number of output frames. Fusion uses complete source scenes.')
    parser.add_argument('--start-index', type=int, default=0, help='Offset of the first output frame')
    parser.add_argument('--classes-file', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--box-model-root', type=Path, required=True)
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
    return parser


def _pose(transform):
    """Serialize a rigid transform as Occ3D's wxyz quaternion and XYZ translation."""
    import numpy as np

    rotation = transform[:3, :3]
    trace = np.trace(rotation)
    if trace > 0:
        w = np.sqrt(1 + trace) / 2
        x, y, z = (rotation[[2, 0, 1], [1, 2, 0]] - rotation[[1, 2, 0], [2, 0, 1]]) / (4 * w)
        quaternion = np.array([w, x, y, z])
    else:
        i = int(np.argmax(rotation.diagonal()))
        j, k = (i + 1) % 3, (i + 2) % 3
        axis = np.empty(3)
        axis[i] = np.sqrt(1 + rotation[i, i] - rotation[j, j] - rotation[k, k]) / 2
        axis[j] = (rotation[j, i] + rotation[i, j]) / (4 * axis[i])
        axis[k] = (rotation[k, i] + rotation[i, k]) / (4 * axis[i])
        w = (rotation[k, j] - rotation[j, k]) / (4 * axis[i])
        quaternion = np.r_[w, axis]
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0:
        quaternion *= -1
    return {'rotation': quaternion.tolist(), 'translation': transform[:3, 3].tolist()}


def _camera_geometry(sample, camera):
    return {'camera': CAMERA_CHANNELS[camera.name], 'intrinsic': camera.intrinsic,
            'camera_to_global': sample.ego_to_scene @ camera.camera_to_ego}


def _segment_frame(scene, sample, segmenter, categories, names, directory, save_masks):
    import numpy as np
    from PIL import Image

    from tasks.nuscenes_sam3.python.pointcloud_semantics import fuse_point_labels
    from tasks.nuscenes_sam3.python.scene_export import project_camera_points
    from tasks.nuscenes_sam3.python.six_class import RiderMask

    points, _, lidar_slices = scene.load_lidar(sample, with_slices=True)
    xyz = points[:, :3]
    observations = []
    for camera in sample.cameras:
        image = Image.fromarray(scene.load_camera(camera))
        geometry = {'intrinsic': camera.intrinsic, 'camera_to_global': camera.camera_to_ego}
        source = lidar_slices[CAMERA_LIDAR[camera.name]]
        indices, pixels, _ = project_camera_points(xyz[source], geometry, image.size)
        rider = RiderMask((image.height, image.width), names)
        mask, _ = segmenter.predict(image, categories, instance_callback=rider)
        mask = rider.apply(mask)
        observations.append({'point_indices': indices + source.start, 'prediction': mask[pixels[:, 1], pixels[:, 0]]})
        if save_masks:
            Image.fromarray(mask).save(directory / f'{CAMERA_CHANNELS[camera.name]}_class_ids.png')
    direct = fuse_point_labels(len(xyz), observations, len(names))['prediction']
    np.save(directory / 'labels.npy', direct, allow_pickle=False)


def _run_sam3(args, selected, targets, categories, names, work):
    from shared.python.sam3 import Sam3Segmenter
    from tasks.nuscenes_sam3.python.occ3d_generator import _component
    import torch

    segmenter = Sam3Segmenter((ROOT / 'models/sam3/sam3.pt').resolve(), args.device,
                              'bf16' if args.device == 'cuda' else 'fp32', .5, .5)
    try:
        for scene in selected:
            for sample in scene.samples:
                token = _component(sample.token)
                directory = work / token
                directory.mkdir()
                _segment_frame(scene, sample, segmenter, categories, names, directory, token in targets)
                print(f'OCC3D_SAM3 {scene.name} {token}', flush=True)
    finally:
        del segmenter
        gc.collect()
        if args.device == 'cuda':
            torch.cuda.empty_cache()


def _detect_frame(scene, sample, points, detector, names, scratch):
    import numpy as np
    from PIL import Image

    raw_points = np.zeros((len(points), 5), dtype=np.float32)
    raw_points[:, :4] = points
    # The native reader supplies rectified RGB images of one calibrated size.
    with TemporaryDirectory(prefix='rectified-', dir=scratch) as directory:
        cameras = []
        for camera in sample.cameras:
            geometry = _camera_geometry(sample, camera)
            image_path = Path(directory) / f'{geometry["camera"]}.png'
            Image.fromarray(scene.load_camera(camera)).save(image_path, compress_level=1)
            cameras.append({**geometry, 'image_path': image_path})
        # The merged cloud already uses the reference sample's ego coordinates.
        report = detector.detect(points=raw_points, cameras=cameras, lidar_to_global=sample.ego_to_scene,
                                 lidar_to_scene=sample.ego_to_scene, names=names)
    report['metadata'].update(
        image_paths_are_temporary=True,
        source_images={CAMERA_CHANNELS[camera.name]: str(camera.path) for camera in sample.cameras},
        prediction_coordinate_frame='reference VLA sample ego',
        point_format='motion-compensated XYZ in sample ego, original intensity, zero time lag')
    return report


def _scene_records(scene, detector, names, lookup, sam3, directory):
    import numpy as np

    from tasks.nuscenes_sam3.python import occ3d_generator as occ
    from tasks.nuscenes_sam3.python.object_pointclouds import ObjectPointClouds
    from tasks.nuscenes_sam3.python.object_tracking import SceneTracker

    tracker, filterer = SceneTracker(), ObjectPointClouds(names)
    records = []
    directory.mkdir()
    for index, sample in enumerate(scene.samples):
        token = occ._component(sample.token)
        points, _ = scene.load_lidar(sample)
        direct = np.load(sam3 / token / 'labels.npy', allow_pickle=False)
        if direct.shape != (len(points),) or direct.dtype != np.uint8:
            raise ValueError(f'SAM3 labels do not align with the VLA returns for {token}')
        report = _detect_frame(scene, sample, points, detector, names, directory)
        save_json(directory / f'{token}_boxes.json', report)
        xyz = occ._apply(points[:, :3], sample.ego_to_scene).astype(np.float32)
        timestamp = sample.timestamp_ns // 1_000
        tracking = occ._track_frame_points(xyz, direct, report['boxes'], names, lookup,
                                           filterer, tracker, timestamp, index)
        records.append({'token': token, 'timestamp_us': timestamp, 'sample': sample, 'xyz': xyz,
                        'ego_to_global': sample.ego_to_scene, 'scene_to_ego': np.linalg.inv(sample.ego_to_scene),
                        'surface_ids': [], **tracking})
        print(f'OCC3D_BEVFUSION {scene.name} {token} {len(report["boxes"])} boxes', flush=True)
    return records, tracker.tracks()


def _preview_cameras(dataset, scene, record, names, lookup, sam3, out, refine, xyz_ego, point_labels, lidar_slices):
    import numpy as np
    from PIL import Image

    from tasks.nuscenes_sam3.python import occ3d_generator as occ

    token, sample = record['token'], record['sample']
    inputs, views, metadata = [], [], {}
    ego = _pose(sample.ego_to_scene)
    for camera in sample.cameras:
        geometry = _camera_geometry(sample, camera)
        channel = geometry['camera']
        camera_token = f'{token}_{channel}'
        image = Image.fromarray(scene.load_camera(camera))
        width, height = image.size
        with Image.open(sam3 / token / f'{channel}_class_ids.png') as saved:
            mask = np.asarray(saved)
        if mask.shape != (height, width) or mask.dtype != np.uint8:
            raise ValueError(f'SAM3 mask does not align with rectified VLA camera {camera_token}')
        image.thumbnail((800, 450))
        path = Path('preview_images') / f'{camera_token}.jpg'
        overlay_path = path.with_name(f'{path.stem}_occ3d_overlay.jpg')
        image.save(out / path, quality=85)
        occ._camera_overlay(image, mask, lookup, names, record, geometry).save(out / overlay_path, quality=90)
        inputs.append({'intrinsic': camera.intrinsic, 'camera_to_ego': camera.camera_to_ego,
                       'width': width, 'height': height, **({'mask': lookup[mask]} if refine else {})})
        lidar_name = CAMERA_LIDAR[camera.name]
        source = lidar_slices[lidar_name]
        views.append({'channel': channel, 'src': path.as_posix(), 'overlay_src': overlay_path.as_posix(),
                      'points_src': occ._write_camera_points(
                          out, path, xyz_ego[source], point_labels[source], camera.camera_to_ego,
                          camera.intrinsic, (width, height), image.size)})
        source = occ._contained(dataset, camera.path)
        metadata[camera_token] = {
            'channel': channel, 'sensor_name': camera.name,
            'img_path': (Path('imgs') / channel / source.name).as_posix(),
            'source_path': source.relative_to(dataset).as_posix(),
            'timestamp_ns': camera.timestamp_ns, 'timestamp_us': camera.timestamp_ns // 1_000,
            'receive_timestamp_ns': camera.receive_timestamp_ns, 'header_timestamp_ns': camera.header_timestamp_ns,
            'intrinsic': camera.source_intrinsic.tolist(), 'distortion': camera.source_distortion.tolist(),
            'camera_model': camera.model, 'rectified_intrinsic': camera.intrinsic.tolist(),
            'rectified_image_size': [width, height], 'extrinsic': _pose(camera.camera_to_ego), 'ego_pose': ego,
        }
    return inputs, views, metadata


def _lidar_metadata(dataset, sample):
    from tasks.nuscenes_sam3.python import occ3d_generator as occ

    records = []
    for lidar in sample.lidars:
        path = occ._contained(dataset, lidar.path)
        records.append({'token': f'{sample.token}_lidar_{occ._component(lidar.name)}', 'channel': lidar.name,
                        'path': path.relative_to(dataset).as_posix(), 'format': path.suffix.lower().lstrip('.'),
                        'layout': lidar.layout, 'lidar_to_ego': lidar.lidar_to_ego.tolist(),
                        'timestamp_ns': lidar.timestamp_ns, 'timestamp_us': lidar.timestamp_ns // 1_000,
                        'receive_timestamp_ns': lidar.receive_timestamp_ns,
                        'header_timestamp_ns': lidar.header_timestamp_ns})
    return records


def _vla_vote_observations(scene, records):
    import numpy as np
    from tasks.nuscenes_sam3.python.occ3d_generator import _apply

    for record in records:
        points, origins = scene.load_lidar(record['sample'])
        pose = record['sample'].ego_to_scene
        unique, ids = np.unique(origins, axis=0, return_inverse=True)
        yield [(_apply(origin, pose), _apply(points[ids == i, :3], pose))
               for i, origin in enumerate(unique)]


def _write_frame(dataset, scene, record, scene_cloud, templates, names, lookup, sam3, out, viewer, grid, args, voted=None):
    import numpy as np

    from tasks.nuscenes_sam3.python import occ3d_generator as occ
    from tasks.nuscenes_sam3.python.occ3d_voxels import visibility

    started = perf_counter()
    token, sample = record['token'], record['sample']
    raw_points, origins, lidar_slices = scene.load_lidar(sample, with_slices=True)
    if 'sample_indices' in record:
        origins = origins[record['sample_indices']]
    xyz_ego = occ._apply(record['xyz'], record['scene_to_ego'])
    cameras, views, camera_metadata = _preview_cameras(dataset, scene, record, names, lookup, sam3, out,
                                                      args.refine, raw_points[:, :3], record['current_labels'], lidar_slices)
    lower, upper, resolution = (grid[key] for key in ('lower', 'upper', 'resolution'))
    voted_free = None if voted is None else voted.in_frame(grid, record['scene_to_ego'])
    semantics, occupied, voted_free = occ._voxelize_frame(
        scene_cloud, record, templates, lower, upper, resolution, voted_free=voted_free)
    origin = sample.lidars[0].lidar_to_ego[:3, 3]
    inputs = (semantics, occupied, xyz_ego, origin, cameras, lower, resolution)
    options = {'occlusion': not args.no_occlusion, 'include_occupied_mask': True,
               'exclude_ego_roof': False, 'lidar_origins': origins, 'voted_free': voted_free}
    labels = visibility(*inputs, **options, refine=args.refine)
    folder = out / 'frames' / token
    folder.mkdir()
    lidar_preview = occ._write_lidar_layer(folder, raw_points[:, :3], record['current_labels'])
    archive = folder / 'labels.npz'
    np.savez_compressed(archive, **{key: labels[key] for key in ('semantics', 'mask_lidar', 'mask_camera')})
    picture = {**occ._packed(labels), 'current': occ._current_frame_preview(
        raw_points[:, :3], record['current_labels'], origin, cameras, grid)}
    if args.refine:
        picture['before'] = occ._packed(visibility(*inputs, **options))
    payload = folder / 'preview.js'
    index = len(viewer['frames'])
    payload.write_text(f'window.__occ3dFrame({index},' + json.dumps(picture, separators=(',', ':')) + ');\n', encoding='utf-8')
    viewer['frames'].append({'scene': scene.name, 'token': token, 'timestamp_us': record['timestamp_us'],
                             'data_src': payload.relative_to(out).as_posix(), 'cameras': views,
                             'lidar_src': lidar_preview.relative_to(out).as_posix(),
                             **occ._viewer_frame_objects(record)})
    return {'scene': scene.name, 'token': token, 'timestamp_us': record['timestamp_us'],
            'timestamp_ns': sample.timestamp_ns, 'npz': archive.relative_to(out).as_posix(),
            'sha256': occ._digest(archive), 'ego_pose': _pose(sample.ego_to_scene),
            'lidar_sensors': _lidar_metadata(dataset, sample), 'camera_sensor': camera_metadata,
            'statistics': occ._label_stats(labels), 'ego_roof_returns_removed': 0,
            'box_filter': record['box_filter'], 'elapsed_seconds': round(perf_counter() - started, 3)}


def _preview(args, dataset, selected, targets, classes, grid, work, out, detector):
    from tasks.nuscenes_sam3.python import occ3d_generator as occ
    from tasks.nuscenes_sam3.python.occ3d_preview_html import render_viewer

    started = perf_counter()
    (out / 'frames').mkdir()
    (out / 'preview_images').mkdir()
    scene_root = work / 'scenes'
    scene_root.mkdir(exist_ok=True)
    modules = module_config(vars(args))
    manifest = {'format': occ.PREVIEW_FORMAT, 'status': 'running', 'dataset_id': 'vla', 'version': 'vla',
                'dataset_root': str(dataset), 'source_directory': str(scene_root), 'grid': grid,
                'classes': list(occ.CLASSES), 'frames': [], 'train_split': [scene.name for scene in selected],
                'val_split': [], 'split_policy': 'VLA has no official split; all selected scenes are assigned to train.',
                'options': {'static_scope': 'all_static', 'occlusion': not args.no_occlusion,
                            'knn': args.knn, 'refine': args.refine, 'class_map': {}, **modules},
                'semantic_projection_camera_to_lidar': dict(CAMERA_LIDAR),
                'ego_roof_filter': {'enabled': False}, 'label_type': 'pseudo_labels', 'scene_reports': {},
                'scene_fusion': (occ.SCENE_FUSION if modules['dynamic_densification']
                                 else occ.SCENE_FUSION_CURRENT_DYNAMIC)}
    save_json(out / 'manifest.json', manifest)
    viewer = {'grid': grid, 'classes': list(occ.CLASSES), 'colors': list(occ.OCC3D_COLORS), 'frames': [], 'tracks_by_scene': {}}
    names, lookup = occ._taxonomy({'classes': classes}, {})
    for scene in selected:
        # Complete source scenes supply points for the joint vote and observations for tracking.
        began = perf_counter()
        print(f'OCC3D_STAGE bevfusion {len(scene.samples)} frames in {scene.name}', flush=True)
        records, tracks = _scene_records(scene, detector, names, lookup, work / 'sam3', scene_root / scene.name)
        read_and_tracking_seconds = perf_counter() - began
        output_records = [record for record in records if record['token'] in targets]
        for record in output_records:
            record['current_labels'] = record['labels'].copy()
        voted = None
        vote_started = perf_counter()
        if modules['occupancy_vote']:
            from tasks.nuscenes_sam3.python.occ3d_voting import scene_free_votes

            print(f'OCC3D_STAGE occupancy_vote {len(records)} frames in {scene.name}', flush=True)
            voted = scene_free_votes(_vla_vote_observations(scene, records),
                                     [r['scene_to_ego'] for r in output_records], len(records), grid,
                                     modules['occupancy_vote_percent'])
        vote_seconds = perf_counter() - vote_started if modules['occupancy_vote'] else 0.
        scene_cloud, templates, timers = occ._fuse_scene_points(records, 'all_static', args.knn, modules)
        timers['occupancy_vote_seconds'] = vote_seconds
        print(f'OCC3D_STAGE preview {len(output_records)} frames in {scene.name}', flush=True)
        manifest['scene_reports'][scene.name] = {
            'frames': len(output_records), 'fusion_frames': len(records), 'fused_points': len(scene_cloud[0]),
            'object_templates': len(templates), 'source_complete_scene': True,
            'source_class_mapping': {name: occ.CLASSES[lookup[cid]] if lookup[cid] != occ.UNMAPPED else None
                                     for cid, name in names.items()},
            'read_and_tracking_seconds': read_and_tracking_seconds, 'vla_metadata': scene.metadata, **timers,
        }
        viewer['tracks_by_scene'][scene.name] = tracks
        for record in output_records:
            manifest['frames'].append(_write_frame(dataset, scene, record, scene_cloud, templates, names, lookup,
                                                   work / 'sam3', out, viewer, grid, args, voted=voted))
            print(f'OCC3D_FRAME {scene.name} {record["token"]}', flush=True)
        del records, output_records, scene_cloud, templates
    (out / 'index.html').write_text(render_viewer(viewer), encoding='utf-8')
    manifest.update(status='completed', elapsed_seconds=round(perf_counter() - started, 3))
    save_json(out / 'manifest.json', manifest)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.samples < 1 or args.start_index < 0:
        parser.error('--samples must be positive and --start-index must be nonnegative')
    if len(set(args.scenes)) != len(args.scenes):
        parser.error('--scenes must contain unique names')
    if not 0 <= args.box_score_threshold <= 1:
        parser.error('--box-score-threshold must be in [0,1]')
    if args.refine and args.no_occlusion:
        parser.error('--refine requires occlusion')
    try:
        grid = grid_config(args.grid_lower, args.grid_upper, args.voxel_size)
        module_config(vars(args))
        grid['frame'] = VLA_GRID_FRAME
    except ValueError as error:
        parser.error(str(error))

    ensure_environment()
    dataset, classes_file = (path.resolve(strict=True) for path in (args.dataset_dir, args.classes_file))
    out, work = args.output_dir.resolve(), args.work_dir.resolve()
    if out.is_relative_to(work) or work.is_relative_to(out):
        parser.error('--work-dir and --output-dir must be separate directories')
    sam3 = work / 'sam3'
    for directory in (out, sam3, work / 'scenes'):
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise FileExistsError(f'Choose an empty directory: {directory}')

    from tasks.nuscenes_sam3.python import occ3d_generator as occ, semantic_schema
    from tasks.nuscenes_sam3.python.bevfusion_detection import BEVFusionFrameDetector
    from tasks.nuscenes_sam3.python.occ3d_vla_data import VlaScene, scenes_for

    available = scenes_for(dataset)
    missing = set(args.scenes) - available.keys()
    if missing:
        parser.error(f'Unknown VLA scenes: {sorted(missing)}')
    scenes = [VlaScene(available[name]) for name in sorted(args.scenes)]
    all_frames = [(scene.name, occ._component(sample.token)) for scene in scenes for sample in scene.samples]
    if len({token for _, token in all_frames}) != len(all_frames):
        raise ValueError('VLA frame tokens must be unique across the selected scenes')
    requested = all_frames[args.start_index:args.start_index + args.samples]
    if not requested:
        parser.error('--start-index is outside the selected scenes')
    targets = {token for _, token in requested}
    source_names = {name for name, _ in requested}
    selected = [scene for scene in scenes if occ._component(scene.name) in source_names]
    categories = semantic_schema.categories_from_txt(classes_file)
    names = semantic_schema.taxonomy_from_categories(categories)
    classes = [{'id': cid, 'name': name} for cid, name in names.items()]
    detector = BEVFusionFrameDetector(model_root=args.box_model_root, checkpoint=args.box_checkpoint,
                                     config=args.box_config, device=args.device, backend=args.box_backend,
                                     score_threshold=args.box_score_threshold)
    sam3.mkdir(parents=True, exist_ok=True)
    save_json(sam3 / 'classes.json', classes)
    frame_count = sum(len(scene.samples) for scene in selected)
    print(f'OCC3D_STAGE sam3 {frame_count} fusion frames, {len(targets)} output frames', flush=True)
    _run_sam3(args, selected, targets, categories, names, sam3)
    _preview(args, dataset, selected, targets, classes, grid, work, occ._new_output(out), detector)
    print(f'OCC3D_DONE {out}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
