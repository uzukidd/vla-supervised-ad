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
from tasks.nuscenes_sam3.python.occ3d_sam3_video import (
    add_tracking_args, run_video, tracking_classes, track_overlay,
    road_classes, selected_tracking_categories,
)
from tasks.nuscenes_sam3.python.occ3d_kinematics import tracking_profiles
from tasks.nuscenes_sam3.python.occ3d_cross_camera import attach_video_tracks, merge_views, project_instances
from tasks.nuscenes_sam3.python.occ3d_modules import VLA_MIN_DEPTH, add_module_args, module_config, validate_min_depth


CAMERA_CHANNELS = {
    'front': 'CAM_FRONT', 'left_front': 'CAM_FRONT_LEFT', 'right_front': 'CAM_FRONT_RIGHT',
    'rear': 'CAM_BACK', 'left_rear': 'CAM_BACK_LEFT', 'right_rear': 'CAM_BACK_RIGHT',
}
CAMERA_LIDAR = {
    'front': 'front', 'rear': 'back',
    'left_front': 'left', 'left_rear': 'left',
    'right_front': 'right', 'right_rear': 'right',
}
SIDE_CAMERA_EXTRA_LIDAR = {
    'left_front': 'front', 'right_front': 'front',
    'left_rear': 'back', 'right_rear': 'back',
}


def _camera_lidars(camera_name, side_projection):
    primary = CAMERA_LIDAR[camera_name]
    if side_projection and camera_name in SIDE_CAMERA_EXTRA_LIDAR:
        return primary, SIDE_CAMERA_EXTRA_LIDAR[camera_name]
    return (primary,)


def _projection_rows(camera_name, lidar_slices, side_projection):
    """Jointly project selected scans, retaining indices into the original merged cloud."""
    import numpy as np

    return np.r_[tuple(lidar_slices[name] for name in _camera_lidars(camera_name, side_projection))]


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--version', choices=('vla',), required=True)
    parser.add_argument('--scenes', nargs='+', required=True)
    parser.add_argument('--samples', type=int, required=True, help='Maximum number of output frames. Fusion uses complete source scenes.')
    parser.add_argument('--start-index', type=int, default=0, help='Offset of the first output frame')
    parser.add_argument('--classes-file', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--box-model-root', type=Path)
    parser.add_argument('--box-checkpoint', type=Path, default=Path('data/checkpoints/bevfusion-det.pth'))
    parser.add_argument('--box-config', type=Path, default=Path('config/convfuser.yaml'))
    parser.add_argument('--box-backend', choices=('auto', 'cuda', 'reference', 'compatible'), default='auto')
    parser.add_argument('--box-score-threshold', type=float, default=.3)
    parser.add_argument('--min-depth', type=float, default=VLA_MIN_DEPTH,
                        help='Minimum camera-axis depth in meters for labels and LiDAR overlays (default: 0.2)')
    add_tracking_args(parser)
    parser.add_argument('--vla-side-projection', action='store_true',
                        help='Also project front/back LiDAR into both front-side/rear-side cameras respectively')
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


def _segment_frame(scene, sample, segmenter, categories, names, directory, save_masks, *, side_projection=False, min_depth=VLA_MIN_DEPTH):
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
        source = _projection_rows(camera.name, lidar_slices, side_projection)
        indices, pixels, _ = project_camera_points(xyz[source], geometry, image.size, min_depth=min_depth)
        rider = RiderMask((image.height, image.width), names)
        mask, _ = segmenter.predict(image, categories, instance_callback=rider)
        mask = rider.apply(mask)
        observations.append({'point_indices': source[indices], 'prediction': mask[pixels[:, 1], pixels[:, 0]]})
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
                _segment_frame(scene, sample, segmenter, categories, names, directory, args.sam3_tracking or token in targets,
                               side_projection=args.vla_side_projection, min_depth=args.min_depth)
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


def _scene_records(scene, detector, names, lookup, sam3, directory, *, video_classes=None, profiles=None, roads=None,
                   side_projection=False, min_depth=VLA_MIN_DEPTH, video_palette=None):
    import numpy as np

    from tasks.nuscenes_sam3.python import occ3d_generator as occ
    from tasks.nuscenes_sam3.python.object_pointclouds import ObjectPointClouds
    from tasks.nuscenes_sam3.python.object_tracking import SceneTracker

    if detector is None:
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import Sam3IdTracker
        tracker = Sam3IdTracker(profiles) if video_classes else None
    else:
        tracker = SceneTracker(profiles)
    filterer = ObjectPointClouds(names)
    records = []
    directory.mkdir()
    for index, sample in enumerate(scene.samples):
        token = occ._component(sample.token)
        points, origins, slices = scene.load_lidar(sample, with_slices=True)
        direct = np.load(sam3 / token / 'labels.npy', allow_pickle=False)
        if direct.shape != (len(points),) or direct.dtype != np.uint8:
            raise ValueError(f'SAM3 labels do not align with the VLA returns for {token}')
        candidates = []
        if detector is not None:
            report = _detect_frame(scene, sample, points, detector, names, directory)
            save_json(directory / f'{token}_boxes.json', report)
            candidates = report['boxes']
            print(f'OCC3D_BEVFUSION {scene.name} {token} {len(candidates)} boxes', flush=True)
        xyz = occ._apply(points[:, :3], sample.ego_to_scene).astype(np.float32)
        timestamp = sample.timestamp_ns // 1_000
        groups = []
        if video_classes:
            def original_mask(camera):
                from PIL import Image
                with Image.open(sam3 / token / f'{CAMERA_CHANNELS[camera.name]}_class_ids.png') as im:
                    return np.asarray(im)

            observations = project_instances(sample, points, slices, direct, sam3, video_classes,
                                             side_projection=side_projection, min_depth=min_depth,
                                             semantic_names=names, original_mask=original_mask)
            groups = merge_views(observations, xyz)
        tracking = occ._track_frame_points(xyz, direct, candidates, names, lookup,
                                           filterer, tracker, timestamp, index, video_groups=groups)
        if video_classes:
            attach_video_tracks(tracking, observations, groups, video_classes, sam3, sample)
            tracking['video_palette'] = video_palette
            # Store exclusive end rows and calibrated origins, not an extra Nx3 array per frame.
            tracking['lidar_scans_scene'] = [
                (part.stop, occ._apply(origins[part.start], sample.ego_to_scene))
                for part in slices.values() if part.start < part.stop]
        if roads:
            tracking['road_views'] = project_instances(sample, points, slices, direct, sam3, roads,
                                                       side_projection=side_projection, min_depth=min_depth)
        records.append({'token': token, 'timestamp_us': timestamp, 'sample': sample, 'xyz': xyz,
                        'ego_to_global': sample.ego_to_scene, 'scene_to_ego': np.linalg.inv(sample.ego_to_scene),
                        'surface_ids': [], **tracking})
    return records, tracker.tracks() if tracker is not None else []


def _preview_cameras(dataset, scene, record, names, lookup, sam3, out, refine, xyz_ego, point_labels, lidar_slices,
                     *, side_projection=False, min_depth=VLA_MIN_DEPTH):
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
        if record.get('video_palette') is not None:
            from tasks.nuscenes_sam3.python.occ3d_sam3_video import load_fused_mask
            mask = load_fused_mask(sam3, sample, camera)
        else:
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
        source = _projection_rows(camera.name, lidar_slices, side_projection)
        views.append({'channel': channel, 'src': path.as_posix(), 'overlay_src': overlay_path.as_posix(),
                      'points_src': occ._write_camera_points(
                          out, path, xyz_ego[source], point_labels[source], camera.camera_to_ego,
                          camera.intrinsic, (width, height), image.size, min_depth=min_depth,
                          source_palette=record.get('video_palette'))})
        if record.get('video_classes'):
            linked = {(o['camera'], o['class_id'], o['local_id']): o['global_id'] for o in record['sam3_instances']}
            track_path = path.with_name(f'{path.stem}_tracks.jpg')
            track_overlay(image, sam3, sample, camera, record['video_classes'], linked).save(out / track_path, quality=92)
            views[-1]['tracks_src'] = track_path.as_posix()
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


def _write_frame(dataset, scene, record, scene_cloud, templates, names, lookup, sam3, out, viewer, grid, args, voted=None, *, legacy_occupancy_vote=False, road_layer=None):
    import numpy as np

    from tasks.nuscenes_sam3.python import occ3d_generator as occ
    from tasks.nuscenes_sam3.python.occ3d_voxels import visibility

    started = perf_counter()
    token, sample = record['token'], record['sample']
    raw_points, origins, lidar_slices = scene.load_lidar(sample, with_slices=True)
    if 'sample_indices' in record:
        origins = origins[record['sample_indices']]
    xyz_ego = occ._apply(record['xyz'], record['scene_to_ego'])
    cameras, views, camera_metadata = _preview_cameras(
        dataset, scene, record, names, lookup, sam3, out, args.refine, raw_points[:, :3],
        record.get('point_semantics', record['current_labels']), lidar_slices, side_projection=args.vla_side_projection, min_depth=args.min_depth)
    lower, upper, resolution = (grid[key] for key in ('lower', 'upper', 'resolution'))
    voted_free = None if voted is None else voted.in_frame(grid, record['scene_to_ego'])
    semantics, occupied, voted_free = occ._voxelize_frame(
        scene_cloud, record, templates, lower, upper, resolution, voted_free=voted_free)
    origin = sample.lidars[0].lidar_to_ego[:3, 3]
    inputs = (semantics, occupied, xyz_ego, origin, cameras, lower, resolution)
    options = {'occlusion': not args.no_occlusion, 'include_occupied_mask': True,
               'exclude_ego_roof': False, 'lidar_origins': origins, 'voted_free': voted_free,
               'full_frame_returns': occ._vote_returns(record, raw_points[:, :3], legacy_occupancy_vote)}
    labels = visibility(*inputs, **options, refine=args.refine)
    folder = out / 'frames' / token
    folder.mkdir()
    lidar_preview = occ._write_lidar_layer(folder, raw_points[:, :3], record.get('point_semantics', record['current_labels']))
    archive = folder / 'labels.npz'
    np.savez_compressed(archive, **{key: labels[key] for key in ('semantics', 'mask_lidar', 'mask_camera')})
    picture = {**occ._packed(labels), 'current': occ._current_frame_preview(
        raw_points[:, :3], record['current_labels'], origin, cameras, grid)}
    if args.refine:
        picture['before'] = occ._packed(visibility(*inputs, **options))
    source_fields = occ._source_preview(record, viewer, folder, names, lookup, picture)
    if road_layer is not None:
        source_fields.update(road_layer.write_frame(record, grid, labels, picture, folder))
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
            **occ._motion_fields(record), **source_fields,
            **({'sam3_instances': record['sam3_instances']} if 'sam3_instances' in record else {}),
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
                            'knn': args.knn, 'refine': args.refine, 'class_map': {},
                            'vla_side_projection': args.vla_side_projection, 'min_depth': args.min_depth, **modules},
                'semantic_projection_camera_to_lidar': (
                    {name: _camera_lidars(name, True) for name in CAMERA_CHANNELS}
                    if args.vla_side_projection else dict(CAMERA_LIDAR)),
                'ego_roof_filter': {'enabled': False}, 'label_type': 'pseudo_labels', 'scene_reports': {},
                'scene_fusion': (occ.SCENE_FUSION if modules['dynamic_densification']
                                 else occ.SCENE_FUSION_CURRENT_DYNAMIC)}
    names, lookup = occ._taxonomy({'classes': classes}, {})
    video_classes = tracking_classes(args.sam3_track_classes, names) if args.sam3_tracking else None
    roads = road_classes(args.road_classes, names) if args.road_instances else {}
    if roads:
        manifest['options'].update(road_instances=True, road_classes=list(roads.values()))
    profiles = args.sam3_track_profiles if video_classes else None
    video_palette = None
    if video_classes:
        manifest['options'].update(sam3_tracking=True, sam3_track_classes=list(video_classes.values()),
                                   sam3_prompt_source='selected_semantic_categories', sam3_track_profiles=profiles)
        from tasks.nuscenes_sam3.python.semantic_schema import palette_for, load_colors
        video_palette = palette_for({c['id']: c['name'] for c in classes}, load_colors(args.classes_file.resolve()))
    save_json(out / 'manifest.json', manifest)
    viewer = {'grid': grid, 'classes': list(occ.CLASSES), 'colors': list(occ.OCC3D_COLORS), 'frames': [], 'tracks_by_scene': {}}
    for scene in selected:
        # Complete source scenes supply points for the joint vote and observations for tracking.
        began = perf_counter()
        stage = 'bevfusion' if detector is not None else ('sam3_association' if video_classes or roads else 'prepare_points')
        print(f'OCC3D_STAGE {stage} {len(scene.samples)} frames in {scene.name}', flush=True)
        records, tracks = _scene_records(scene, detector, names, lookup, work / 'sam3', scene_root / scene.name,
                                        video_classes=video_classes, profiles=profiles, side_projection=args.vla_side_projection,
                                        min_depth=args.min_depth, video_palette=video_palette, roads=roads)
        if modules['motion_smoothing']:
            from tasks.nuscenes_sam3.python.occ3d_motion import smooth_tracks
            smooth_tracks(records, tracks, profiles)
        road_layer = None
        if roads:
            from tasks.nuscenes_sam3.python.occ3d_roads import RoadLayer
            road_layer = RoadLayer(records, roads, lookup)
        read_and_tracking_seconds = perf_counter() - began
        output_records = [record for record in records if record['token'] in targets]
        for record in output_records:
            record['current_labels'] = record['labels'].copy()
            if video_classes:
                occ._capture_source(record, occ._apply(record['xyz'], record['scene_to_ego']), names, grid)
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
                                                   work / 'sam3', out, viewer, grid, args, voted=voted,
                                                    legacy_occupancy_vote=modules['legacy_occupancy_vote'],
                                                    road_layer=road_layer))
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
    if args.motion_smoothing and args.disable_bevfusion and not args.sam3_tracking:
        parser.error('KF/EKF + RTS 需要开启 BEVFusion 或 SAM 3 跟踪')
    if not args.disable_bevfusion and args.box_model_root is None:
        parser.error('--box-model-root is required unless --disable-bevfusion is set')
    if not args.disable_bevfusion and not 0 <= args.box_score_threshold <= 1:
        parser.error('--box-score-threshold must be in [0,1]')
    if args.refine and args.no_occlusion:
        parser.error('--refine requires occlusion')
    try:
        grid = grid_config(args.grid_lower, args.grid_upper, args.voxel_size)
        module_config(vars(args))
        args.min_depth = validate_min_depth(args.min_depth)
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
    from tasks.nuscenes_sam3.python.occ3d_modules import build_detector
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
    if (args.sam3_tracking or args.road_instances) and args.device != 'cuda':
        parser.error('SAM 3 跨帧跟踪需要 CUDA')
    try:
        roads = road_classes(args.road_classes, names) if args.road_instances else {}
        video_classes = tracking_classes(args.sam3_track_classes, names) if args.sam3_tracking else None
        if video_classes:
            args.sam3_track_profiles = tracking_profiles(video_classes, args.sam3_track_profiles)
    except ValueError as error:
        parser.error(str(error))
    classes = [{'id': cid, 'name': name} for cid, name in names.items()]
    detector = build_detector(args)
    sam3.mkdir(parents=True, exist_ok=True)
    save_json(sam3 / 'classes.json', classes)
    frame_count = sum(len(scene.samples) for scene in selected)
    print(f'OCC3D_STAGE sam3 {frame_count} fusion frames, {len(targets)} output frames', flush=True)
    _run_sam3(args, selected, targets, categories, names, sam3)
    selected_classes = {**(video_classes or {}), **roads}
    if selected_classes:
        video_categories = selected_tracking_categories(categories, selected_classes)
        count = sum(len(c.prompts) for c in video_categories)
        print(f'OCC3D_STAGE sam3_tracking {frame_count} frames, {count} selected-class prompts', flush=True)
        run_video(selected, selected_classes, sam3, categories=video_categories,
                  instance_only=selected_classes.keys() - (video_classes or {}).keys())
    _preview(args, dataset, selected, targets, classes, grid, work, occ._new_output(out), detector)
    print(f'OCC3D_DONE {out}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
