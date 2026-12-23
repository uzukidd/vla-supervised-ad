"""Fuse same-class SAM tracks by shared returns, proximity or oriented BEV overlap."""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from tasks.nuscenes_sam3.python.object_pointclouds import _BICYCLES, _DYNAMIC_NAMES, _PEDESTRIANS, _VEHICLES
from tasks.nuscenes_sam3.python.object_tracking import _hungarian, _iou
from tasks.nuscenes_sam3.python.occ3d_anchor import ANCHORS_LWH, SIGNS, fit_anchor_box
from tasks.nuscenes_sam3.python.occ3d_kinematics import TRACK_DEFAULTS, association_cost
from tasks.nuscenes_sam3.python.occ3d_sam3_video import instances


MIN_POINTS = 12
MIN_SHARED = 8
MIN_OVERLAP = .30
MIN_ANCHOR_BEV_IOU = .35


def _radius(name):
    if name in _PEDESTRIANS:
        return .65
    return 3.5 if name in _VEHICLES else 1.25


def _foreground(xyz, rows, depths, name):
    """Isolate a substantial foreground layer, not a far wall visible through a mask."""
    if len(rows) < MIN_POINTS:
        return np.empty(0, np.intp)
    radius = _radius(name)
    order = np.argsort(depths, kind='stable')
    layers = np.split(order, np.flatnonzero(np.diff(depths[order]) > min(.6, radius / 2)) + 1)
    minimum = max(MIN_POINTS, .12 * max(map(len, layers)))
    for layer in layers:
        if len(layer) < minimum:
            continue
        candidates = rows[layer]
        xy = xyz[candidates, :2]
        center = np.median(xy, axis=0)
        keep = candidates[np.linalg.norm(xy - center, axis=1) <= radius]
        # Reject thin road patches. Do not synthesize points in an empty box.
        if len(keep) >= minimum and np.ptp(np.percentile(xyz[keep, 2], [5, 95])) >= .12:
            return np.sort(keep)
    return np.empty(0, np.intp)


def project_instances(sample, points, slices, direct, folder, classes, *, side_projection, min_depth,
                      semantic_names=None, original_mask=None):
    from tasks.nuscenes_sam3.python.scene_export import project_camera_points

    # All six nuScenes views share the same roof-filtered LIDAR_TOP return indices.
    if slices is None:
        all_rows = np.arange(len(points))
    else:
        from tasks.nuscenes_sam3.python.occ3d_vla_pipeline import _projection_rows
    projections = {}
    fused_votes, foreground_votes = [], []
    dynamic_ids = [cid for cid, name in (semantic_names or {}).items() if name in _DYNAMIC_NAMES]
    for camera in sample.cameras:
        source = all_rows if slices is None else _projection_rows(camera.name, slices, side_projection)
        geometry = {'intrinsic': camera.intrinsic, 'camera_to_global': camera.camera_to_ego}
        indices, pixels, depths = project_camera_points(points[source, :3], geometry, (camera.width, camera.height),
                                                        min_depth=min_depth)
        rows = source[indices]
        projections[camera.name] = rows, pixels, depths
        if semantic_names:
            from tasks.nuscenes_sam3.python.occ3d_sam3_video import fused_camera_mask, video_semantics
            video = video_semantics(folder, sample, camera)
            mask = (fused_camera_mask(original_mask(camera), folder, sample, camera, semantic_names, video=video)
                    if original_mask is not None else video)
            u, v = pixels.T
            labels = mask[v, u]
            fused_votes.append({'point_indices': rows, 'prediction': labels})
            # A second view of the background cannot outvote a tracked foreground hit.
            foreground = np.isin(video[v, u], dynamic_ids)
            if foreground.any():
                foreground_votes.append({'point_indices': rows[foreground], 'prediction': labels[foreground]})
    if fused_votes:
        from tasks.nuscenes_sam3.python.occ3d_sam3_video import overlay_semantics
        from tasks.nuscenes_sam3.python.pointcloud_semantics import fuse_point_labels
        size = max(semantic_names) + 1
        fused = fuse_point_labels(len(points), fused_votes, size)['prediction']
        if foreground_votes:
            foreground = fuse_point_labels(len(points), foreground_votes, size)['prediction']
            fused[foreground != 0] = foreground[foreground != 0]
        if original_mask is None:
            direct[:] = overlay_semantics(direct, fused, semantic_names)
        else:
            direct[:] = fused

    observations = []
    for camera in sample.cameras:
        indices, pixels, depths = projections[camera.name]
        for key, name, score, mask in instances(folder, sample, camera, classes):
            # Avoid assigning the background at the silhouette. Preserve other known classes.
            interior = cv2.erode(mask.view(np.uint8), np.ones((3, 3), np.uint8))
            hit = np.flatnonzero(interior[pixels[:, 1], pixels[:, 0]])
            rows = indices[hit]
            compatible = (direct[rows] == key[1]) | (direct[rows] == 0)
            rows = rows[compatible]
            if name in _DYNAMIC_NAMES:
                rows = _foreground(points, rows, depths[hit[compatible]], name)
            observations.append({'key': key, 'name': name, 'score': score, 'rows': rows,
                                 'timestamp_ns': camera.timestamp_ns})
    return observations


def merge_views(observations, xyz):
    """One cluster per object; never combine competing IDs from the same camera."""
    # Video IDs and semantics apply to every selected class. Only moving-object
    # classes can claim point ownership and leave the static scene cloud.
    valid = [o for o in observations if o['name'] in _DYNAMIC_NAMES and len(o['rows']) >= MIN_POINTS]
    centers = [np.median(xyz[o['rows']], axis=0) for o in valid]
    footprints = {}

    def footprint(index):
        # Fit only ambiguous views, once per frame. The final box is fitted
        # separately on the union of the accepted views' unique returns.
        if index not in footprints:
            view = valid[index]
            box = fit_anchor_box(xyz[view['rows']], view['name'])
            footprints[index] = np.ascontiguousarray(np.asarray(box['corners_scene'])[:4, :2], dtype=np.float32)
        return footprints[index]

    edges = []
    for i, j in combinations(range(len(valid)), 2):
        a, b = valid[i], valid[j]
        if a['name'] != b['name'] or a['key'][0] == b['key'][0]:
            continue
        if abs(a['timestamp_ns'] - b['timestamp_ns']) > 100_000_000:
            continue
        distance = np.linalg.norm(centers[i][:2] - centers[j][:2])
        radius = _radius(a['name'])
        if distance > radius:
            continue
        shared = np.intersect1d(a['rows'], b['rows'], assume_unique=True).size
        overlap = shared / min(len(a['rows']), len(b['rows']))
        if shared >= MIN_SHARED and overlap >= MIN_OVERLAP:
            edges.append((3, overlap, i, j))
        elif abs(centers[i][2] - centers[j][2]) < .35:
            # Rank direct point matches first, close centers second, and
            # rotated anchor overlap last when scanners see different surfaces.
            if distance < min(.25, radius * .30):
                edges.append((2, -distance, i, j))
            elif a['name'] in ANCHORS_LWH:
                iou = _iou(footprint(i), footprint(j))
                if iou >= MIN_ANCHOR_BEV_IOU:
                    edges.append((1, iou, i, j))
    groups = [{i} for i in range(len(valid))]
    for _, _, i, j in sorted(edges, reverse=True):
        a, b = groups[i], groups[j]
        if a is b:
            continue
        merged = a | b
        if len({valid[k]['key'][0] for k in merged}) != len(merged):
            continue
        stamps = [valid[k]['timestamp_ns'] for k in merged]
        if max(stamps) - min(stamps) > 100_000_000:
            continue
        if any(np.linalg.norm(centers[u][:2] - centers[v][:2]) > _radius(valid[i]['name'])
               for u in a for v in b):
            continue
        for k in merged:
            groups[k] = merged
    result = []
    for i, group in enumerate(groups):
        if i != min(group):
            continue
        views = [valid[k] for k in sorted(group)]
        rows = np.unique(np.concatenate([v['rows'] for v in views]))
        result.append({'rows': rows, 'views': views, 'name': views[0]['name'], 'cid': views[0]['key'][1],
                       'score': max(v['score'] for v in views)})
    # Each point has one instance owner, even if cameras or concepts disagree.
    claimed = np.zeros(len(xyz), bool)
    accepted = []
    for group in sorted(result, key=lambda g: (len(g['views']), g['score']), reverse=True):
        rows = group['rows']
        rows = rows[~claimed[rows]]
        if len(rows) < MIN_POINTS:
            continue
        claimed[rows] = True
        group['rows'] = rows
        accepted.append(group)
    return accepted


def _compatible(name, detector):
    return (name == detector or (name in _PEDESTRIANS and detector in _PEDESTRIANS)
            or (name == 'vehicle' and detector in _VEHICLES) or (name == 'bike' and detector in _BICYCLES))


def _observation_box(group, xyz):
    """Bounds for association/display only, never a source of synthesized geometry."""
    cloud = xyz[group['rows']]
    name = group['name']
    if name in ANCHORS_LWH:
        geometry = fit_anchor_box(cloud, name)
    else:
        lo, hi = np.percentile(cloud, [2, 98], axis=0)
        center = (lo + hi) / 2
        half = np.maximum((hi - lo) / 2, .05)
        geometry = {'center_scene': center.tolist(), 'corners_scene': (center + SIGNS * half).tolist()}
    return {'source': 'sam3_lidar', **geometry,
            'score': group['score'], 'class_id': group['cid'], 'class_name': name,
            'detector_class_name': 'pedestrian' if name in _PEDESTRIANS else name}


def associate_boxes(groups, boxes, xyz):
    """Bind each merged observation to at most one real cuboid or a measured point cluster."""
    costs = np.full((len(groups), len(boxes) + len(groups)), 1.)
    support = [np.asarray(b['point_indices']) for b in boxes]
    for i, group in enumerate(groups):
        for j, box in enumerate(boxes):
            if not _compatible(group['name'], box.get('detector_class_name') or box['class_name']):
                continue
            shared = np.intersect1d(group['rows'], support[j], assume_unique=True).size
            ratio = shared / max(1, min(len(group['rows']), len(support[j])))
            if shared >= MIN_SHARED and ratio >= MIN_OVERLAP:
                costs[i, j] = 1 - ratio
    extra = []
    for i, j in enumerate(_hungarian(costs)):
        group = groups[i]
        if j < len(boxes) and costs[i, j] < 1:
            box = boxes[j]
        else:
            box = _observation_box(group, xyz)
            extra.append(box)
        box['camera_keys'] = [v['key'] for v in group['views']]
        group['box'] = box
    return extra


class Sam3IdTracker:
    """Associate actual clusters by video identity and per-class position prediction."""

    def __init__(self, profiles=None):
        self._profiles = profiles or {}
        self._history = []
        self._active = {}

    def update(self, boxes, timestamp_us, frame_index):
        from tasks.nuscenes_sam3.python.object_tracking import MAX_GAP_SECONDS

        self._active = {tid: state for tid, state in self._active.items()
                        if timestamp_us - state[0] <= MAX_GAP_SECONDS * 1e6}
        tids = list(self._active)
        costs = np.ones((len(boxes), len(tids) + len(boxes)))
        for i, box in enumerate(boxes):
            keys = set(box['camera_keys'])
            name = box.get('class_name') or box['detector_class_name']
            profile = self._profiles.get(name, TRACK_DEFAULTS[name])
            for j, tid in enumerate(tids):
                _, previous = self._active[tid]
                track = self._history[tid - 1]
                if track['class_id'] != box['class_id']:
                    continue
                same = bool(keys & previous)
                if not same and {k[0] for k in keys} & {k[0] for k in previous}:
                    continue
                cost = association_cost(track['observations'], timestamp_us, box['center_scene'], name, profile, same)
                if cost is not None:
                    costs[i, j] = cost
        for i, j in enumerate(_hungarian(costs)):
            box = boxes[i]
            if j < len(tids) and costs[i, j] < 1:
                tid = tids[j]
            else:
                tid = len(self._history) + 1
                self._history.append({'track_id': tid, 'class_id': box['class_id'],
                                      'tracking_class': box.get('class_name') or box['detector_class_name'],
                                      'detector_class_name': box['detector_class_name'], 'observations': []})
            box['track_id'] = tid
            keys = set(box['camera_keys'])
            for other, (_, previous) in list(self._active.items()):
                if other != tid:
                    previous.difference_update(keys)
                    if not previous:
                        del self._active[other]
            self._active[tid] = (timestamp_us, keys)
            self._history[tid - 1]['observations'].append({'frame_index': frame_index,
                'lidar_timestamp_us': timestamp_us, 'center_scene': box['center_scene']})

    def tracks(self):
        return self._history


def attach_video_tracks(tracking, observations, groups, classes, folder, sample, *, keep=None):
    """Save owners in original scan order, without extending rigid-template crops."""
    tracking['sam3_instances'] = instance_summary(observations, groups)
    tracking['video_classes'] = classes
    tracking['observed_clusters'] = [g['box'] for g in groups if g['box'].get('source') == 'sam3_lidar']
    point_tracks = tracking['owner'].copy()
    for group in groups:
        rows = group['rows']
        point_tracks[rows[point_tracks[rows] == 0]] = group['box']['track_id']
    if keep is not None:
        original = np.zeros(len(keep), dtype=point_tracks.dtype)
        original[keep] = point_tracks
        point_tracks = original
    np.save(folder / sample.token / 'track_ids.npy', point_tracks, allow_pickle=False)


def instance_summary(observations, groups):
    result = []
    by_key = {v['key']: group['box'] for group in groups for v in group['views']}
    for obs in observations:
        camera, cid, local = obs['key']
        box = by_key.get(obs['key'], {})
        result.append({'camera': camera, 'timestamp_ns': obs['timestamp_ns'], 'class_id': cid,
                       'class_name': obs['name'], 'local_id': local, 'score': obs['score'],
                       'point_count': len(obs['rows']), 'global_id': box.get('track_id'),
                       'center_scene': box.get('center_scene'), 'source': box.get('source', 'camera_only')})
    return result
