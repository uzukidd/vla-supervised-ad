"""Select semantically supported boxes and fuse tracked LiDAR points in box coordinates."""
from collections import defaultdict

import numpy as np


_VEHICLES = frozenset(('vehicle', 'car', 'truck', 'bus', 'trailer', 'construction_vehicle'))
_PEDESTRIANS = frozenset(('pedestrian', 'person'))
_BICYCLES = frozenset(('bicycle', 'bike', 'motorcycle'))
_DYNAMIC_NAMES = _VEHICLES | _PEDESTRIANS | _BICYCLES | {'rider'}


def _support_names(box):
    name = box.get('detector_class_name') or box['class_name']
    if name in _VEHICLES:
        return _VEHICLES
    if name in _PEDESTRIANS:
        return _PEDESTRIANS
    if name in _BICYCLES:
        # The saved taxonomy can label the person on a bicycle as rider.
        return _BICYCLES | _PEDESTRIANS | {'rider'}
    return None


def _box_local_points(xyz, box):
    """Return source indices, local points, and the local-to-scene pose."""
    corners = np.asarray(box['corners_scene'], dtype=np.float64)
    center = np.asarray(box['center_scene'], dtype=np.float64)
    # Corners 1, 3, and 4 are the +X, +Y, and +Z neighbors of corner 0.
    axes = (corners[[1, 3, 4]] - corners[0]).T
    sizes = np.linalg.norm(axes, axis=0)
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        return None
    rotation = axes / sizes
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = center

    tolerance = 1e-5  # Absorb rounding from the detector's float32 corners.
    lower = corners.min(axis=0) - tolerance
    upper = corners.max(axis=0) + tolerance
    candidates = np.flatnonzero(((xyz >= lower) & (xyz <= upper)).all(axis=1))
    local = (xyz[candidates] - center) @ rotation
    inside = (np.abs(local) <= sizes / 2 + tolerance).all(axis=1)
    return candidates[inside], local[inside], pose


class ObjectPointClouds:
    """Accumulate aligned semantic LiDAR samples for each track in a scene."""

    def __init__(self, names):
        self._names = {int(cid): name.strip().lower() for cid, name in names.items() if cid}
        self._parts = defaultdict(list)

    def filter(self, boxes, xyz_scene, labels):
        """Return kept boxes and their matched points, with counts for the export report."""
        kept, samples = [], []
        evaluated = rejected = 0
        for box in boxes:
            names = _support_names(box)
            if names is None:
                kept.append(box)
                continue
            evaluated += 1
            crop = _box_local_points(xyz_scene, box)
            if crop is None:
                rejected += 1
                continue
            indices, local, pose = crop
            allowed_ids = [cid for cid, name in self._names.items() if name in names]
            inside_labels = labels[indices]
            matched = np.isin(inside_labels, allowed_ids)
            inside_count = len(indices)
            match_count = int(matched.sum())
            if 2 * match_count <= inside_count:
                rejected += 1
                continue

            box.update(
                object_cloud_pose=pose.tolist(),
                enclosed_point_count=inside_count,
                support_count=match_count,
                semantic_support_fraction=match_count / inside_count,
                point_indices=indices[matched].tolist(),
            )
            kept.append(box)
            samples.append((box, local[matched].astype(np.float32), inside_labels[matched]))
        return kept, samples, {'evaluated_boxes': evaluated, 'kept_boxes': evaluated - rejected,
                               'rejected_boxes': rejected}

    def add(self, samples):
        """Group local samples after the retained boxes receive track IDs."""
        for box, local, labels in samples:
            self._parts[box['track_id']].append((local, labels))

    def occupancy_class_ids(self, surface_class_ids):
        return {cid for cid, name in self._names.items()
                if name in _DYNAMIC_NAMES and cid not in surface_class_ids}

    def items(self):
        for track_id, parts in sorted(self._parts.items()):
            xyz, labels = zip(*parts)
            yield track_id, np.concatenate(xyz), np.concatenate(labels)


def restored_object_frames(frames, templates):
    """Place each fused template at the pose of its retained box in this frame."""
    for frame in frames:
        points, semantics = [], []
        for box in frame['bounding_boxes']:
            pose = box.get('object_cloud_pose')
            template = templates.get(box.get('track_id'))
            if pose is None or template is None:
                continue
            local_xyz, labels = template
            transform = np.asarray(pose, dtype=np.float64)
            points.append(local_xyz @ transform[:3, :3].T + transform[:3, 3])
            semantics.append(labels)
        if points:
            yield np.concatenate(points), np.concatenate(semantics)
        else:
            yield np.empty((0, 3)), np.empty(0, dtype=np.uint8)
