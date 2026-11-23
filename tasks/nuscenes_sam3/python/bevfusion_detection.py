"""Frame-local BEVFusion detector boxes in the saved scene viewer's schema."""
from __future__ import annotations

from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
import threading

import numpy as np


_IMPORT_LOCK = threading.RLock()
_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
          (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_ALIASES = {
    'car': ('vehicle', 'car'),
    'truck': ('vehicle', 'car'),
    'bus': ('vehicle', 'car'),
    'trailer': ('vehicle', 'car'),
    'construction_vehicle': ('vehicle', 'car'),
    'pedestrian': ('pedestrian', 'person'),
    'bicycle': ('bike', 'bicycle'),
    'motorcycle': ('bike', 'motorcycle'),
    'barrier': (),
    'traffic_cone': (),
}


def _rigid(value, name):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f'{name} must be a finite 4x4 rigid transform')
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5, rtol=0)):
        raise ValueError(f'{name} must be a proper rigid transform')
    return matrix


@contextmanager
def _package_scope(root):
    """Temporarily expose this checkout, rejecting another loaded bevfusion."""
    package_root = root / 'bevfusion'
    with _IMPORT_LOCK:
        for name, module in tuple(sys.modules.items()):
            if name != 'bevfusion' and not name.startswith('bevfusion.'):
                continue
            origin = getattr(module, '__file__', None)
            if origin is None or not Path(origin).resolve().is_relative_to(package_root):
                raise ImportError(
                    f'{name} is already imported from {origin!r}; requested BEVFusion '
                    f'checkout is {root}. Use a fresh process with this checkout; '
                    'the adapter will not replace an imported bevfusion package.')
        entry = str(root)
        sys.path.insert(0, entry)
        try:
            importlib.invalidate_caches()
            yield
        finally:
            # Remove only our insertion, retaining any pre-existing path entry.
            for index, value in enumerate(sys.path):
                if value is entry:
                    del sys.path[index]
                    break


class BEVFusionFrameDetector:
    """Reuse one actual BEVFusionDet model across synchronized saved frames.

    ``points`` in :meth:`detect` is the raw nuScenes Nx5 XYZ/intensity/ring
    array. This current-frame adapter replaces ring with zero time lag. Camera
    records contain camera, image_path, intrinsic and camera_to_global. Original
    images/K are passed to the package, which owns resizing/cropping/normalizing.
    Model imports and checkpoint loading occur only on the first detect call.
    """

    def __init__(self, model_root, checkpoint, config=None, device='cuda',
                 score_threshold=0.3, backend='auto'):
        self.model_root = Path(model_root).expanduser().resolve(strict=True)
        if not (self.model_root / 'bevfusion' / 'det.py').is_file():
            raise ValueError(f'BEVFusion checkout lacks bevfusion/det.py: {self.model_root}')
        self.checkpoint = self._file(checkpoint)
        self.config = self._file('config/convfuser.yaml' if config is None else config)
        if (isinstance(score_threshold, bool)
                or not isinstance(score_threshold, (int, float))
                or not 0 <= score_threshold <= 1):
            raise ValueError('score_threshold must be in [0,1]')
        if backend not in ('auto', 'cuda', 'reference', 'compatible'):
            raise ValueError('backend must be auto, cuda, reference or compatible')
        self.device = str(device)
        self.score_threshold = float(score_threshold)
        self.backend = backend
        self._model = None
        self._torch = None
        self._sample_io = None
        self._corners = None

    def _file(self, value):
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.model_root / path
        path = path.resolve(strict=True)
        if not path.is_file():
            raise ValueError(f'Expected a file: {path}')
        return path

    def _load(self):
        if self._model is not None:
            return
        with _package_scope(self.model_root):
            torch = importlib.import_module('torch')
            detector = importlib.import_module('bevfusion.det').BEVFusionDet
            sample_io = importlib.import_module('bevfusion.sample_io')
            corners = importlib.import_module('bevfusion.detection_visualization').boxes_to_corners
            operator_options = ({'backend': 'reference', 'lidar_backend': 'compatible', 'pool_backend': 'compatible'}
                                if self.backend == 'compatible' else {'backend': self.backend})
            model = detector.from_pretrained(
                str(self.checkpoint), device=self.device,
                config=str(self.config), **operator_options)
            model.eval()
        self._torch, self._sample_io, self._corners = torch, sample_io, corners
        self._model = model

    def detect(self, points, cameras, lidar_to_global, lidar_to_scene, names,
               surface_class_ids=()):
        """Return JSON-compatible ``{'metadata': ..., 'boxes': [...]}``.

        IDs are frame-local and one-based. Unmapped detector categories and
        configured surface classes are skipped without changing the taxonomy.
        No LiDAR point support or cross-frame identity is inferred.
        """
        points = np.asarray(points)
        if (points.ndim != 2 or points.shape[1] != 5 or points.dtype.kind not in 'fiu'
                or not np.isfinite(points).all()):
            raise ValueError('points must be finite raw nuScenes Nx5 XYZ/intensity/ring')
        lidar_to_global = _rigid(lidar_to_global, 'lidar_to_global')
        lidar_to_scene = _rigid(lidar_to_scene, 'lidar_to_scene')
        names = {int(key): str(value) for key, value in names.items()}
        normalized = {name.strip().lower(): cid for cid, name in names.items() if cid > 0}
        if len(normalized) != sum(cid > 0 for cid in names):
            raise ValueError('Semantic names must be distinct after case normalization')
        surface_ids = set()
        for cid in surface_class_ids:
            if isinstance(cid, bool) or not isinstance(cid, (int, np.integer)) or int(cid) not in names or cid == 0:
                raise ValueError('surface_class_ids must refer to nonzero IDs in names')
            surface_ids.add(int(cid))
        if isinstance(cameras, dict):
            records = list(cameras.values())
        else:
            records = list(cameras)
        by_camera = {}
        for record in records:
            key = record['camera']
            if key in by_camera:
                raise ValueError(f'Duplicate camera record: {key}')
            by_camera[key] = record

        self._load()
        torch = self._torch
        order = list(self._sample_io.DEFAULT_CAMERA_NAMES)
        if set(by_camera) != set(order):
            raise ValueError(f'Exactly the six BEVFusion cameras are required: {order}')
        ordered = [by_camera[name] for name in order]
        intrinsics, extrinsics = [], []
        global_to_lidar = np.linalg.inv(lidar_to_global)
        for record in ordered:
            intrinsic = np.asarray(record['intrinsic'], dtype=np.float64)
            if (intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all()
                    or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0
                    or not np.allclose(intrinsic[2], [0, 0, 1], atol=1e-7, rtol=0)
                    or abs(np.linalg.det(intrinsic)) < 1e-12):
                raise ValueError(f'Invalid original-image intrinsic for {record["camera"]}')
            intrinsics.append(intrinsic)
            extrinsics.append(global_to_lidar @ _rigid(record['camera_to_global'], 'camera_to_global'))
        image_paths = [str(Path(record['image_path']).expanduser().resolve(strict=True)) for record in ordered]
        images = self._sample_io.read_pngs(image_paths)
        raw_points = np.array(points, dtype=np.float32, copy=True)
        raw_points[:, 4] = 0.0
        if not np.isfinite(raw_points).all():
            raise ValueError('points must remain finite when converted to float32')
        # uint8 inputs let the package create the exact image augmentation matrix.
        with torch.inference_mode():
            prediction = self._model(
                images, torch.from_numpy(raw_points),
                camera_intrinsics=torch.as_tensor(np.stack(intrinsics), dtype=torch.float32),
                camera2lidar=torch.as_tensor(np.stack(extrinsics), dtype=torch.float32),
                score_threshold=self.score_threshold)
        raw_boxes = prediction['boxes_3d'].detach().float().cpu()
        scores = prediction['scores'].detach().float().cpu().numpy()
        labels = prediction['labels'].detach().cpu().numpy()
        if (raw_boxes.ndim != 2 or raw_boxes.shape[1] != 9
                or scores.shape != (len(raw_boxes),) or labels.shape != (len(raw_boxes),)):
            raise ValueError('BEVFusion returned incompatible boxes_3d/scores/labels shapes')
        detector_classes = list(self._model.classes)
        boxes, unmapped, excluded = [], {}, 0
        invalid, below_threshold = 0, 0
        for box_tensor, score, label in zip(raw_boxes, scores, labels):
            canonical = box_tensor.numpy().astype(np.float64)
            if (not np.isfinite(canonical).all() or not np.isfinite(score)
                    or np.any(canonical[3:6] <= 0) or not 0 <= float(score) <= 1
                    or int(label) != label or not 0 <= int(label) < len(detector_classes)):
                invalid += 1
                continue
            if float(score) < self.score_threshold:
                below_threshold += 1
                continue
            detector_name = detector_classes[int(label)]
            candidates = (detector_name, *_ALIASES.get(detector_name, ()))
            cid = next((normalized[name] for name in candidates if name in normalized), None)
            if cid is None:
                unmapped[detector_name] = unmapped.get(detector_name, 0) + 1
                continue
            if cid in surface_ids:
                excluded += 1
                continue
            # The package uses clockwise LiDAR yaw. Use its authoritative helper,
            # then reorder its 000,001,011,010,100,101,111,110 convention.
            corners_lidar = self._corners(box_tensor[None])[0].numpy()[[0, 4, 7, 3, 1, 5, 6, 2]]
            corners_scene = corners_lidar @ lidar_to_scene[:3, :3].T + lidar_to_scene[:3, 3]
            center_lidar = canonical[:3].copy()
            center_lidar[2] += canonical[5] / 2
            center_scene = lidar_to_scene[:3, :3] @ center_lidar + lidar_to_scene[:3, 3]
            heading = lidar_to_scene[:3, :3] @ np.array([np.cos(canonical[6]), -np.sin(canonical[6]), 0.])
            velocity_scene = lidar_to_scene[:3, :3] @ np.array([*canonical[7:9], 0.])
            identifier = len(boxes) + 1
            boxes.append({
                'global_instance_id': identifier, 'instance_id': identifier,
                'camera_instance_id': identifier, 'camera': 'bevfusion',
                'class_id': cid, 'class_name': names[cid], 'score': float(score),
                'detector_class_id': int(label), 'detector_class_name': detector_name,
                'source': 'bevfusion_detection', 'uses_gt': False,
                'geometry_type': 'cuboid', 'footprint_geometry_type': 'rectangle',
                'box_lidar': canonical.tolist(), 'box_format': 'x,y,z_bottom,size_x,size_y,size_z,yaw,vx,vy',
                'center_scene': center_scene.tolist(), 'center_lidar': center_lidar.tolist(),
                'corners_scene': corners_scene.tolist(), 'corners_lidar': corners_lidar.tolist(),
                'footprint_corners_scene': corners_scene[:4].tolist(),
                'corners_xy': corners_scene[:4, :2].tolist(), 'center_xy': center_scene[:2].tolist(),
                'edges': [list(edge) for edge in _EDGES],
                'length_m': float(canonical[3]), 'width_m': float(canonical[4]),
                'height_m': float(canonical[5]), 'area_m2': float(canonical[3] * canonical[4]),
                'volume_m3': float(np.prod(canonical[3:6])),
                'yaw_rad': float(np.arctan2(heading[1], heading[0])),
                'yaw_lidar_rad': float(canonical[6]), 'velocity_scene_m_s': velocity_scene.tolist(),
                'z_min_m': float(corners_scene[:, 2].min()), 'z_max_m': float(corners_scene[:, 2].max()),
                'point_indices': [], 'support_count': 0,
                'source_cameras': order.copy(), 'member_instance_ids': [identifier],
                'member_count': 1, 'merged': False,
            })
        return {'metadata': {
            'source': 'bevfusion_detection', 'detector': 'bevfusion.det.BEVFusionDet',
            'uses_gt': False, 'model_root': str(self.model_root),
            'checkpoint': str(self.checkpoint), 'config': str(self.config),
            'device': self.device, 'backend': self.backend, 'score_threshold': self.score_threshold,
            'coordinate_frame': 'scene', 'prediction_coordinate_frame': 'reference LiDAR sensor',
            'lidar_to_global': lidar_to_global.tolist(), 'lidar_to_scene': lidar_to_scene.tolist(),
            'camera_order': order, 'image_paths': image_paths,
            'camera_calibration': 'original-image K; inverse(lidar_to_global) @ camera_to_global',
            'image_preprocessing': 'package sample_io.read_pngs raw RGB; model preprocess_images resize/crop/normalize',
            'image_size_hw': list(self._model.config['image_size']),
            'point_format': 'raw XYZ/intensity/ring; ring replaced by zero time lag seconds',
            'input_point_count': len(points), 'detector_classes': detector_classes,
            'rule': 'learned BEVFusion cuboids; full eight-corner rigid transform to scene',
            'height_rule': 'predicted size_z; decoded z is LiDAR bottom center',
            'yaw_convention': 'box_lidar yaw is package clockwise; yaw_rad is scene projected heading atan2',
            'corner_order': 'lower0..3 counterclockwise in LiDAR XY, upper4..7 aligned;12 edges',
            'instance_scope': 'frame-local detector IDs; no cross-frame tracking',
            'point_support': 'not assigned; point_indices empty and support_count zero',
            'input_instances': len(raw_boxes), 'eligible_instances': len(boxes), 'cuboids': len(boxes),
            'empty': 0, 'degenerate': 0, 'invalid_count': invalid,
            'below_threshold_count': below_threshold, 'unmapped_count': sum(unmapped.values()),
            'unmapped_detector_classes': unmapped,
            'excluded_surface_class_ids': sorted(surface_ids), 'excluded_surface_instances': excluded,
            'limitations': 'Single current LiDAR scan with zero time lag; no sweeps or GT. '
                           'Only detector categories defined by the current semantic taxonomy are retained. '
                           'Scene corners retain roll/pitch; height_m is the predicted local box dimension.',
        }, 'boxes': boxes}


# Compatibility name for callers that describe the input as saved frames.
SavedFrameDetector = BEVFusionFrameDetector
