"""Offline SAM 3 sessions for VLA and nuScenes. One local ID space per scene/camera/concept."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shared.python.runtime import ROOT
from tasks.nuscenes_sam3.python.object_pointclouds import _DYNAMIC_NAMES


DEFAULT_TRACK_CLASSES = 'pedestrian'
# The video API resets the session's object IDs on each new text prompt.
CONCEPTS = {'pedestrian': 'person', 'person': 'person', 'vehicle': 'vehicle',
            'bike': 'bicycle', 'rider': 'person riding a bike'}


def add_tracking_args(parser):
    parser.add_argument('--road-instances', action='store_true', help='Track static surface instances on occupied voxels')
    parser.add_argument('--road-classes', default='driveable_surface', help='Comma-separated surface class names')
    parser.add_argument('--sam3-tracking', action='store_true', help='Run SAM 3 video and multi-camera LiDAR association')
    parser.add_argument('--sam3-track-profiles', type=json.loads, default={},
                        help='JSON per 3D class: max_distance_m per 0.5 s and model (single_integrator/bicycle)')
    parser.add_argument('--sam3-track-classes', default=DEFAULT_TRACK_CLASSES,
                        help='Comma-separated semantic class names to track; each class reuses its configured prompts (default: pedestrian)')


@dataclass(frozen=True)
class NuVideoCamera:
    name: str
    path: Path
    width: int
    height: int
    timestamp_ns: int
    intrinsic: np.ndarray
    camera_to_ego: np.ndarray


@dataclass(frozen=True)
class NuVideoSample:
    token: str
    cameras: tuple[NuVideoCamera, ...]


class NuVideoScene:
    """Present raw keyframes in time order, with each camera pose in the LiDAR-time ego frame."""
    def __init__(self, dataset, manifest):
        from tasks.flat_ground.python.geometry import pose_matrix
        from tasks.nuscenes_sam3.python.occ3d_generator import _component, _contained

        self.name = manifest['scene']
        self.samples = []
        for row in sorted(manifest['frames'], key=lambda r: int(r['lidar_timestamp'])):
            token = _component(row['sample_token'])
            scan = dataset.tables['sample_data'][row['lidar_token']]
            global_to_ego = np.linalg.inv(pose_matrix(dataset.tables['ego_pose'][scan['ego_pose_token']]))
            cameras = []
            for camera in dataset.cameras(token):
                channel = camera['camera']
                raw = dataset.channels[token][channel]
                cameras.append(NuVideoCamera(channel, _contained(dataset.root, raw['filename']),
                                             int(raw['width']), int(raw['height']), int(camera['timestamp']) * 1000,
                                             camera['intrinsic'], global_to_ego @ camera['camera_to_global']))
            self.samples.append(NuVideoSample(token, tuple(cameras)))
        if not self.samples:
            raise ValueError(f'No camera keyframes for {self.name}')

    @staticmethod
    def load_camera(camera):
        with Image.open(camera.path) as image:
            if image.size != (camera.width, camera.height):
                raise ValueError(f'Camera size differs from nuScenes metadata: {camera.path}')
            return np.asarray(image.convert('RGB'))


def tracking_classes(value, names):
    if not isinstance(value, str):
        raise ValueError('跟踪类别需要用英文逗号分隔')
    requested = [item.strip().lower() for item in value.split(',')]
    ids = {name.lower(): cid for cid, name in names.items() if cid}
    if len(requested) != len(set(requested)):
        raise ValueError('跟踪类别不能重复')
    for name in requested:
        if name not in ids:
            raise ValueError(f'请选择类别列表中已有的语义类别：{name!r}')
    return {ids[name]: name for name in requested}


def road_classes(value, names):
    selected = tracking_classes(value, names)
    if _DYNAMIC_NAMES.intersection(selected.values()):
        raise ValueError('道路表面实例只能选择静态语义类别')
    return selected


def selected_tracking_categories(categories, classes):
    """Use exactly the semantic prompts of the selected class IDs, preserving config order."""
    selected = [category for category in categories if category.id in classes]
    if {category.id: category.name.lower() for category in selected} != classes:
        raise ValueError('跟踪类别与语义类别定义不一致')
    return selected


def _camera_cache(folder, sample, camera, cid):
    return folder / sample.token / f'video_{camera.name}_{cid}.npz'


def _track_sequence(predictor, images, concept):
    """Yield one result per input, including frames with no visible objects."""
    session = predictor.handle_request(dict(type='start_session', resource_path=images,
                                             offload_video_to_cpu=True))['session_id']
    try:
        first = predictor.handle_request(dict(type='add_prompt', session_id=session, frame_index=0, text=concept))
        if len(images) == 1:
            yield 0, first['outputs']
            return
        seen = set()
        for item in predictor.handle_stream_request(dict(type='propagate_in_video', session_id=session,
                                                         propagation_direction='forward', start_frame_index=0)):
            i = int(item['frame_index'])
            if i in seen or not 0 <= i < len(images):
                raise ValueError(f'Invalid SAM 3 video frame index: {i}')
            seen.add(i)
            yield i, item['outputs']
        if len(seen) != len(images):
            raise RuntimeError(f'SAM 3 returned {len(seen)} of {len(images)} frames')
    finally:
        predictor.handle_request(dict(type='close_session', session_id=session))


def _prompt_masks(predictor, images, concept):
    with closing(_track_sequence(predictor, images, concept)) as stream:
        for i, output in stream:
            masks = np.asarray(output['out_binary_masks'], dtype=bool)
            ids = np.asarray(output['out_obj_ids'], dtype=np.int64)
            scores = np.asarray(output['out_probs'], dtype=np.float32)
            w, h = images[i].size
            if (ids.ndim != 1 or len(np.unique(ids)) != len(ids) or scores.shape != ids.shape or
                    not np.isfinite(scores).all() or masks.shape != (len(ids), h, w)):
                raise ValueError(f'Invalid SAM 3 video result for {concept!r} at frame {i}')
            yield i, ids, scores, np.packbits(masks, axis=2)


def _merge_tracks(candidates, index, score, mask, prompt):
    # Different prompts have independent ID spaces. Keep the first prompt's ID
    # when two sessions see the same object, even if their score ordering changes.
    for other in candidates:
        if prompt in other[3]:
            continue
        intersection = np.count_nonzero(other[2] & mask)
        if intersection and 2 * intersection >= np.count_nonzero(other[2] | mask):
            other[1] = max(other[1], score)
            other[2] |= mask
            other[3].add(prompt)
            return
    candidates.append([index, score, mask, {prompt}])


def _semantic_path(folder, sample, camera):
    return folder / sample.token / f'video_{camera.name}_class_ids.png'


def video_semantics(folder, sample, camera):
    with Image.open(_semantic_path(folder, sample, camera)) as image:
        if image.size != (camera.width, camera.height) or image.mode != 'L':
            raise ValueError(f'Invalid video semantics for {sample.token}/{camera.name}')
        return np.asarray(image)


def overlay_semantics(original, video, names):
    """Keep single-frame labels outside video masks and protect foreground from static masks."""
    if original.shape != video.shape:
        raise ValueError('Video and single-frame labels must have matching dimensions')
    dynamic = np.zeros(256, bool)
    for cid, name in names.items():
        dynamic[cid] = name.lower() in _DYNAMIC_NAMES
    replace = (video != 0) & (dynamic[video] | ~dynamic[original])
    return np.where(replace, video, original)


def fused_camera_mask(original, folder, sample, camera, names, *, video=None):
    if video is None:
        video = video_semantics(folder, sample, camera)
    merged = overlay_semantics(original, video, names)
    Image.fromarray(merged).save(folder / sample.token / f'fused_{camera.name}_class_ids.png')
    return merged


def load_fused_mask(folder, sample, camera):
    with Image.open(folder / sample.token / f'fused_{camera.name}_class_ids.png') as image:
        if image.size != (camera.width, camera.height) or image.mode != 'L':
            raise ValueError(f'Invalid fused mask for {sample.token}/{camera.name}')
        return np.asarray(image)


def _combine_prompts(cache, i, sample, camera, categories, classes, folder, instance_only=()):
    # Reduce one frame at a time so adding prompts does not retain all full-size masks in RAM.
    h, w = camera.height, camera.width
    labels = np.zeros((h, w), np.uint8)
    best = np.full((h, w), -np.inf, np.float32)
    pending = {}
    for category in categories:
        cid = category.id
        tracks = []
        dynamic = category.name.lower() in _DYNAMIC_NAMES
        for p in range(len(category.prompts)):
            with np.load(cache / f'{cid}_{p}_{i}.npz', allow_pickle=False) as result:
                for local, score, bits in zip(result['ids'], result['scores'], result['bits'], strict=True):
                    mask = np.unpackbits(bits, axis=1, count=w).view(bool)
                    if not mask.any():
                        continue
                    # Prefer foreground. Within a group higher confidence wins, then config order.
                    rank = float(score) + (2. if dynamic else 0.)
                    # A roads-only prompt must never override the semantic or object tracking pass.
                    if cid not in instance_only:
                        update = mask & (rank > best)
                        labels[update] = cid
                        best[update] = rank
                    if cid in classes:
                        index = int(local) * len(category.prompts) + p
                        _merge_tracks(tracks, index, score, mask, p)
        if cid in classes:
            pending[cid] = [(local, score, np.packbits(mask, axis=1)) for local, score, mask, _ in tracks]
    for cid, tracks in pending.items():
        selected = np.packbits(labels == cid, axis=1)
        ids, scores, masks = [], [], []
        for local, score, bits in tracks:
            if cid not in instance_only:
                bits &= selected
            if bits.any():
                ids.append(local)
                scores.append(score)
                masks.append(bits)
        np.savez_compressed(_camera_cache(folder, sample, camera, cid), ids=np.asarray(ids, np.int64),
                            scores=np.asarray(scores, np.float32),
                            bits=np.asarray(masks, np.uint8).reshape(-1, h, (w + 7) // 8))
    Image.fromarray(labels).save(_semantic_path(folder, sample, camera))


def track_camera(predictor, scene, camera_name, classes, folder, *, categories=None, instance_only=()):
    cameras = [next(cam for cam in sample.cameras if cam.name == camera_name) for sample in scene.samples]
    images = [Image.fromarray(scene.load_camera(cam)) for cam in cameras]
    if categories is not None:
        categories = selected_tracking_categories(categories, classes)
    if categories:
        with TemporaryDirectory(prefix='occ3d-video-') as tmp:
            cache = Path(tmp)
            for category in categories:
                for p, text in enumerate(category.prompts):
                    for i, ids, scores, bits in _prompt_masks(predictor, images, text):
                        np.savez_compressed(cache / f'{category.id}_{p}_{i}.npz', ids=ids, scores=scores, bits=bits)
                    print(f'OCC3D_VIDEO {scene.name} {camera_name} {category.name} {len(images)} frames {text!r}', flush=True)
            for i, sample in enumerate(scene.samples):
                _combine_prompts(cache, i, sample, cameras[i], categories, classes, folder, instance_only)
        return
    for cid, name in classes.items():
        concept = CONCEPTS.get(name, name.replace('_', ' '))
        for i, ids, scores, bits in _prompt_masks(predictor, images, concept):
            np.savez_compressed(_camera_cache(folder, scene.samples[i], cameras[i], cid), ids=ids, scores=scores, bits=bits)
        print(f'OCC3D_VIDEO {scene.name} {camera_name} {name} {len(images)} frames', flush=True)


def run_video(scenes, classes, folder, *, categories=None, instance_only=()):
    import torch
    from sam3.model_builder import build_sam3_video_predictor

    if not torch.cuda.is_available():
        raise RuntimeError('SAM 3 视频跟踪需要 CUDA')
    checkpoint = (ROOT / 'models/sam3/sam3.pt').resolve(strict=True)
    predictor = build_sam3_video_predictor(checkpoint_path=str(checkpoint), gpus_to_use=[0], compile=False)
    try:
        for scene in scenes:
            for sample in scene.samples:
                (folder / sample.token).mkdir(parents=True, exist_ok=True)
            for camera in scene.samples[0].cameras:
                track_camera(predictor, scene, camera.name, classes, folder, categories=categories,
                             instance_only=instance_only)
    finally:
        predictor.shutdown()
        del predictor
        gc.collect()
        torch.cuda.empty_cache()


def instances(folder, sample, camera, classes):
    """Decode one mask at a time; local ID zero is a valid SAM object."""
    for cid, name in classes.items():
        with np.load(_camera_cache(folder, sample, camera, cid), allow_pickle=False) as data:
            for local, score, bits in zip(data['ids'], data['scores'], data['bits'], strict=True):
                mask = np.unpackbits(bits, axis=1, count=camera.width).view(bool)
                if mask.any():
                    yield (camera.name, cid, int(local)), name, float(score), mask


def track_overlay(image, folder, sample, camera, classes, associations):
    """Use scene-wide colors only for observations supported by 3-D evidence."""
    import colorsys
    import cv2

    pixels = np.array(image)
    tags = []
    for key, name, _, mask in instances(folder, sample, camera, classes):
        track_id = associations.get(key)
        color = (tuple(round(c * 255) for c in colorsys.hsv_to_rgb((track_id * .618) % 1, .72, 1))
                 if track_id else (195, 195, 195))
        small = cv2.resize(mask.view(np.uint8), image.size, interpolation=cv2.INTER_NEAREST)
        x, y, w, h = cv2.boundingRect(small)
        if not w or not h:
            continue
        active = small.astype(bool)
        pixels[active] = pixels[active] * .58 + np.asarray(color) * .42
        contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(pixels, contours, -1, color, 2)
        label = f'G{track_id} / L{key[2]}' if track_id else f'L{key[2]}'
        tags.append((x, y, f'{label} {name}', color))
    result = Image.fromarray(pixels)
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=14)
    for x, y, text, color in tags:
        width = int(draw.textlength(text, font=font)) + 10
        x = max(0, min(x, image.width - width))
        y = max(0, min(y, image.height - 22))
        draw.rectangle((x, y, x + width, y + 21), fill=(15, 22, 30))
        draw.text((x + 5, y + 2), text, font=font, fill=color)
    return result
