"""Create a self-contained ZIP from a completed Occ3D export."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


EXPORT_FORMATS = {'occ3d-vla-pseudo-v1': 'vla', 'occ3d-nuscenes-pseudo-v1': 'nuscenes'}


def _export_json(root, name):
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Missing or invalid Occ3D export metadata: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def _archive_member(root, value, directory, media_root):
    if not isinstance(value, str) or '\\' in value or ':' in value:
        raise ValueError(f'Invalid Occ3D archive path: {value!r}')
    parts = value.split('/')
    if len(parts) < 2 or parts[0] != directory or any(part in ('', '.', '..') for part in parts):
        raise ValueError(f'Invalid Occ3D archive path: {value!r}')
    path = root.joinpath(*parts)
    if path.parent.resolve() != path.parent or (directory == 'gts' and path.is_symlink()):
        raise ValueError(f'Invalid Occ3D export entry: {path}')
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f'Missing file or broken Occ3D link: {path}') from error
    if not resolved.is_file():
        raise ValueError(f'Expected an Occ3D file: {path}')
    if path.is_symlink() and media_root is not None and not resolved.is_relative_to(media_root):
        raise ValueError(f'Occ3D link points outside the configured dataset: {path}')
    return resolved


def package_export(input_dir, output_file, *, media_root=None):
    """Write referenced files under their original relative paths, without symlinks."""
    root = Path(input_dir).resolve(strict=True)
    output = Path(output_file).absolute()
    output = output.parent.resolve() / output.name
    if output.suffix.lower() != '.zip' or output.is_relative_to(root):
        raise ValueError('Choose a .zip output path outside the export directory')
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Archive already exists: {output}')
    if media_root is not None:
        media_root = Path(media_root).resolve(strict=True)
    report = _export_json(root, 'report.json')
    annotations = _export_json(root, 'annotations.json')
    if not isinstance(report, dict) or not isinstance(annotations, dict):
        raise ValueError('Select a complete Occ3D dataset export')
    dataset_id = EXPORT_FORMATS.get(report.get('format'))
    scenes = annotations.get('scene_infos')
    if (dataset_id is None or report.get('dataset_id') != dataset_id or not isinstance(scenes, dict) or not scenes or
            any(not isinstance(frames, dict) or not frames for frames in scenes.values()) or
            report.get('scene_count') != len(scenes) or
            report.get('frame_count') != sum(map(len, scenes.values()))):
        raise ValueError('Select a complete Occ3D dataset export')

    report.pop('source_preview', None)
    report['sensor_media'] = 'embedded_files'
    added = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.occ3d-package-', dir=output.parent) as tmp:
        temporary = Path(tmp) / 'dataset.zip'
        with ZipFile(temporary, 'x', compression=ZIP_DEFLATED, compresslevel=1) as archive:
            archive.write(root / 'annotations.json', 'annotations.json')
            archive.writestr('report.json', json.dumps(report, ensure_ascii=False, indent=2) + '\n')
            for scene, frames in scenes.items():
                for token, frame in frames.items():
                    lidars = frame['lidar_sensors'] if dataset_id == 'vla' else [frame['lidar_sensor']]
                    cameras = frame['camera_sensor']
                    if not lidars or not cameras:
                        raise ValueError(f'Missing sensor references for {scene}/{token}')
                    members = [(frame['gt_path'], 'gts')]
                    if 'road_instances' in frame:
                        members.append((frame['road_instances'], 'gts'))
                    if 'sam3_semantics' in frame:
                        members.append((frame['sam3_semantics'], 'gts'))
                    members.extend((camera['img_path'], 'imgs') for camera in cameras.values())
                    members.extend((lidar['path'], 'lidar') for lidar in lidars)
                    for name, directory in members:
                        if name in added:
                            continue
                        source = _archive_member(root, name, directory, media_root)
                        archive.write(source, name, compress_type=ZIP_STORED)
                        added.add(name)
                    print(f'OCC3D_PACK_FRAME {scene} {token}', flush=True)
        # Publish the completed ZIP atomically, and fail if another job already created it.
        os.link(temporary, output)
    return output
