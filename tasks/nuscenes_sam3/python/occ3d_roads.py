"""Scene-local SAM 3 road IDs. Only annotate existing, semantically compatible occupied voxels."""
from __future__ import annotations

import base64
from collections import defaultdict
from itertools import combinations

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_voxels import _voxel_cells


def _associate(observations):
    """Join camera-local tracks by shared static 3-D evidence, not by BEV connectivity."""
    # The association lattice is never rendered. Keep Z to separate stacked roads.
    cells, views = defaultdict(set), defaultdict(list)
    for frame, key, rows, xyz in observations:
        bins = np.floor(xyz / [.5, .5, .3]).astype(np.int32)
        cells[key].update(bins.view('V12').ravel().tolist())
        views[frame, key[0], key[1]].append((key, rows))
    # Independent text prompts may produce nested masks of the same road. Only
    # treat co-visible IDs as competing when they consistently see different hits.
    overlap = defaultdict(int)
    for group in views.values():
        for (a, x), (b, y) in combinations(group, 2):
            shared = np.intersect1d(x, y, assume_unique=True).size
            overlap[tuple(sorted((a, b)))] += shared - .7 * min(len(x), len(y))
    conflicts = defaultdict(set)
    for (a, b), score in overlap.items():
        if score < 0:
            conflicts[a].add(b)
            conflicts[b].add(a)
    keys = list(cells)
    members = {k: {k} for k in keys}
    parent = {k: k for k in keys}

    def root(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    edges = []
    for a, b in combinations(keys, 2):
        if a[1] != b[1] or b in conflicts[a]:
            continue
        shared = len(cells[a] & cells[b])
        ratio = shared / min(len(cells[a]), len(cells[b]))
        # Adjacent cameras may share only a narrow strip of a long road.
        if shared >= 4 and (ratio >= .2 or shared >= 40):
            iou = shared / (len(cells[a]) + len(cells[b]) - shared)
            edges.append((iou, shared, a, b))
    for _, _, a, b in sorted(edges, reverse=True):
        a, b = root(a), root(b)
        # Even a third camera seeing one broad mask cannot unite two IDs
        # which a single camera observed simultaneously as separate roads.
        if a != b and conflicts[a].isdisjoint(members[b]):
            parent[b] = a
            members[a].update(members[b])
            conflicts[a].update(conflicts[b])
    ids = {}
    return {key: ids.setdefault(root(key), len(ids) + 1) for key in keys}


def _vote(cells, ids):
    """One owner per cell; break equal counts deterministically by smaller road ID."""
    pairs, counts = np.unique((cells.astype(np.int64) << 32) | ids, return_counts=True)
    cells, ids = pairs >> 32, pairs & 0xffffffff
    order = np.lexsort((ids, -counts, cells))
    cells, first = np.unique(cells[order], return_index=True)
    return cells, ids[order[first]]


def _spread(cells, ids, semantic, shape, steps):
    """Grow labels along face-adjacent occupied voxels only. Empty cells are barriers."""
    output = np.zeros(semantic.size, np.uint32)
    output[cells] = ids
    frontier = cells
    strides = (shape[1] * shape[2], shape[2], 1)
    for _ in range(steps):
        if not len(frontier):
            break
        proposals, votes = [], []
        for size, stride in zip(shape, strides, strict=True):
            coordinate = frontier // stride % size
            for direction in (-1, 1):
                src = frontier[coordinate != (0 if direction < 0 else size - 1)]
                dst = src + direction * stride
                valid = (output[dst] == 0) & (semantic[src] == semantic[dst])
                proposals.append(dst[valid])
                votes.append(output[src[valid]])
        frontier, winners = _vote(np.concatenate(proposals), np.concatenate(votes))
        output[frontier] = winners
    cells = np.flatnonzero(output)
    return cells, output[cells]


class RoadLayer:
    def __init__(self, records, classes, lookup):
        from tasks.nuscenes_sam3.python.occ3d_generator import _dynamic_mask

        observations, samples, sources = [], [], []
        for i, record in enumerate(records):
            source = record['source_labels']
            selected = np.isin(source, list(classes)) & ~_dynamic_mask(record)
            # Do not count the same LiDAR return multiple times in overlapping cameras.
            views = sorted(record.pop('road_views'), key=lambda v: -v['score'])
            used = np.zeros(len(source), bool)
            for view in views:
                key, rows = view['key'], view['rows']
                rows = rows[selected[rows] & (source[rows] == key[1])]
                if len(rows) < 4:
                    continue
                observations.append((i, key, rows, record['xyz'][rows]))
                fresh = rows[~used[rows]]
                used[fresh] = True
                samples.append((key, record['xyz'][fresh]))
                sources.append(source[fresh])
            # Retain original class evidence for aliases and custom SAM categories.
            samples.append((None, record['xyz'][selected & ~used]))
            sources.append(source[selected & ~used])
        assigned = _associate(observations)
        self.classes = classes
        self.lookup = lookup.copy()
        self.lookup[lookup == 255] = 0  # Unmapped surfaces are geometry-only Occ3D voxels.
        self.class_ids = np.zeros(len(set(assigned.values())) + 1, np.uint8)
        for key, rid in assigned.items():
            self.class_ids[rid] = key[1]
        self.xyz = np.concatenate([xyz for _, xyz in samples])
        self.ids = np.concatenate([np.full(len(xyz), assigned.get(k, 0), np.uint32) for k, xyz in samples])
        self.source = np.concatenate(sources)

    def rasterize(self, transform, grid, labels):
        from tasks.nuscenes_sam3.python.occ3d_generator import _apply

        shape = tuple(grid['shape'])
        xyz = _apply(self.xyz, transform)
        cells, inside = _voxel_cells(xyz, np.asarray(grid['lower']), np.asarray(grid['upper']), grid['resolution'], shape)
        ids, source = self.ids[inside], self.source[inside]
        # The final occupied mask already includes free-space voting, ego exclusion
        # and image refinement. Never restore any voxel removed by these stages.
        keep = (labels['occupied_mask'].ravel()[cells] &
                (labels['semantics'].ravel()[cells] == self.lookup[source]))
        cells, ids, source = cells[keep], ids[keep], source[keep]
        semantic = np.zeros(labels['semantics'].size, np.uint8)
        voted_cells, winners = _vote(cells, source)
        semantic[voted_cells] = winners
        seeded = (ids != 0) & (semantic[cells] == source)
        cells, ids = _vote(cells[seeded], ids[seeded])
        # Bounded expansion covers small gaps in mask support, not gaps in occupancy.
        return _spread(cells, ids, semantic, shape, min(8, int(1.2 / grid['resolution'] + 1e-6)))

    def write_frame(self, record, grid, labels, picture, folder):
        from tasks.nuscenes_sam3.python.occ3d_generator import _digest

        cells, ids = self.rasterize(record['scene_to_ego'], grid, labels)
        visible, counts = np.unique(ids, return_counts=True)
        roads = []
        for rid, count in zip(visible, counts, strict=True):
            cid = int(self.class_ids[rid])
            roads.append(dict(id=int(rid), class_id=cid, class_name=self.classes[cid], voxel_count=int(count)))
        pairs = np.column_stack((cells, ids)).astype('<u4')
        picture.update(road_cells=base64.b64encode(pairs.tobytes()).decode('ascii'), road_instances=roads)
        path = folder / 'road_instances.npz'
        np.savez_compressed(path, flat_indices=pairs[:, 0], instance_ids=pairs[:, 1], class_ids=self.class_ids[ids],
                            shape=np.asarray(grid['shape'], np.int32))
        return {'road_instances': path.relative_to(folder.parent.parent).as_posix(),
                'road_sha256': _digest(path), 'roads': roads}
