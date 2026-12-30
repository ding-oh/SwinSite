"""Surface mode for proteins larger than one grid box.

A protein whose heavy atoms span more than 2 * MAX_DIST = 70 Å along any axis does not fit one grid. Grid centers are
then chosen among its Cα atoms by farthest-point sampling, at least `spacing` Å apart; each center gets its own 70 Å
grid, and the predicted densities are merged into one global grid by taking the voxel-wise maximum.
"""

import numpy as np
from scipy.spatial.distance import cdist

from .grid import MAX_DIST
from .grid import SCALE
from .grid import SIGMA
from .grid import make_grid

LARGE_SPAN = 2 * MAX_DIST    # span above which surface mode is used, Å
CENTER_STRIDE = 10           # every 10th heavy atom, the candidate centers for a structure without Cα atoms


def is_large_protein(coords, threshold=LARGE_SPAN):
    """(whether any axis spans more than threshold, span, bounding-box min, bounding-box max) for coords [N, 3]."""
    bbox_min = coords.min(axis=0)
    bbox_max = coords.max(axis=0)
    span = bbox_max - bbox_min
    return np.any(span > threshold), span, bbox_min, bbox_max


def farthest_point_sampling(points, min_spacing):
    """Greedy subset of points [N, 3], starting from the first, in which every pair is at least min_spacing apart."""
    if len(points) == 0:
        return points
    selected = [0]
    min_dists = cdist(points[0:1], points)[0]

    while True:
        farthest_idx = np.argmax(min_dists)
        if min_dists[farthest_idx] < min_spacing:
            break
        selected.append(farthest_idx)
        new_dists = cdist(points[farthest_idx:farthest_idx + 1], points)[0]
        min_dists = np.minimum(min_dists, new_dists)

    return points[selected]


def ca_coords(mol):
    """Coordinates [M, 3] of the atoms named CA in a residue, empty when the structure names no atoms."""
    coords = []
    for atom in mol.atoms:
        residue = atom.OBAtom.GetResidue()
        if residue is not None and residue.GetAtomID(atom.OBAtom).strip() == 'CA':
            coords.append(atom.coords)
    return np.array(coords, dtype=np.float64).reshape(-1, 3)


def surface_centers(mol, prot_coords, spacing=30.0):
    """Grid centers [M, 3]: farthest-point samples, spacing Å apart, of the protein's Cα atoms.

    A structure whose atoms carry no residue names, such as one read from a format that does not store them, falls
    back to every CENTER_STRIDE-th heavy atom.
    """
    points = ca_coords(mol)
    if len(points) == 0:
        points = np.asarray(prot_coords, dtype=np.float64)[::CENTER_STRIDE]
    return farthest_point_sampling(points, spacing)


def make_subgrid(all_coords, all_features, center, max_dist=MAX_DIST, scale=SCALE, sigma=SIGMA):
    """Grid of the atoms inside the box around center, with its origin and voxel step; (None, None, None) if empty."""
    relative = all_coords - center
    in_range = np.all(np.abs(relative) <= max_dist, axis=1)
    local_coords = relative[in_range]
    local_features = all_features[in_range]

    if len(local_coords) == 0:
        return None, None, None

    resolution = 1.0 / scale
    grid = make_grid(local_coords, local_features, resolution, max_dist, sigma=sigma)
    origin = center - max_dist
    step = np.array([resolution] * 3)
    return grid, origin, step


def merge_predictions(predictions):
    """Merge (density [X, Y, Z], origin, step) tuples into one global density by voxel-wise maximum."""
    all_origins = np.array([p[1] for p in predictions])
    all_ends = np.array([p[1] + np.array(p[0].shape) * p[2] for p in predictions])
    step = predictions[0][2]

    global_min = all_origins.min(axis=0)
    global_max = all_ends.max(axis=0)
    global_shape = np.ceil((global_max - global_min) / step).astype(int)

    global_density = np.zeros(global_shape, dtype=np.float32)

    for density, origin, _ in predictions:
        offset = np.round((origin - global_min) / step).astype(int)
        d, h, w = density.shape
        ed = min(offset[0] + d, global_shape[0])
        eh = min(offset[1] + h, global_shape[1])
        ew = min(offset[2] + w, global_shape[2])
        sd, sh, sw = ed - offset[0], eh - offset[1], ew - offset[2]

        global_density[offset[0]:ed, offset[1]:eh, offset[2]:ew] = np.maximum(
            global_density[offset[0]:ed, offset[1]:eh, offset[2]:ew],
            density[:sd, :sh, :sw]
        )

    return global_density, global_min, step
