"""Voxelization: atom features spread onto a cubic grid with a Gaussian kernel.

A grid spans ±MAX_DIST Å around its center at RESOLUTION Å per voxel. Each atom adds
feature * exp(-d^2 / (2 sigma^2)) to the voxels up to ceil(3 sigma / RESOLUTION) voxels away along each axis, d
being the distance from the atom to the voxel center. Grids are channel-last, [X, Y, Z, F].
"""

from math import ceil

import numpy as np

MAX_DIST = 35.0              # half-width of the grid box, Å
SCALE = 0.66                 # voxels per Å
RESOLUTION = 1.0 / SCALE     # voxel edge, about 1.5 Å
SIGMA = 1.0                  # width of the Gaussian kernel, Å


def gaussian_weight(distance, sigma):
    return np.exp(-(distance ** 2) / (2 * sigma ** 2))


def make_grid(coords, features, grid_resolution=RESOLUTION, max_dist=MAX_DIST, sigma=SIGMA):
    """Grid [X, Y, Z, F] of atom features; coords [N, 3] are relative to the grid center, features [N, F]."""
    coords = np.asarray(coords, dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)
    _, num_features = features.shape
    box_size = ceil(2 * max_dist / grid_resolution + 1)
    grid = np.zeros((box_size, box_size, box_size, num_features), dtype=np.float32)

    window = int(np.ceil(3 * sigma / grid_resolution))
    for atom_coord, feat in zip(coords, features):
        atom_grid_coord = (atom_coord + max_dist) / grid_resolution
        lower = np.maximum(np.floor(atom_grid_coord - window), 0).astype(int)
        upper = np.minimum(np.floor(atom_grid_coord + window) + 1, box_size).astype(int)
        for i in range(lower[0], upper[0]):
            for j in range(lower[1], upper[1]):
                for k in range(lower[2], upper[2]):
                    voxel_center = np.array([i, j, k]) * grid_resolution - max_dist + grid_resolution / 2
                    weight = gaussian_weight(np.linalg.norm(voxel_center - atom_coord), sigma)
                    grid[i, j, k, :] += feat * weight
    return grid
