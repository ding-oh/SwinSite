"""Checkpoint loading and binding site prediction for one protein.

The released model is an ensemble of four networks, one per cross-validation fold; the prediction is the mean of
their sigmoid outputs. A checkpoint is an HDF5 file holding one dataset per state-dict entry of `SwinSite()`.
"""

from collections import OrderedDict

import h5py
import numpy as np
import torch

from .features import Featurizer
from .grid import MAX_DIST
from .grid import SCALE
from .grid import SIGMA
from .grid import make_grid
from .model import SwinSite
from .pockets import extract_pockets
from .surface import is_large_protein
from .surface import make_subgrid
from .surface import merge_predictions
from .surface import surface_centers

MAX_SURFACE_ATOMS = 15000    # above this many heavy atoms, a large protein is still predicted on one centered grid


def load_model(path, device='cpu'):
    """SwinSite with the weights of one .h5 checkpoint, in eval mode."""
    state_dict = OrderedDict()
    with h5py.File(path, 'r') as f:
        for key in f.keys():
            state_dict[key] = torch.from_numpy(f[key][()])
    model = SwinSite().to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_ensemble(paths, device='cpu'):
    return [load_model(path, device) for path in paths]


@torch.no_grad()
def predict_density(models, grid, device='cpu'):
    """Ensemble-mean probability [X, Y, Z] for a feature grid [X, Y, Z, 18]."""
    x = torch.from_numpy(grid).permute(3, 0, 1, 2).unsqueeze(0).to(device)
    output = torch.mean(torch.stack([model(x) for model in models], dim=0), dim=0)
    return output[0, 0].cpu().numpy()


def predict_protein(mol, models, device='cpu', spacing=30.0, max_dist=MAX_DIST, scale=SCALE, sigma=SIGMA):
    """Pocket candidates for one protein (a pybel molecule).

    Returns (pocket_mols, pocket_scores, grid_mols, grid_scores, span), the four dicts as in
    `pockets.extract_pockets` and the protein's span along x, y and z in Å. A protein that fits one grid box is
    predicted on a grid centered on its heavy atoms; a larger one in surface mode (see `surface`).
    """
    prot_coords, prot_features = Featurizer().get_features(mol)

    is_large, span, _, _ = is_large_protein(prot_coords)
    if len(prot_coords) > MAX_SURFACE_ATOMS:
        is_large = False

    resolution = 1.0 / scale

    if not is_large:
        centroid = prot_coords.mean(axis=0)
        grid = make_grid(prot_coords - centroid, prot_features, resolution, max_dist, sigma=sigma)
        density = predict_density(models, grid, device)
        origin = centroid - max_dist
        step = np.array([resolution] * 3)
        return (*extract_pockets(density, origin, step, mol), span)

    predictions = []
    for center in surface_centers(mol, prot_coords, spacing):
        center = np.array(center, dtype=np.float64)
        grid, origin, step = make_subgrid(prot_coords, prot_features, center, max_dist, scale, sigma=sigma)
        if grid is None:
            continue
        predictions.append((predict_density(models, grid, device), origin, step))

    if not predictions:
        return OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict(), span

    merged_density, global_origin, global_step = merge_predictions(predictions)
    return (*extract_pockets(merged_density, global_origin, global_step, mol), span)
