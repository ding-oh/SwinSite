"""Pocket candidates from a predicted density grid, and the files written for them.

Segmentation follows Kalasanty (Stepniewska-Dziubinska et al., Bioinformatics 2019): threshold the density, fill small
holes by morphological closing, drop components that touch the grid border, and keep connected components above a
minimum size. Thresholds are swept downward so weaker sites are added without overwriting stronger ones. A pocket's
score is the mean predicted probability over its voxels.
"""

import os
from collections import OrderedDict

import numpy as np
from openbabel import openbabel
from openbabel import pybel
from scipy.spatial.distance import cdist
from skimage.measure import label
from skimage.morphology import closing
from skimage.segmentation import clear_border

from .grid import SCALE

POCKET_ATOM_CUTOFF = 4.5     # protein atoms closer than this to a pocket voxel form the pocket, Å


def segment_pockets(density, min_size=70, scale=SCALE, initial_threshold=0.5, min_threshold=0.05,
                    step=0.05, overlap_threshold=0.3):
    """Label image [X, Y, Z] (0 = background, pockets 1, 2, ...) and {label: score} for a density [X, Y, Z].

    The threshold starts at initial_threshold and decreases by step down to min_threshold. At each level, a component
    is kept if its volume (voxel count times the voxel volume (1 / scale)^3) is at least min_size and at most
    overlap_threshold of its voxels already belong to a kept pocket; only its unlabelled voxels are added.
    """
    voxel_size = (1 / scale) ** 3
    threshold = initial_threshold
    final_label_image = np.zeros_like(density, dtype=int)
    pocket_scores = {}
    current_label = 1

    while threshold >= min_threshold:
        bw = closing(density > threshold)
        cleared = clear_border(bw)
        label_image, num_labels = label(cleared, return_num=True)

        for i in range(1, num_labels + 1):
            pocket_idx = (label_image == i)
            pocket_size = pocket_idx.sum() * voxel_size
            if pocket_size < min_size:
                continue
            overlap = (final_label_image > 0) & pocket_idx
            overlap_ratio = overlap.sum() / pocket_idx.sum()
            if overlap_ratio > overlap_threshold:
                continue
            final_label_image[pocket_idx & (final_label_image == 0)] = current_label
            pocket_scores[current_label] = density[pocket_idx].mean().item()
            current_label += 1
        threshold -= step

    return final_label_image, pocket_scores


def extract_pockets(density, origin, step, mol, dist_cutoff=POCKET_ATOM_CUTOFF):
    """Pocket molecules for a density [X, Y, Z] whose voxel (i, j, k) sits at origin + (i, j, k) * step.

    Returns four dicts keyed by pocket label, in segmentation order: the protein atoms within dist_cutoff of the
    pocket's voxels, their scores, the voxel positions as dummy atoms, and their scores.
    """
    pockets_label, pocket_scores = segment_pockets(density)

    n_pockets = int(pockets_label.max())
    pocket_mols = OrderedDict()
    pocket_binding_scores = OrderedDict()
    grid_mols = OrderedDict()
    grid_scores = OrderedDict()

    if n_pockets == 0:
        return pocket_mols, pocket_binding_scores, grid_mols, grid_scores

    coords = np.array([a.coords for a in mol.atoms])

    for pocket_label in range(1, n_pockets + 1):
        score = pocket_scores.get(pocket_label, 0)

        indices = np.argwhere(pockets_label == pocket_label).astype('float32')
        grid_coords = indices * np.asarray(step) + np.asarray(origin)
        if grid_coords.size == 0:
            continue
        obmol = openbabel.OBMol()
        for c in grid_coords:
            a = obmol.NewAtom()
            a.SetVector(float(c[0]), float(c[1]), float(c[2]))
        grid_mols[pocket_label] = pybel.Molecule(obmol)
        grid_scores[pocket_label] = score

        distance = cdist(coords, grid_coords)
        close_atoms = np.where((distance < dist_cutoff).any(axis=1))[0]
        if len(close_atoms) == 0:
            continue

        pocket_mol = mol.clone
        atoms_to_del = set(range(len(pocket_mol.atoms))) - set(int(x) for x in close_atoms)
        pocket_mol.OBMol.BeginModify()
        for aidx in sorted(atoms_to_del, reverse=True):
            pocket_mol.OBMol.DeleteAtom(pocket_mol.OBMol.GetAtom(aidx + 1))
        pocket_mol.OBMol.EndModify()

        pocket_mols[pocket_label] = pocket_mol
        pocket_binding_scores[pocket_label] = score

    return pocket_mols, pocket_binding_scores, grid_mols, grid_scores


def write_pockets(folder, molecules, scores, prefix, file_format):
    """Write <prefix><i>_score_<score>.<file_format> for each molecule, i counting from 0 in segmentation order."""
    for pocket_id, (mol, score) in enumerate(zip(molecules.values(), scores.values())):
        filename = os.path.join(folder, f"{prefix}{pocket_id}_score_{score:.4f}.{file_format}")
        mol.write(file_format, filename, overwrite=True)
