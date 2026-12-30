"""Atom features: the 18 input channels of SwinSite, computed per protein heavy atom.

Channels, in order: 9 atom-type flags (B, C, N, O, P, S, Se, halogen, metal), 4 Open Babel atom properties
(hybridization, heavy-atom degree, heteroatom degree, partial charge) and 5 SMARTS flags (hydrophobic, aromatic,
H-bond acceptor, H-bond donor, ring). The definitions follow the featurizer of Pafnucy
(Stepniewska-Dziubinska et al., Bioinformatics 2018).
"""

import numpy as np
from openbabel import pybel

METALS = ([3, 4, 11, 12, 13] + list(range(19, 32)) + list(range(37, 51)) + list(range(55, 84))
          + list(range(87, 104)))
ATOM_CLASSES = [
    (5, 'B'),
    (6, 'C'),
    (7, 'N'),
    (8, 'O'),
    (15, 'P'),
    (16, 'S'),
    (34, 'Se'),
    ([9, 17, 35, 53], 'halogen'),
    (METALS, 'metal'),
]
NAMED_PROPERTIES = ['hyb', 'heavydegree', 'heterodegree', 'partialcharge']
SMARTS = [
    '[#6+0!$(*~[#7,#8,F]),SH0+0v2,s+0,S^3,Cl+0,Br+0,I+0]',
    '[a]',
    '[!$([#1,#6,F,Cl,Br,I,o,s,nX3,#7v5,#15v5,#16v4,#16v6,*+1,*+2,*+3])]',
    '[!$([#6,H0,-,-2,-3]),$([!H0;#7,#8,#9])]',
    '[r]',
]
SMARTS_LABELS = ['hydrophobic', 'aromatic', 'acceptor', 'donor', 'ring']


class Featurizer:
    """Turns a pybel molecule into heavy-atom coordinates [N, 3] and features [N, 18]."""

    def __init__(self):
        self.atom_codes = {}
        for code, (atoms, _) in enumerate(ATOM_CLASSES):
            for atomic_num in (atoms if isinstance(atoms, list) else [atoms]):
                self.atom_codes[atomic_num] = code
        self.num_atom_classes = len(ATOM_CLASSES)
        self.feature_names = [name for _, name in ATOM_CLASSES] + NAMED_PROPERTIES + SMARTS_LABELS
        self.patterns = [pybel.Smarts(smarts) for smarts in SMARTS]

    def encode_num(self, atomic_num):
        """One-hot atom class; all zeros for an element outside the nine classes."""
        encoding = np.zeros(self.num_atom_classes)
        code = self.atom_codes.get(atomic_num)
        if code is not None:
            encoding[code] = 1.0
        return encoding

    def find_smarts(self, molecule):
        """SMARTS flags for every atom of the molecule, hydrogens included: [n_atoms, 5]."""
        features = np.zeros((len(molecule.atoms), len(self.patterns)))
        for pattern_id, pattern in enumerate(self.patterns):
            atoms_with_prop = np.array([match[0] for match in pattern.findall(molecule)], dtype=int) - 1
            features[atoms_with_prop, pattern_id] = 1.0
        return features

    def get_features(self, molecule):
        if not isinstance(molecule, pybel.Molecule):
            raise ValueError(f"molecule of type {type(molecule).__name__}: expected a pybel.Molecule")
        coords = []
        features = []
        heavy_atoms = []
        for i, atom in enumerate(molecule):
            if atom.atomicnum > 1:
                heavy_atoms.append(i)
                coords.append(atom.coords)
                features.append(np.concatenate((
                    self.encode_num(atom.atomicnum),
                    [getattr(atom, prop) for prop in NAMED_PROPERTIES],
                )))
        if not heavy_atoms:
            raise ValueError("molecule has no heavy atoms")
        coords = np.array(coords, dtype=np.float32)
        features = np.array(features, dtype=np.float32)
        features = np.hstack([features, self.find_smarts(molecule)[heavy_atoms]])
        if np.isnan(features).any():
            raise ValueError("atom features contain NaN")
        return coords, features
