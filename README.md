# SwinSite

<p align="center">
  <a href="https://doi.org/10.1021/acs.jcim.5c02734"><img src="https://img.shields.io/badge/J.%20Chem.%20Inf.%20Model.-10.1021%2Facs.jcim.5c02734-1F4E79" alt="DOI"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&amp;logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/license-Apache%202.0-D22128" alt="License">
</p>

**3D Structure-Based Prediction of Protein–Ligand Binding Sites Using a Combined Vision Transformer and Convolution
Model**

## Overview

SwinSite predicts ligand binding sites from the 3D structure of a protein. It voxelizes the protein into a grid of
atomic features and passes it through a U-shaped encoder–decoder that combines 3D convolutions, for fine local
geometry, with hierarchical Swin Transformer blocks, for long-range context through shifted-window self-attention.
The output is a per-voxel probability of belonging to a binding site, which is segmented into ranked pocket
candidates.

This repository holds the inference code and the four released checkpoints (one per cross-validation fold, used as an
ensemble), three example proteins and a notebook that visualizes the predictions. Training code and data are not
included; the training set is the scPDB subset curated for PUResNet (Kandel et al., J. Cheminf. 2021).

## Installation

```bash
conda create -n swinsite python=3.12 && conda activate swinsite
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or the build for your CUDA version, or CPU
pip install -r requirements.txt
```

The checkpoints (`model/fold_*/best_epoch.h5`) are part of the repository, so a clone is ready to run.

## Usage

### Predict binding sites

```bash
python scripts/predict.py --input_dir example --output_dir output/example
```

The input folder holds one subfolder per protein, each with a `protein.pdb`:

```
example/
├── 1tjw_A/
│   └── protein.pdb
├── 1ygc_L/
│   └── protein.pdb
└── 2g25_A/
    └── protein.pdb
```

Any format Open Babel reads works with `--file_format` (for example `--file_format mol2` for `protein.mol2`).
The `ligand.*` files in `example/` are the crystal ligands, used only by the notebook.

Each protein gets a folder of pocket files, and `log.txt` records one line per protein, failures included:

```
output/example/
├── log.txt
└── 1tjw_A/
    ├── pocket0_score_<s>.mol2    # protein atoms within 4.5 Å of pocket 0
    ├── grid0_score_<s>.mol2      # voxels of pocket 0
    └── ...
```

The score `<s>` is the mean predicted probability over the pocket's voxels; rank pockets by it, since the index `i`
follows the order of segmentation. The run uses a GPU when one is available (`--cpu` forces the CPU), and
`python scripts/predict.py --help` lists the other options.

### Visualize

`notebooks/predict_and_visualize.ipynb` runs the prediction on `example/` and shows the highest-scoring pockets with
py3Dmol next to the crystal ligand:

```bash
jupyter lab notebooks/predict_and_visualize.ipynb
```

## How it works

<p align="center">
  <img src="assets/architecture.png" width="1000"
       alt="SwinSite architecture: the Patch Merging3D, Patch Expanding3D and Conv Block3D modules, the U-shaped encoder-decoder, and the Swin Block3D with window and shifted-window attention">
</p>

<p align="center">
  <i>Overall architecture of SwinSite. (a) Patch Merging3D, Patch Expanding3D and Conv Block3D modules. (b) The
  U-shaped encoder–decoder with skip connections. (c) Swin Block3D, alternating window-based (W-MSA) and
  shifted-window (SW-MSA) attention. Figure 1 of the paper (CC BY-NC-ND 4.0).</i>
</p>

**Input.** Each heavy atom carries 18 features: atom type, hybridization, numbers of heavy-atom and heteroatom
neighbors, partial charge, and hydrophobic, aromatic, H-bond acceptor, H-bond donor and ring flags
(`swinsite/features.py`). The atoms are centered and spread onto a grid of ±35 Å at 1.5 Å resolution with a Gaussian
kernel of σ = 1.0 Å (`swinsite/grid.py`).

**Network.** Each encoder stage downsamples with Patch Merging3D and sums a Conv Block3D branch and a Swin Block3D
branch; the decoder upsamples with Patch Expanding3D and fuses the encoder features of each level through skip
connections. The hidden dimension is 96, with 3, 6, 9 and 12 attention heads at successive stages
(`swinsite/model.py`).

**Ensemble.** The four checkpoints come from 4-fold cross-validation, and the prediction is the mean of their sigmoid
outputs (`swinsite/inference.py`).

**Pockets.** The probability grid is thresholded, small holes are filled by morphological closing, regions touching
the grid border are removed, and connected components are kept as pocket candidates, each scored by its mean
probability (`swinsite/pockets.py`).

**Large proteins.** A protein spanning more than 70 Å along any axis does not fit one grid. Grid centers are then
sampled from its atoms by farthest-point sampling, at least 30 Å apart (`--spacing`); each center gets its own grid,
and the predictions are merged by voxel-wise maximum before segmentation (`swinsite/surface.py`).

## Project structure

```
swinsite/                           the package
  features.py                       18 atom features
  grid.py                           Gaussian voxelization
  model.py                          SwinSite network
  inference.py                      checkpoint loading, ensemble prediction for one protein
  pockets.py                        segmentation into pockets, pocket files
  surface.py                        multi-grid prediction for large proteins
scripts/predict.py                  binding sites for every protein in a folder
notebooks/predict_and_visualize.ipynb   prediction and 3D view of the examples
model/fold_{1,2,3,4}/best_epoch.h5  the four released checkpoints
example/                            three example proteins with their crystal ligands
assets/architecture.png             Figure 1 of the paper
```

## Citation

If you use SwinSite, please cite:

> Kim, D.; Lee, J. SwinSite: 3D Structure-Based Prediction of Protein–Ligand Binding Sites Using a Combined Vision
> Transformer and Convolution Model. *J. Chem. Inf. Model.* 2026, 66 (5), 2551–2559.
> https://doi.org/10.1021/acs.jcim.5c02734

```bibtex
@article{kim2026swinsite,
  title={SwinSite: 3D Structure-Based Prediction of Protein--Ligand Binding Sites Using a Combined Vision Transformer and Convolution Model},
  author={Kim, Dongwoo and Lee, Juyong},
  journal={Journal of Chemical Information and Modeling},
  volume={66},
  number={5},
  pages={2551--2559},
  year={2026},
  doi={10.1021/acs.jcim.5c02734}
}
```

## License

The code is released under the Apache License 2.0 (`LICENSE`). The architecture figure is Figure 1 of the paper,
published under CC BY-NC-ND 4.0.
