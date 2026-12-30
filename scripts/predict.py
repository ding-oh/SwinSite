"""Predict ligand binding sites for every protein in a folder with the four-fold SwinSite ensemble.

    python scripts/predict.py --input_dir example --output_dir output/example

The input folder holds one subfolder per protein, each with a protein.<file_format> file (pdb by default; any format
Open Babel reads). For each protein, <output_dir>/<name>/ receives pocket<i>_score_<s>.mol2, the protein atoms within
4.5 Å of pocket i, and grid<i>_score_<s>.mol2, the voxels of pocket i, where s is the pocket score: the mean predicted
probability over its voxels. Proteins spanning more than 70 Å are predicted in surface mode. One line per protein,
failures included, goes to <output_dir>/log.txt.
"""

import argparse
import os
import sys

import torch
from openbabel import pybel
from tqdm.auto import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from swinsite import load_ensemble  # noqa: E402
from swinsite import predict_protein  # noqa: E402
from swinsite import write_pockets  # noqa: E402

CHECKPOINTS = [os.path.join(ROOT, "model", f"fold_{k}", "best_epoch.h5") for k in (1, 2, 3, 4)]


def find_proteins(input_dir, file_format):
    """(name, path) of each subfolder's protein file, and the names of subfolders without one."""
    found, missing = [], []
    for name in sorted(os.listdir(input_dir)):
        folder = os.path.join(input_dir, name)
        if not os.path.isdir(folder):
            continue
        path = os.path.join(folder, f"protein.{file_format}")
        if os.path.isfile(path):
            found.append((name, path))
        else:
            missing.append(name)
    return found, missing


def predict_one(name, path, models, args, device):
    """Predict one protein, write its pocket files and return the log line."""
    mol = next(pybel.readfile(args.file_format, path), None)
    if mol is None:
        raise ValueError(f"{path}: no molecule could be read")
    pocket_mols, pocket_scores, grid_mols, grid_scores, span = predict_protein(
        mol, models, device=device, spacing=args.spacing)

    folder = os.path.join(args.output_dir, name)
    os.makedirs(folder, exist_ok=True)
    if pocket_mols:
        write_pockets(folder, pocket_mols, pocket_scores, "pocket", args.output_format)
        write_pockets(folder, grid_mols, grid_scores, "grid", args.output_format)
    return f"{name}: span {span[0]:.0f} x {span[1]:.0f} x {span[2]:.0f} Å, {len(pocket_mols)} pockets"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input_dir", required=True, help="folder with one subfolder per protein")
    ap.add_argument("-o", "--output_dir", default="output", help="folder for the results (default: output)")
    ap.add_argument("-f", "--file_format", default="pdb", help="format of the protein files (default: pdb)")
    ap.add_argument("--output_format", default="mol2", help="format of the pocket files (default: mol2)")
    ap.add_argument("-m", "--checkpoints", nargs="+", default=CHECKPOINTS,
                    help="checkpoints of the ensemble (default: the four released folds in model/)")
    ap.add_argument("-l", "--log", help="log file (default: <output_dir>/log.txt)")
    ap.add_argument("--spacing", type=float, default=30.0,
                    help="minimum distance between grid centers in surface mode, Å (default: 30)")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU even when a GPU is available")
    args = ap.parse_args()

    if not os.path.isdir(args.input_dir):
        ap.error(f"--input_dir {args.input_dir}: not a folder")
    if args.file_format not in pybel.informats:
        ap.error(f"--file_format {args.file_format}: not an input format Open Babel reads")
    if args.output_format not in pybel.outformats:
        ap.error(f"--output_format {args.output_format}: not an output format Open Babel writes")
    for path in args.checkpoints:
        if not os.path.isfile(path):
            ap.error(f"checkpoint {path}: file not found")
    proteins, missing = find_proteins(args.input_dir, args.file_format)
    if not proteins:
        ap.error(f"--input_dir {args.input_dir}: no subfolder holds a protein.{args.file_format}")

    pybel.ob.obErrorLog.StopLogging()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    models = load_ensemble(args.checkpoints, device=device)
    print(f"{len(proteins)} proteins, {len(models)} models on {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = args.log or os.path.join(args.output_dir, "log.txt")
    if os.path.dirname(log_path):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    failed = 0
    with open(log_path, "w") as log:
        for name in missing:
            log.write(f"{name}: skipped, no protein.{args.file_format}\n")
        for name, path in tqdm(proteins, desc="predict"):
            try:
                log.write(predict_one(name, path, models, args, device) + "\n")
            except Exception as e:
                failed += 1
                log.write(f"{name}: failed, {type(e).__name__}: {e}\n")

    print(f"wrote {len(proteins) - failed}, failed {failed}, skipped {len(missing)} to {args.output_dir}")
    print(f"wrote {log_path}")


if __name__ == "__main__":
    main()
