#!/usr/bin/env python3
"""Compare the masks of two segmentation runs, e.g. the same scans on two machines.

Every *.nii.gz below <new_dir> is compared with the file of the same relative path below <ref_dir>.
Binary masks (tumour): Dice and number of differing voxels.
Multi-label masks (TotalSegmentator): share of differing voxels, labels present in only one run, and the lowest
per-label Dice with its label id.

Example:
  python m_compare_segmentations.py /data/hdd1/PanCancer/CancerVerseMini_Seg /data/hdd1/PanCancer/CancerVerseMini_Seg_smoke
"""
import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def compare(ref_path, new_path):
    a_img, b_img = nib.load(str(ref_path)), nib.load(str(new_path))
    a, b = np.asanyarray(a_img.dataobj), np.asanyarray(b_img.dataobj)
    if a.shape != b.shape:
        return f"SHAPE DIFFERS {a.shape} vs {b.shape}", False
    notes = [] if np.allclose(a_img.affine, b_img.affine, atol=1e-4) else ["affine differs"]
    n_diff = int((a != b).sum())
    labels = np.union1d(np.unique(a), np.unique(b))
    labels = labels[labels != 0]
    if len(labels) <= 1:                                   # binary mask
        x, y = a > 0, b > 0
        denom = int(x.sum() + y.sum())
        dice = 1.0 if denom == 0 else 2.0 * int((x & y).sum()) / denom
        msg = f"dice {dice:.4f}, differing voxels {n_diff} (ref {int(x.sum())}, new {int(y.sum())})"
    else:                                                  # multi-label mask
        only_ref = [int(l) for l in labels if not (b == l).any()]
        only_new = [int(l) for l in labels if not (a == l).any()]
        worst, worst_l = 1.0, None
        for l in labels:
            x, y = a == l, b == l
            d = 2.0 * int((x & y).sum()) / max(int(x.sum() + y.sum()), 1)
            if d < worst:
                worst, worst_l = d, int(l)
        msg = (f"{len(labels)} labels, differing voxels {n_diff} ({100.0 * n_diff / a.size:.4f}% of the volume), "
               f"lowest label dice {worst:.4f}" + (f" (label {worst_l})" if worst_l is not None else ""))
        if only_ref:
            notes.append(f"labels only in ref {only_ref}")
        if only_new:
            notes.append(f"labels only in new {only_new}")
    if notes:
        msg += "; " + "; ".join(notes)
    return ("IDENTICAL; " if n_diff == 0 else "") + msg, n_diff == 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ref_dir", help="reference run, e.g. the results copied from the HPC")
    p.add_argument("new_dir", help="run to check; its files decide what is compared")
    a = p.parse_args()
    ref, new = Path(a.ref_dir), Path(a.new_dir)
    files = sorted(new.rglob("*.nii.gz"))
    if not files:
        sys.exit(f"no *.nii.gz below {new}")
    n_same = n_cmp = 0
    for f in files:
        rel = f.relative_to(new)
        g = ref / rel
        if not g.is_file():
            print(f"{rel}: no counterpart in the reference")
            continue
        msg, same = compare(g, f)
        n_cmp += 1
        n_same += same
        print(f"{rel}: {msg}")
    print(f"\n{n_cmp} files compared, {n_same} identical, {n_cmp - n_same} with differences, {len(files) - n_cmp} without a counterpart")


if __name__ == "__main__":
    main()
