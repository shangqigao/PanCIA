#!/usr/bin/env python3
"""Sample MerlinMini from Merlin: tumour-free scans only, as an independent-source specificity cohort.

Merlin is an emergency abdominal CT cohort, not a cancer cohort. It has no diagnosis codes and its reports carry no
clinical history, so a cancer type that does not come from the reading of the scan itself is available for very few
of its tumour scans. The pipeline starts from a given cancer type, so the annotated (tumour) scans are not used
(user decision, 4 Dec 2026).

  normal : patients with no annotated scan (has_tumor_annotation == 0 on every scan) and report_clean == 1 on every
           scan (m_add_Merlin_report_clean.py, rule C). One scan per patient.
           Each scan is given a cancer type to be screened for, drawn with the cancer-type distribution of the
           CancerVerseMini tumor group (--type-source), so the two tumour-free cohorts are screened for the same mix.

Columns added to the output metadata: group (= normal), cancer_name, cancer_type, host, site, cancer_source
(= assigned); see m_sample_CancerVerseMini.py. The organ_<name> columns (report evidence per organ) are carried along.
<out-root>/MerlinMini_scan_meta.csv is the planner's scan list (img_name, modality, cancer_type, host, sex='').

--prefer: a metadata CSV of an earlier MerlinMini; a sampled patient who has a scan in it keeps that scan.
Not pathology-verified. The sex column is never read for sampling. Default is a dry run.

Example (server):
  python m_sample_MerlinMini.py
  python m_sample_MerlinMini.py --execute
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COL_ID = "Encrypted Accession Number"
COL_PID = "Patient ID"
COL_ANN = "has_tumor_annotation"
COL_CLEAN = "report_clean"
COL_PHASE = "phase"
CANCER_COLS = ["cancer_name", "cancer_type", "host", "site"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default="/data/hdd1/PanCancer/Merlin/MerlinPlus/merlin_longitudinal_metadata.csv")
    p.add_argument("--image-root", default="/data/hdd1/PanCancer/Merlin/merlinabdominalctdataset/merlin_data",
                   help="folder holding <scan>.nii.gz")
    p.add_argument("--mask-root", default="/data/hdd1/PanCancer/Merlin/MerlinPlus/MerlinPlusMasks",
                   help="folder holding <scan>/segmentations/ (organ masks; linked when present)")
    p.add_argument("--out-root", default="/data/hdd1/PanCancer/Merlin/MerlinMini")
    p.add_argument("--type-source", default="/data/hdd1/PanCancer/CancerVerseMini/CancerVerseMini_dataset_metadata.csv",
                   help="CancerVerseMini metadata: its tumor group gives the cancer-type distribution")
    p.add_argument("--prefer", default=None, help="metadata CSV of an earlier MerlinMini whose scans are kept where possible")
    p.add_argument("--n-normal", type=int, default=None, help="default: every eligible tumour-free patient")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    p.add_argument("--execute", action="store_true", help="write files (default: dry run)")
    p.add_argument("--no-disk-check", action="store_true", help="dry run only: skip the file checks")
    return p.parse_args()


def allocate(types, n, rng):
    """n cancer types with the proportions of `types` (largest remainder), in random order."""
    counts = types.value_counts().sort_index()
    quota = counts / counts.sum() * n
    base = np.floor(quota).astype(int)
    for k in (quota - base).sort_values(ascending=False, kind="stable").index[: n - int(base.sum())]:
        base[k] += 1
    out = [k for k, c in base.items() for _ in range(c)]
    return [out[i] for i in rng.permutation(len(out))]


def main():
    a = parse_args()
    if a.execute and a.no_disk_check:
        sys.exit("--no-disk-check is only allowed in a dry run")
    image_root, mask_root, out_root = Path(a.image_root), Path(a.mask_root), Path(a.out_root)
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    df = pd.read_csv(a.metadata, dtype=str, keep_default_na=False)
    for c in (COL_ID, COL_PID, COL_ANN, COL_CLEAN):
        if c not in df.columns:
            sys.exit(f"missing column: {c}" + (" (run m_add_Merlin_report_clean.py first)" if c == COL_CLEAN else ""))
    if df[COL_ID].duplicated().any():
        sys.exit("duplicate scan identifiers in metadata")
    for c in (COL_ANN, COL_CLEAN):
        bad = ~df[c].isin(["0", "1"])
        if bad.any():
            sys.exit(f"unexpected {c} values: {sorted(df.loc[bad, c].unique())}")
    if (df[COL_PID].str.strip() == "").any():
        sys.exit("blank patient identifiers in metadata")
    src = pd.read_csv(a.type_source, dtype=str, keep_default_na=False)
    if not set(CANCER_COLS + ["group"]) <= set(src.columns):
        sys.exit(f"{a.type_source} has no cancer-type columns: rerun m_sample_CancerVerseMini.py first")
    src = src[src["group"] == "tumor"]
    key = src[CANCER_COLS].agg("\t".join, axis=1)
    prefer = set()
    if a.prefer:
        prefer = set(pd.read_csv(a.prefer, dtype=str, keep_default_na=False, usecols=[COL_ID])[COL_ID])

    log(f"metadata: {a.metadata}")
    log(f"scans {len(df)}, patients {df[COL_PID].nunique()}")
    df["_ann"] = df[COL_ANN] == "1"
    df["_clean"] = df[COL_CLEAN] == "1"
    g = df.groupby(COL_PID).agg(any_ann=("_ann", "any"), all_clean=("_clean", "all"))
    normal_pids = set(g.index[~g.any_ann & g.all_clean])
    log(f"annotated scans (not used): {int(df['_ann'].sum())} from {int(g.any_ann.sum())} patients")
    log(f"patients with no annotation: {int((~g.any_ann).sum())}")
    log(f"  ... and every report clean (tumour-free pool): {len(normal_pids)}")

    normal_df = df[df[COL_PID].isin(normal_pids)]
    if a.no_disk_check:
        log("disk check: SKIPPED")
    else:
        if not image_root.is_dir():
            sys.exit(f"folder not found: {image_root}")
        normal_df = normal_df[[(image_root / f"{i}.nii.gz").is_file() for i in normal_df[COL_ID]]]
    npid = sorted(set(normal_df[COL_PID]))
    n_normal = len(npid) if a.n_normal is None else a.n_normal
    log(f"eligible normal: {len(normal_df)} scans / {len(npid)} patients (need {n_normal})")
    if len(npid) < n_normal:
        sys.exit("not enough eligible tumour-free patients")

    rng = np.random.default_rng(a.seed)
    chosen = rng.choice(len(npid), size=n_normal, replace=False)
    by_pid = {pid: sorted(x[COL_ID]) for pid, x in normal_df.groupby(COL_PID)}
    ids, kept = [], 0
    for i in sorted(chosen):
        scans = by_pid[npid[i]]
        pick = scans[rng.integers(len(scans))]          # always drawn, so the stream does not depend on prefer
        old = [s for s in scans if s in prefer]
        if old:
            pick, kept = old[0], kept + 1
        ids.append(pick)
    if a.prefer:
        log(f"scans kept from {a.prefer}: {kept}")

    out = df[df[COL_ID].isin(ids)].drop(columns=["_ann", "_clean"]).sort_values(COL_ID).reset_index(drop=True)
    out["group"] = "normal"
    assigned = allocate(key, len(out), np.random.default_rng(a.seed + 2))
    for j, col in enumerate(CANCER_COLS):
        out[col] = [k.split("\t")[j] for k in assigned]
    out["cancer_source"] = "assigned"
    assert len(out) == n_normal and out[COL_PID].is_unique, "a patient was sampled twice"
    assert (out[COL_ANN] == "0").all() and (out[COL_CLEAN] == "1").all()

    log(f"seed {a.seed}; sampled normal {len(out)}")
    log(f"cancer types to screen for (distribution of the tumor group in {a.type_source}):")
    tab = pd.DataFrame({"MerlinMini": out["cancer_name"].value_counts(), "source tumor group": src["cancer_name"].value_counts()}).fillna(0).astype(int)
    log(tab.sort_values("source tumor group", ascending=False).to_string())
    if COL_PHASE in out.columns:
        log("phase: " + ", ".join(f"{k} {v}" for k, v in out[COL_PHASE].replace("", "(missing)").value_counts().items()))
    organ_cols = [c for c in out.columns if c.startswith("organ_")]
    if organ_cols:
        log("scans with a clean organ section: " + ", ".join(f"{c[6:]} {int((out[c] == 'clean').sum())}" for c in organ_cols))

    if not a.execute:
        log("DRY RUN: nothing written. Add --execute to write.")
        return

    if out_root.exists() and any(out_root.iterdir()):
        sys.exit(f"output folder exists and is not empty: {out_root}")
    img_out, mask_out = out_root / "merlin_data", out_root / "MerlinPlusMasks"
    img_out.mkdir(parents=True)
    mask_out.mkdir()
    n_masks = 0
    for i in out[COL_ID]:
        s, m = (image_root / f"{i}.nii.gz").resolve(), (mask_root / i).resolve()
        if a.mode == "symlink":
            (img_out / f"{i}.nii.gz").symlink_to(s)
            if m.is_dir():
                (mask_out / i).symlink_to(m, target_is_directory=True)
                n_masks += 1
        else:
            shutil.copy2(s, img_out / f"{i}.nii.gz")
            if m.is_dir():
                shutil.copytree(m, mask_out / i)
                n_masks += 1
    out.to_csv(out_root / "MerlinMini_metadata.csv", index=False)
    pd.DataFrame(dict(img_name=out[COL_ID], modality="CT", cancer_type=out["cancer_type"], host=out["host"], sex="")
                 ).to_csv(out_root / "MerlinMini_scan_meta.csv", index=False)
    log(f"wrote {len(out)} images and {n_masks} mask folders ({a.mode}) to {out_root}")
    (out_root / "sampling_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
