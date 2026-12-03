#!/usr/bin/env python3
"""Sample CancerVerseMini from CancerVerse, one scan per patient.

Groups (patient level, from the released metadata CSV):
  tumor  : patients with at least one scan where has_tumor_annotation == 1;
           one annotated scan is drawn per patient.
  normal : patients whose scans all have has_tumor_annotation == 0, no
           icd10_code on any scan AND report_clean == 1 on every scan;
           one scan is drawn per patient.
           report_clean comes from m_add_CancerVerse_report_clean.py.
Patients without an annotation who fail the code or report test are in neither group.

Default sizes (1:1): every eligible tumour-free patient is used, and the same
number of tumour patients is drawn. --n-normal and --n-tumor override this.
Patients with a blank has_tumor_annotation on any scan are excluded.

"normal" means: no tumour mask for the 13 annotated cancer types, no ICD-10
code, and no sign of a tumour in any radiology report of the patient (simple
cysts are allowed). It is not pathology-verified.

The sex column is never read for sampling (project rule); it is only carried
through unchanged in the output metadata.

Default is a dry run. Add --execute to write the dataset.

Example (server):
  python m_sample_CancerVerseMini.py            # dry run
  python m_sample_CancerVerseMini.py --execute  # symlinks
  python m_sample_CancerVerseMini.py --execute --mode copy
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COL_ID = "CancerVerse ID"
COL_PID = "Patient ID"
COL_ICD = "icd10_code"
COL_ANN = "has_tumor_annotation"
COL_CLEAN = "report_clean"
COL_PHASE = "phase"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default="/data/hdd1/PanCancer/CancerVerse/CancerVerse_dataset_metadata.csv")
    p.add_argument("--data-root", default="/data/hdd1/PanCancer/CancerVerse/CancerVerse",
                   help="folder holding the CV_xxxxxxxx case folders")
    p.add_argument("--out-root", default="/data/hdd1/PanCancer/CancerVerseMini",
                   help="cases go to <out-root>/CancerVerseMini/, metadata and report to <out-root>/")
    p.add_argument("--n-normal", type=int, default=None, help="default: every eligible tumour-free patient")
    p.add_argument("--n-tumor", type=int, default=None, help="default: the size of the tumour-free group")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    p.add_argument("--execute", action="store_true", help="write files (default: dry run)")
    p.add_argument("--no-disk-check", action="store_true",
                   help="dry run only: skip the check that case folders exist")
    return p.parse_args()


def on_disk(data_root, case_id, need_seg):
    d = data_root / case_id
    if not (d / "ct.nii.gz").is_file():
        return False
    return (d / "segmentations").is_dir() if need_seg else True


def draw(df, patients, n, seed):
    """Draw n patients, then one scan per patient. df holds eligible scans only."""
    rng = np.random.default_rng(seed)
    patients = sorted(patients)
    chosen = rng.choice(len(patients), size=n, replace=False)
    by_pid = {pid: sorted(g[COL_ID]) for pid, g in df.groupby(COL_PID)}
    ids = []
    for i in sorted(chosen):
        scans = by_pid[patients[i]]
        ids.append(scans[rng.integers(len(scans))])
    return ids


def main():
    a = parse_args()
    if a.execute and a.no_disk_check:
        sys.exit("--no-disk-check is only allowed in a dry run")
    data_root, out_root = Path(a.data_root), Path(a.out_root)
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    df = pd.read_csv(a.metadata, dtype=str, keep_default_na=False)
    for c in (COL_ID, COL_PID, COL_ICD, COL_ANN, COL_CLEAN):
        if c not in df.columns:
            sys.exit(f"missing column: {c}" + (" (run m_add_CancerVerse_report_clean.py first)" if c == COL_CLEAN else ""))
    if df[COL_ID].duplicated().any():
        sys.exit("duplicate CancerVerse IDs in metadata")
    bad = ~df[COL_ANN].isin(["0", "1", ""])
    if bad.any():
        sys.exit(f"unexpected {COL_ANN} values: {sorted(df.loc[bad, COL_ANN].unique())}")

    log(f"metadata: {a.metadata}")
    log(f"scans {len(df)}, patients {df[COL_PID].nunique()}")

    # Patient-level groups, defined on ALL metadata rows (not only those on disk).
    blank_pids = set(df.loc[df[COL_ANN] == "", COL_PID])
    df = df[~df[COL_PID].isin(blank_pids)].copy()
    log(f"patients dropped for a blank {COL_ANN}: {len(blank_pids)}")
    df["_ann"] = df[COL_ANN] == "1"
    df["_icd"] = df[COL_ICD].str.strip() != ""
    bad = ~df[COL_CLEAN].isin(["0", "1"])
    if bad.any():
        sys.exit(f"unexpected {COL_CLEAN} values: {sorted(df.loc[bad, COL_CLEAN].unique())}")
    df["_clean"] = df[COL_CLEAN] == "1"
    g = df.groupby(COL_PID).agg(any_ann=("_ann", "any"), any_icd=("_icd", "any"), all_clean=("_clean", "all"))
    tumor_pids = set(g.index[g.any_ann])
    normal_pids = set(g.index[~g.any_ann & ~g.any_icd & g.all_clean])
    log(f"patients with an annotation: {len(tumor_pids)}")
    log(f"patients with no annotation: {int((~g.any_ann).sum())}")
    log(f"  ... and no ICD-10 code: {int((~g.any_ann & ~g.any_icd).sum())}")
    log(f"  ... and every report clean (tumour-free pool): {len(normal_pids)}")

    # Eligible scans.
    tumor_df = df[df[COL_PID].isin(tumor_pids) & df["_ann"]]
    normal_df = df[df[COL_PID].isin(normal_pids)]
    if a.no_disk_check:
        log("disk check: SKIPPED")
    else:
        if not data_root.is_dir():
            sys.exit(f"data root not found: {data_root}")
        tumor_df = tumor_df[[on_disk(data_root, i, True) for i in tumor_df[COL_ID]]]
        normal_df = normal_df[[on_disk(data_root, i, False) for i in normal_df[COL_ID]]]
    tp, npid = set(tumor_df[COL_PID]), set(normal_df[COL_PID])
    if a.n_normal is None:
        a.n_normal = len(npid)
    if a.n_tumor is None:
        a.n_tumor = a.n_normal
    log(f"eligible tumor: {len(tumor_df)} scans / {len(tp)} patients (need {a.n_tumor})")
    log(f"eligible normal: {len(normal_df)} scans / {len(npid)} patients (need {a.n_normal})")
    if len(tp) < a.n_tumor or len(npid) < a.n_normal:
        sys.exit("not enough eligible patients")

    tumor_ids = draw(tumor_df, tp, a.n_tumor, a.seed)
    normal_ids = draw(normal_df, npid, a.n_normal, a.seed + 1)

    out = df[df[COL_ID].isin(tumor_ids + normal_ids)].drop(columns=["_ann", "_icd", "_clean"]).copy()
    out["group"] = np.where(out[COL_ID].isin(tumor_ids), "tumor", "normal")
    out = out.sort_values(COL_ID)
    assert len(out) == a.n_tumor + a.n_normal
    assert out[COL_PID].is_unique, "a patient was sampled twice"
    assert (out.loc[out.group == "tumor", COL_ANN] == "1").all()
    assert (out.loc[out.group == "normal", COL_ANN] == "0").all()
    assert (out.loc[out.group == "normal", COL_ICD].str.strip() == "").all()
    assert (out.loc[out.group == "normal", COL_CLEAN] == "1").all()

    log(f"seed {a.seed}; sampled tumor {len(tumor_ids)}, normal {len(normal_ids)}, total {len(out)}")
    if COL_PHASE in out.columns:
        log("phase by group:")
        log(pd.crosstab(out[COL_PHASE].replace("", "(missing)"), out["group"]).to_string())

    if not a.execute:
        log("DRY RUN: nothing written. Add --execute to write.")
        return

    case_root = out_root / "CancerVerseMini"
    if out_root.exists() and any(out_root.iterdir()):
        sys.exit(f"output folder exists and is not empty: {out_root}")
    case_root.mkdir(parents=True)
    for i in out[COL_ID]:
        src, dst = (data_root / i).resolve(), case_root / i
        if a.mode == "symlink":
            dst.symlink_to(src, target_is_directory=True)
        else:
            shutil.copytree(src, dst)
    out.to_csv(out_root / "CancerVerseMini_dataset_metadata.csv", index=False)
    log(f"wrote {len(out)} cases ({a.mode}) to {case_root}")
    (out_root / "sampling_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
