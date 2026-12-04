#!/usr/bin/env python3
"""Sample CancerVerseMini from CancerVerse: scans with a known primary cancer type, and tumour-free scans, 1:1.

The pipeline starts from a GIVEN cancer type (the user knows the cancer, not where the tumours are), so every scan of
the cohort needs a cancer type that does not come from the expert masks:

  tumor  : patients with at least one annotated scan (has_tumor_annotation == 1) whose ICD-10 codes name primary
           cancer of exactly one organ (table PRIMARY below). One annotated scan per patient. The cancer type is the
           coded one; the masks are never used to choose it. Two different codes for the same organ (e.g. C25.0 and
           C25.4, or C22.0 and C22.1) keep the organ as host without a cancer-specific type. Patients with only a
           metastasis code (C78 / C79), only a benign or in-situ code (D), primary cancers of two organs, or no code
           are not used.
  normal : patients whose scans all have has_tumor_annotation == 0, no icd10_code and report_clean == 1
           (m_add_CancerVerse_report_clean.py). One scan per patient, as many patients as the tumor group (1:1).
           Each scan is given a cancer type to be screened for, drawn so that the normal group has exactly the
           cancer-type distribution of the tumor group.

Columns added to the output metadata:
  group          tumor / normal
  cancer_name    plain name of the cancer
  cancer_type    knowledge-base cancer type (TCGA project) or '' when the knowledge base has only the host
  host           knowledge-base host organ of the primary (planner column 'host')
  site           site name used for the BiomedParse / VoxTell prompt (utilities/constants.py)
  cancer_source  icd10 (tumor group) or assigned (normal group)
<out-root>/CancerVerseMini_scan_meta.csv is the planner's scan list (img_name, modality, cancer_type, host, sex='').

--prefer: a metadata CSV of an earlier CancerVerseMini. A sampled patient who has a scan in it keeps that scan, so
results already computed for it can be reused. It does not change which patients are sampled.

"normal" is not pathology-verified. The sex column is never read for sampling. Default is a dry run.

Example (server):
  python m_sample_CancerVerseMini.py --prefer /data/hdd1/PanCancer/CancerVerseMini_v3_2148_2148/CancerVerseMini_dataset_metadata.csv
  python m_sample_CancerVerseMini.py --prefer <same> --execute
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

# ICD-10 prefix -> (cancer_name, cancer_type, host, site); the longest matching prefix wins.
# cancer_type '' = no cancer-specific entry in knowledge_base/tumour_prompts.yaml: the planner then uses the host with
# its generic tumour templates (as for R2Seg Uterus_Tumor_00).
PRIMARY = {
    "C15": ("esophageal cancer", "TCGA-ESCA", "esophagus", "esophagus"),
    "C16": ("gastric cancer", "TCGA-STAD", "stomach", "stomach"),
    "C17.0": ("duodenal cancer", "", "duodenum", "duodenum"),
    "C17": ("small intestine cancer", "", "small_bowel", "small bowel"),
    "C18": ("colon cancer", "TCGA-COAD", "colon", "colon"),
    "C19": ("rectosigmoid cancer", "TCGA-READ", "rectum", "rectum"),
    "C20": ("rectal cancer", "TCGA-READ", "rectum", "rectum"),
    "C22.0": ("hepatocellular carcinoma", "TCGA-LIHC", "liver", "liver"),
    "C22.1": ("intrahepatic cholangiocarcinoma", "", "liver", "liver"),
    "C22": ("liver cancer, other or unspecified", "", "liver", "liver"),
    "C23": ("gallbladder cancer", "", "gallbladder", "gallbladder"),
    "C24": ("extrahepatic bile duct cancer", "", "bile_duct", "bile duct"),
    "C25.4": ("pancreatic endocrine tumour", "", "pancreas", "pancreas"),
    "C25": ("pancreatic cancer", "TCGA-PAAD", "pancreas", "pancreas"),
    "C54": ("endometrial cancer", "TCGA-UCEC", "uterus", "uterus"),
    "C55": ("uterine cancer, unspecified", "", "uterus", "uterus"),
    "C61": ("prostate cancer", "TCGA-PRAD", "prostate", "prostate"),
    "C64": ("kidney cancer", "TCGA-KIRC", "kidney", "kidney"),
    "C65": ("renal pelvis cancer", "", "kidney", "kidney"),
    "C67": ("bladder cancer", "TCGA-BLCA", "urinary_bladder", "bladder"),
    "C74": ("adrenal cancer", "", "adrenal", "adrenal gland"),
}
CANCER_COLS = ["cancer_name", "cancer_type", "host", "site"]


def primary_of(code):
    code = code.strip().upper()
    for n in range(len(code), 2, -1):
        if code[:n] in PRIMARY:
            return PRIMARY[code[:n]]
    return None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default="/data/hdd1/PanCancer/CancerVerse/CancerVerse_dataset_metadata.csv")
    p.add_argument("--data-root", default="/data/hdd1/PanCancer/CancerVerse/CancerVerse",
                   help="folder holding the CV_xxxxxxxx case folders")
    p.add_argument("--out-root", default="/data/hdd1/PanCancer/CancerVerseMini",
                   help="cases go to <out-root>/CancerVerseMini/, metadata and report to <out-root>/")
    p.add_argument("--prefer", default=None, help="metadata CSV of an earlier CancerVerseMini whose scans are kept where possible")
    p.add_argument("--n-tumor", type=int, default=None, help="default: every eligible tumor patient")
    p.add_argument("--n-normal", type=int, default=None, help="default: the size of the tumor group")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    p.add_argument("--execute", action="store_true", help="write files (default: dry run)")
    p.add_argument("--no-disk-check", action="store_true", help="dry run only: skip the check that case folders exist")
    return p.parse_args()


def on_disk(data_root, case_id, need_seg):
    d = data_root / case_id
    if not (d / "ct.nii.gz").is_file():
        return False
    return (d / "segmentations").is_dir() if need_seg else True


def draw(df, patients, n, seed, prefer):
    """Draw n patients, then one scan per patient (a scan in prefer when the patient has one). df: eligible scans."""
    rng = np.random.default_rng(seed)
    patients = sorted(patients)
    chosen = rng.choice(len(patients), size=n, replace=False)
    by_pid = {pid: sorted(g[COL_ID]) for pid, g in df.groupby(COL_PID)}
    ids, kept = [], 0
    for i in sorted(chosen):
        scans = by_pid[patients[i]]
        pick = scans[rng.integers(len(scans))]          # always drawn, so the stream does not depend on prefer
        old = [s for s in scans if s in prefer]
        if old:
            pick, kept = old[0], kept + 1
        ids.append(pick)
    return ids, kept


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
    for c, ok in ((COL_ANN, ["0", "1", ""]), (COL_CLEAN, ["0", "1"])):
        bad = ~df[c].isin(ok)
        if bad.any():
            sys.exit(f"unexpected {c} values: {sorted(df.loc[bad, c].unique())}")
    prefer = set()
    if a.prefer:
        prefer = set(pd.read_csv(a.prefer, dtype=str, keep_default_na=False, usecols=[COL_ID])[COL_ID])

    log(f"metadata: {a.metadata}")
    log(f"scans {len(df)}, patients {df[COL_PID].nunique()}")
    blank_pids = set(df.loc[df[COL_ANN] == "", COL_PID])
    df = df[~df[COL_PID].isin(blank_pids)].copy()
    log(f"patients dropped for a blank {COL_ANN}: {len(blank_pids)}")
    df["_ann"] = df[COL_ANN] == "1"
    df["_icd"] = df[COL_ICD].str.strip() != ""
    df["_clean"] = df[COL_CLEAN] == "1"
    df["_prim"] = df[COL_ICD].map(primary_of)
    g = df.groupby(COL_PID).agg(any_ann=("_ann", "any"), any_icd=("_icd", "any"), all_clean=("_clean", "all"),
                                prims=("_prim", lambda s: sorted({x for x in s if x is not None})))
    g["n_prim"] = g["prims"].map(lambda ps: len({p[2] for p in ps}))        # number of primary organs (hosts)
    tumor_g = g[g.any_ann & (g.n_prim == 1)]
    # one code -> that cancer; several codes of one organ -> the organ as host, no cancer-specific type
    cancer_of = {pid: ps[0] if len(ps) == 1 else (" / ".join(p[0] for p in ps), "", ps[0][2], ps[0][3])
                 for pid, ps in tumor_g["prims"].items()}
    normal_pids = set(g.index[~g.any_ann & ~g.any_icd & g.all_clean])
    log(f"patients with an annotation: {int(g.any_ann.sum())}")
    log(f"  ... primary cancer of one organ coded (tumor pool): {len(tumor_g)}")
    log(f"      of which two codes for the same organ (host only): {int((tumor_g['prims'].map(len) > 1).sum())}")
    log(f"  ... primary cancers of two organs (unused): {int((g.any_ann & (g.n_prim > 1)).sum())}")
    log(f"  ... no primary cancer code (unused): {int((g.any_ann & (g.n_prim == 0)).sum())}")
    log(f"patients with no annotation, no ICD-10 code and every report clean (tumour-free pool): {len(normal_pids)}")

    tumor_df = df[df[COL_PID].isin(tumor_g.index) & df["_ann"]]
    normal_df = df[df[COL_PID].isin(normal_pids)]
    if a.no_disk_check:
        log("disk check: SKIPPED")
    else:
        if not data_root.is_dir():
            sys.exit(f"data root not found: {data_root}")
        tumor_df = tumor_df[[on_disk(data_root, i, True) for i in tumor_df[COL_ID]]]
        normal_df = normal_df[[on_disk(data_root, i, False) for i in normal_df[COL_ID]]]
    tp, npid = set(tumor_df[COL_PID]), set(normal_df[COL_PID])
    n_tumor = len(tp) if a.n_tumor is None else a.n_tumor
    n_normal = n_tumor if a.n_normal is None else a.n_normal
    log(f"eligible tumor: {len(tumor_df)} scans / {len(tp)} patients (need {n_tumor})")
    log(f"eligible normal: {len(normal_df)} scans / {len(npid)} patients (need {n_normal})")
    if len(tp) < n_tumor or len(npid) < n_normal:
        sys.exit("not enough eligible patients")

    tumor_ids, kept_t = draw(tumor_df, tp, n_tumor, a.seed, prefer)
    normal_ids, kept_n = draw(normal_df, npid, n_normal, a.seed + 1, prefer)
    if a.prefer:
        log(f"scans kept from {a.prefer}: tumor {kept_t}, normal {kept_n}")

    out = df[df[COL_ID].isin(tumor_ids + normal_ids)].drop(columns=["_ann", "_icd", "_clean", "_prim"]).copy()
    out["group"] = np.where(out[COL_ID].isin(tumor_ids), "tumor", "normal")
    out = out.sort_values(COL_ID).reset_index(drop=True)
    is_t = out["group"] == "tumor"
    tumor_cancers = [cancer_of[p] for p in out.loc[is_t, COL_PID]]
    # normal group: the tumor group's cancer types in random order (same distribution when the groups are equal in size)
    rng = np.random.default_rng(a.seed + 2)
    pool = [tumor_cancers[i] for i in rng.permutation(len(tumor_cancers))]
    n_nrm = int((~is_t).sum())
    assigned = [pool[i % len(pool)] for i in range(n_nrm)]
    for j, col in enumerate(CANCER_COLS):
        out.loc[is_t, col] = [c[j] for c in tumor_cancers]
        out.loc[~is_t, col] = [c[j] for c in assigned]
    out["cancer_source"] = np.where(is_t, "icd10", "assigned")

    nrm, tum = out[~is_t], out[is_t]
    assert len(out) == n_tumor + n_normal and out[COL_PID].is_unique, "a patient was sampled twice"
    assert (tum[COL_ANN] == "1").all() and (nrm[COL_ANN] == "0").all()
    assert (nrm[COL_ICD].str.strip() == "").all() and (nrm[COL_CLEAN] == "1").all()
    assert all(primary_of(c) is None or primary_of(c)[2] == h for c, h in zip(tum[COL_ICD], tum["host"]))

    log(f"seed {a.seed}; sampled tumor {len(tum)}, normal {len(nrm)}, total {len(out)}")
    log("cancer type by group:")
    log(pd.crosstab(out["cancer_name"], out["group"]).sort_values("tumor", ascending=False).to_string())
    log(f"scans with a knowledge-base cancer type: {int((out['cancer_type'] != '').sum())}; host only: {int((out['cancer_type'] == '').sum())}")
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
    pd.DataFrame(dict(img_name=out[COL_ID], modality="CT", cancer_type=out["cancer_type"], host=out["host"], sex="")
                 ).to_csv(out_root / "CancerVerseMini_scan_meta.csv", index=False)
    log(f"wrote {len(out)} cases ({a.mode}) to {case_root}")
    (out_root / "sampling_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
