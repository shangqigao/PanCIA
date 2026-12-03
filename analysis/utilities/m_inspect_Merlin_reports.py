#!/usr/bin/env python3
"""First look at the Merlin tables: can clean (tumour-free) reports be located?

Prints structure and aggregate counts only: no report text, no identifiers.
Read-only; writes nothing.

  1. every CSV / XLSX table in the Merlin folder: shape, columns, fill rate,
     number of distinct values, value counts of low-cardinality columns;
  2. which columns hold scan identifiers (overlap with merlin_data file names
     and with the MerlinPlusMasks case folders);
  3. free-text columns: length, and the report classes of
     m_add_CancerVerse_report_clean.classify (same rule as CancerVerse), per
     column and for all text columns joined, split by MerlinPlus mask presence.

Example (server):
  python m_inspect_Merlin_reports.py
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_add_CancerVerse_report_clean import classify  # noqa: E402

LOW_CARD = 12      # print value counts up to this many distinct values
TEXT_MEDIAN = 80   # a column is free text when its median length exceeds this


def describe(name, df, scan_ids, mask_ids):
    print(f"\n=== {name}: {df.shape[0]} rows x {df.shape[1]} columns")
    text_cols, id_cols = [], []
    for c in df.columns:
        s = df[c]
        filled = s.notna() & (s.astype(str).str.strip() != "")
        v = s[filled].astype(str)
        nun = v.nunique()
        med = v.str.len().median() if len(v) else 0
        line = f"  - {c!r}: filled {int(filled.sum())}/{len(s)}, distinct {nun}, median length {med:.0f}"
        if med > TEXT_MEDIAN:
            text_cols.append(c)
            q = v.str.len().quantile([0.1, 0.5, 0.9]).round().astype(int).tolist()
            line += f"  [free text; length 10/50/90%: {q}]"
        else:
            ids = set(v.str.replace(r"\.nii\.gz$", "", regex=True))
            a, b = len(ids & scan_ids), len(ids & mask_ids)
            if a or b:
                id_cols.append(c)
                line += f"  [identifier: {a} match merlin_data files, {b} match MerlinPlusMasks folders]"
            elif nun <= LOW_CARD:
                line += "  values: " + ", ".join(f"{k}={n}" for k, n in v.value_counts().items())
        print(line)
    return text_cols, id_cols


def classify_text(name, df, text_cols, id_cols, mask_ids):
    if not text_cols:
        return
    work = {c: df[c].fillna("").astype(str) for c in text_cols}
    if len(text_cols) > 1:
        work["ALL TEXT COLUMNS JOINED"] = pd.Series([" \n".join(t) for t in zip(*work.values())], index=df.index)
    has_mask = None
    if id_cols:
        ids = df[id_cols[0]].astype(str).str.replace(r"\.nii\.gz$", "", regex=True)
        has_mask = ids.isin(mask_ids).map({True: "has MerlinPlus mask", False: "no mask"})
    for c, s in work.items():
        cls = s.map(classify)
        print(f"\n--- {name} / {c}: report class")
        if has_mask is None:
            print(cls.value_counts().to_string())
        else:
            print(pd.crosstab(cls, has_mask, margins=True).to_string())
    if id_cols:
        key = df[id_cols[0]].astype(str)
        print(f"\n  rows per identifier in {id_cols[0]!r}: max {int(key.value_counts().max())}, "
              f"identifiers with more than one row {int((key.value_counts() > 1).sum())}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="/data/hdd1/PanCancer/Merlin/merlinabdominalctdataset")
    p.add_argument("--masks", default="/data/hdd1/PanCancer/Merlin/MerlinPlus/MerlinPlusMasks")
    a = p.parse_args()
    root, masks = Path(a.root), Path(a.masks)

    data = root / "merlin_data"
    scan_ids = {re.sub(r"\.nii\.gz$", "", f.name) for f in data.iterdir()} if data.is_dir() else set()
    mask_ids = {d.name for d in masks.iterdir() if d.is_dir()} if masks.is_dir() else set()
    print(f"merlin_data files: {len(scan_ids)}; MerlinPlusMasks folders: {len(mask_ids)}; "
          f"mask folders with an image: {len(scan_ids & mask_ids)}")

    tables = {}
    for f in sorted(root.glob("*.csv")):
        tables[f.name] = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""])
    for f in sorted(root.glob("*.xlsx")):
        for sheet, df in pd.read_excel(f, sheet_name=None, dtype=str).items():
            tables[f"{f.name} [{sheet}]"] = df
    if not tables:
        sys.exit(f"no CSV or XLSX table in {root}")
    for name, df in tables.items():
        text_cols, id_cols = describe(name, df, scan_ids, mask_ids)
        classify_text(name, df, text_cols, id_cols, mask_ids)


if __name__ == "__main__":
    main()
