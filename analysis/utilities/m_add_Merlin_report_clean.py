#!/usr/bin/env python3
"""Add report-based tumour-free columns to the Merlin longitudinal metadata CSV.

Reads the Findings column of reports_final.xlsx and adds to the metadata:

  report_class, report_clean   whole report, rule C (1 = clean)
  organ_<name>                 one column per organ section of the report:
                               clean / not_clean / absent / '' (no such section)

Rule C = the CancerVerse rule (m_add_CancerVerse_report_clean.classify) plus
three Merlin classes, needed because Merlin reports describe tumours with
other words:

  thickening_or_heterogeneous  affirmed thickening, necrotic, implant,
                               heterogeneous enhancement / appearance
  cancer_surgery               resection of an organ that usually means cancer
  hypodensity                  any affirmed hypodensity, low-attenuation or
                               hyperenhancing focus, or "too small to characterize"

Organ columns (site-level evidence). Merlin reports have fixed sections
("Liver and biliary tree: ...", "Spleen: ..."). An organ is
  clean      when its section is clean under rule C and no sentence elsewhere
             in the report that names the organ is not clean;
  absent     when the section says the organ is surgically absent;
  not_clean  otherwise;
  ''         when the report has no such section.
An organ can be clean in a report that is not clean as a whole.

Only the report text is read; the sex column is never used. Default is a dry
run; --execute rewrites the metadata CSV after a time-stamped backup.
"""
import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_add_CancerVerse_report_clean as base  # noqa: E402

COL_SCAN_META = "Encrypted Accession Number"
COL_SCAN_REP = "study id"
COL_TEXT = "Findings"
COL_ANN = "has_tumor_annotation"

EXTRA = (
    ("thickening_or_heterogeneous",
     r"thicken|necrotic|implant|heterogen\w* (enhanc|appear|mass|uter|prostat|attenuat)|"
     r"enlarged (and heterogeneous )?uterus|filling defect in the (bladder|stomach|esophag|colon)"),
    ("cancer_surgery",
     r"(esophag|oesophag|gastr|prostat|nephr|nephroureter|colect|hemicolect|mastect|pancreat|cystect|"
     r"hepatect|lobect|adrenal|splen)\w*ectomy|whipple|(partial|radical|total) (nephrectomy|gastrectomy|cystectomy)"),
    ("hypodensity",
     r"hypodens|hypoattenuat|low[- ](density|attenuation)|hyperenhanc|hypoenhanc|too small to"),
)

# section header -> alternatives as they appear before a colon
SECTIONS = {
    "lower_thorax": r"lower thorax|lower chest|lung bases",
    "liver": r"liver and biliary tree|liver and biliary system|hepatobiliary|liver",
    "gallbladder": r"gallbladder",
    "spleen": r"spleen",
    "pancreas": r"pancreas",
    "adrenal": r"adrenal glands?|adrenals",
    "kidney": r"kidneys and ureters|kidneys",
    "gi": r"gastrointestinal tract|gi tract|bowel",
    "peritoneum": r"peritoneal cavity|peritoneum",
    "bladder": r"urinary bladder|bladder",
    "prostate": r"prostate and seminal vesicles|prostate",
    "uterus": r"uterus and ovaries|uterus",
    "ovaries": r"ovaries",
    "vasculature": r"vasculature",
    "lymph_nodes": r"lymph nodes",
    "abdominal_wall": r"abdominal wall",
    "musculoskeletal": r"musculoskeletal",
    "impression": r"impression",
}
# organs reported as columns, with the words that name them elsewhere in the report
ORGANS = {
    "liver": r"liver|hepat",
    "gallbladder": r"gallbladder|cholecyst",
    "spleen": r"spleen|splen",
    "pancreas": r"pancrea",
    "adrenal": r"adrenal",
    "kidney": r"kidney|(?<!ad)renal|ureter",
    "gi": r"stomach|gastr|duoden|esophag|oesophag|bowel|colon|rect|sigmoid|cec|ile(um|al)|jejun|append",
    "bladder": r"(?<!gall)bladder|vesic",
    "prostate": r"prostat|seminal",
    "uterus": r"uter|endometri|myometri|cervi",
    "lymph_nodes": r"lymph|nod(e|al)",
}
ABSENT = r"surgically absent|is absent|\babsent\b|status post \w*ectomy|post[- ]?\w*ectomy|\w+ectomy"
HEADER = re.compile(r"(?<![A-Za-z])(?:" + "|".join(f"(?P<{k}>{v})" for k, v in SECTIONS.items()) + r")\s*:", re.I)


def classify(text):
    """Rule C for a whole report or a section."""
    c = base.classify(text)
    if c != "clean":
        return c
    sentences = [s for s in re.split(base.SPLIT, text) if s.strip()]
    for name, pattern in EXTRA:
        if any(base.affirmed(s, pattern) for s in sentences):
            return name
    return "clean"


def split_sections(text):
    """Return {section: text}; the first match of each header wins."""
    hits = [(m.start(), m.end(), m.lastgroup) for m in HEADER.finditer(text)]
    out = {}
    for i, (start, end, name) in enumerate(hits):
        stop = hits[i + 1][0] if i + 1 < len(hits) else len(text)
        out.setdefault(name, []).append((start, stop, text[end:stop].strip()))
    return out


def organ_status(text):
    sections = split_sections(text)
    status = {}
    for organ, words in ORGANS.items():
        parts = sections.get(organ)
        if not parts or not any(p[2] for p in parts):
            status[organ] = ""
            continue
        own = " ".join(p[2] for p in parts)
        if re.search(ABSENT, own.lower()) and organ in ("gallbladder", "spleen", "uterus", "prostate", "bladder", "kidney", "adrenal"):
            status[organ] = "absent"
            continue
        if classify(own) != "clean":
            status[organ] = "not_clean"
            continue
        # sentences outside the organ's own section that name the organ
        outside = text
        for start, stop, _ in sorted(parts, reverse=True):
            outside = outside[:start] + " " + outside[stop:]
        named = [s for s in re.split(base.SPLIT, outside) if re.search(words, s.lower())]
        status[organ] = "clean" if all(classify(s) == "clean" for s in named) else "not_clean"
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default="/data/hdd1/PanCancer/Merlin/MerlinPlus/merlin_longitudinal_metadata.csv")
    p.add_argument("--reports", default="/data/hdd1/PanCancer/Merlin/merlinabdominalctdataset/reports_final.xlsx")
    p.add_argument("--execute", action="store_true", help="rewrite the metadata CSV (default: dry run)")
    a = p.parse_args()
    path = Path(a.metadata)
    meta = pd.read_csv(path, dtype=str, keep_default_na=False)
    rep = pd.read_excel(a.reports, dtype=str)
    for df, cols, what in ((meta, (COL_SCAN_META,), "metadata"), (rep, (COL_SCAN_REP, COL_TEXT), "reports")):
        for c in cols:
            if c not in df.columns:
                sys.exit(f"missing column in {what}: {c}")
    rep[COL_TEXT] = rep[COL_TEXT].fillna("")
    rep["report_class"] = rep[COL_TEXT].map(classify)
    organs = pd.DataFrame([organ_status(t) for t in rep[COL_TEXT]], index=rep.index).add_prefix("organ_")
    rep = pd.concat([rep[[COL_SCAN_REP, "report_class"]], organs], axis=1)

    # a scan with several report rows is clean only if every row is clean
    def merge_rows(g):
        row = {"report_class": "clean" if (g["report_class"] == "clean").all() else g.loc[g["report_class"] != "clean", "report_class"].iloc[0]}
        for c in organs.columns:
            v = set(g[c])
            row[c] = v.pop() if len(v) == 1 else ("not_clean" if "not_clean" in v else sorted(v)[-1])
        return pd.Series(row)
    dup = rep[COL_SCAN_REP].duplicated(keep=False)
    merged = pd.DataFrame({k: merge_rows(g) for k, g in rep[dup].groupby(COL_SCAN_REP)}).T
    rep = pd.concat([rep[~dup].set_index(COL_SCAN_REP), merged])

    new_cols = ["report_class", "report_clean"] + list(organs.columns)
    meta = meta.drop(columns=[c for c in new_cols if c in meta.columns])
    meta = meta.join(rep, on=COL_SCAN_META)
    meta["report_class"] = meta["report_class"].fillna("empty")
    meta["report_clean"] = (meta["report_class"] == "clean").astype(int).astype(str)
    meta[list(organs.columns)] = meta[list(organs.columns)].fillna("")
    meta = meta[[c for c in meta.columns if c not in new_cols] + new_cols]

    print(f"metadata: {path}  scans {len(meta)}; report rows {len(rep)}")
    print("report_class:")
    print(meta["report_class"].value_counts().to_string())
    if COL_ANN in meta.columns:
        print(f"report_clean by {COL_ANN} (rows = annotation, columns = report_clean):")
        print(pd.crosstab(meta[COL_ANN], meta["report_clean"]).to_string())
    print("organ columns ('' = no such section):")
    print(pd.DataFrame({c[6:]: meta[c].replace("", "(none)").value_counts() for c in organs.columns}).fillna(0).astype(int).T.to_string())
    if not a.execute:
        print("DRY RUN: nothing written. Add --execute to write.")
        return
    backup = path.with_name(f"{path.stem}.backup_{datetime.now():%Y%m%d_%H%M%S_%f}.csv")
    shutil.copy2(path, backup)
    meta.to_csv(path, index=False)
    print(f"backup: {backup}")
    print(f"wrote {path} with columns: {', '.join(new_cols)}")


if __name__ == "__main__":
    main()
