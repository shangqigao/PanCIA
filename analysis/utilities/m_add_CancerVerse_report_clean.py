#!/usr/bin/env python3
"""Add report_clean and report_class to the CancerVerse metadata CSV.

report_clean = 1 when the radiology report gives no sign of a tumour anywhere
in the body; 0 otherwise. report_class gives the reason:

  empty                   no report text
  cancer_context          a cancer name, metastasis, cancer treatment or cancer
                          surveillance term appears at all, negated or not
                          (e.g. "no metastasis of the known HCC")
  malignant_or_suspicious an affirmed mass, tumour, malignancy or suspicion
  benign_tumour           an affirmed benign solid or cystic neoplasm
                          (haemangioma, adenoma, myoma, angiomyolipoma, IPMN ...)
  unspecified_lesion      an affirmed lesion, nodule, lymphadenopathy, wall
                          thickening or a call for further work-up
  clean                   none of the above (simple cysts are allowed)

A term counts as negated only when a negation cue comes before it in the same
sentence and the sentence has no contrast word (but, however, except ...).
Everything else counts as affirmed. The rule is deliberately conservative: it
is meant to select tumour-free scans, not to diagnose.

Only the report column is read. Default is a dry run; --execute rewrites the
CSV after saving a time-stamped backup next to it.
"""
import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

COL_REPORT = "report"
COL_ANN = "has_tumor_annotation"

ALWAYS = (r"carcinom|cancer|\bca\b(?!\.\s*\d)|\bhcc\b|\brcc\b|\bccc\b|lymphoma|melanoma|sarcoma|"
          r"myeloma|leuka?emia|metasta|chemo|radiotherap|radiation therapy|immunotherap|oncolog|"
          r"recist|\btace\b|\brfa\b|ablation|staging|recurren|remission|li-?rads|pi-?rads|"
          r"carcinoid|neuroendocrine|\bgist\b|gastrointestinal stromal|seminoma|mesothelioma")   # last line added 4 Dec 2026
MAL = (r"malignan|neoplas|tumou?r|\bmass(es)?\b|space-occupying|suspicio|suspect|"
       r"bosniak\s*(iii|iv|iif|2f|3|4)")
BEN = (r"ha?emangioma|adenoma|myoma|fibroid|angiomyolipoma|lipoma|\bfnh\b|focal nodular hyperplasia|"
       r"oncocytoma|ipmn|papillary mucinous|cystadenoma|polyp|teratoma|schwannoma|meningioma|neurofibroma")
GEN = (r"lesion|nodul|lymphadenopath|enlarged lymph|wall thickening|indeterminate|unclear|"
       r"further (evaluation|clarification|work|characteri[sz]ation|assessment)")
NEGCUE = r"\b(no|not|without|absence of|absent|free of|negative for|rules? out|ruled out|exclud\w+|nor)\b"
CONTRA = r"\b(but|however|except|although|apart from|other than|aside from|with the exception)\b"
SPLIT = r"(?<=[.;:!?\n])\s+|\n+|\s[-–—•]\s"


def affirmed(sentence, pattern):
    low = sentence.lower()
    contrast = re.search(CONTRA, low) is not None
    for m in re.finditer(pattern, low):
        if contrast or not re.search(NEGCUE, low[:m.start()]):
            return True
    return False


def classify(text):
    if not text.strip():
        return "empty"
    if re.search(ALWAYS, text.lower()):
        return "cancer_context"
    sentences = [s for s in re.split(SPLIT, text) if s.strip()]
    for name, pattern in (("malignant_or_suspicious", MAL), ("benign_tumour", BEN), ("unspecified_lesion", GEN)):
        if any(affirmed(s, pattern) for s in sentences):
            return name
    return "clean"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default="/data/hdd1/PanCancer/CancerVerse/CancerVerse_dataset_metadata.csv")
    p.add_argument("--execute", action="store_true", help="rewrite the CSV (default: dry run)")
    a = p.parse_args()
    path = Path(a.metadata)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if COL_REPORT not in df.columns:
        sys.exit(f"missing column: {COL_REPORT}")
    df["report_class"] = df[COL_REPORT].map(classify)
    df["report_clean"] = (df["report_class"] == "clean").astype(int).astype(str)

    print(f"metadata: {path}  scans {len(df)}")
    print("report_class, all scans:")
    print(df["report_class"].value_counts().to_string())
    if COL_ANN in df.columns:
        print(f"report_clean by {COL_ANN} (rows = annotation, columns = report_clean):")
        print(pd.crosstab(df[COL_ANN].replace("", "(blank)"), df["report_clean"]).to_string())
    if not a.execute:
        print("DRY RUN: nothing written. Add --execute to write.")
        return
    backup = path.with_name(f"{path.stem}.backup_{datetime.now():%Y%m%d_%H%M%S_%f}.csv")
    shutil.copy2(path, backup)
    df.to_csv(path, index=False)
    print(f"backup: {backup}")
    print(f"wrote {path} with columns report_class, report_clean")


if __name__ == "__main__":
    main()
