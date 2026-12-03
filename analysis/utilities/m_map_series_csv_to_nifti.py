"""Map a per-series metadata CSV onto converted NIfTI paths.

A NIfTI path is expected to end with

    <AnonPatientID>_<AnonStudyID>_<...>/<SeriesNumber>_<...>/<name>.nii.gz

e.g. ``9723_04053_QL3446A_CT/002_AbdoPelvis__5_0__B31s/AbdoPelvis_Contrast_2.nii.gz``
gives AnonPatientID=9723, AnonStudyID=4053, SeriesNumber=2. These three keys
are joined to the CSV (left join on the NIfTI list, all CSV columns kept).

Output: <save_dir>/<dataset>_nifti_series_metadata.csv

Example:
    python m_map_series_csv_to_nifti.py \
        --nifti_json /path/OV04_endometriosis_included_nifti.json \
        --csv_path /path/series_metadata.csv \
        --save_dir /path/out --dataset OV04_endometriosis
"""
import argparse
import json
import logging
import pathlib
import re
import sys

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

KEY_NAMES = ["AnonPatientID", "AnonStudyID", "SeriesNumber"]


def normalise_key(value):
    """Return a canonical string key: integers lose leading zeros and '.0'."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "na", "<na>"}:
        return None
    if re.fullmatch(r"[+-]?\d+", text):
        return str(int(text))
    if re.fullmatch(r"[+-]?\d+\.0*", text):
        return str(int(float(text)))
    return text


def parse_nifti_path(nifti_path):
    """Extract (AnonPatientID, AnonStudyID, SeriesNumber) from a NIfTI path."""
    path = pathlib.PurePosixPath(str(nifti_path))
    if len(path.parts) < 3:
        return None, None, None
    series_folder = path.parent.name
    study_folder = path.parent.parent.name

    study_parts = study_folder.split("_")
    if len(study_parts) < 2:
        return None, None, None
    patient_id = normalise_key(study_parts[0])
    study_id = normalise_key(study_parts[1])

    match = re.match(r"^(\d+)", series_folder)
    series_number = normalise_key(match.group(1)) if match else None
    return patient_id, study_id, series_number


def build_nifti_table(nifti_json):
    with open(nifti_json, "r") as f:
        data = json.load(f)

    rows = []
    for status, key in (("included", "included nifti"), ("excluded", "excluded nifti")):
        for nifti_path in data.get(key, []):
            patient_id, study_id, series_number = parse_nifti_path(nifti_path)
            rows.append({
                "nifti_path": nifti_path,
                "nifti_status": status,
                "AnonPatientID": patient_id,
                "AnonStudyID": study_id,
                "SeriesNumber": series_number,
            })
    return pd.DataFrame(
        rows, columns=["nifti_path", "nifti_status"] + KEY_NAMES
    )


def load_csv(csv_path, key_cols):
    csv = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    csv.columns = [str(c).strip() for c in csv.columns]
    missing = [c for c in key_cols if c not in csv.columns]
    if missing:
        raise ValueError(
            f"CSV is missing key column(s) {missing}. Available: {list(csv.columns)}"
        )

    join_cols = [f"_key_{name}" for name in KEY_NAMES]
    for join_col, col in zip(join_cols, key_cols):
        csv[join_col] = csv[col].map(normalise_key)

    has_keys = csv[join_cols].notna().all(axis=1)
    n_no_keys = int((~has_keys).sum())
    if n_no_keys:
        logger.warning("%d CSV row(s) have an empty key and are ignored", n_no_keys)
    csv = csv[has_keys].copy()

    duplicated = csv.duplicated(subset=join_cols, keep=False)
    n_dup = int(duplicated.sum())
    if n_dup:
        examples = (
            csv.loc[duplicated, join_cols].drop_duplicates().head(10).values.tolist()
        )
        raise ValueError(
            f"{n_dup} CSV rows share the same (AnonPatientID, AnonStudyID, "
            f"SeriesNumber); the keys must be unique. First duplicated keys: {examples}"
        )
    return csv, join_cols


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--nifti_json', required=True, type=str,
                        help="JSON written by m_dicom2nii.py (included/excluded nifti)")
    parser.add_argument('--csv_path', '--csv', required=True, type=str,
                        help="Per-series metadata CSV")
    parser.add_argument('--save_dir', required=True, type=str)
    parser.add_argument('--dataset', default="OV04", type=str)
    parser.add_argument('--patient_col', default="AnonPatientID", type=str)
    parser.add_argument('--study_col', default="AnonStudyID", type=str)
    parser.add_argument('--series_col', default="SeriesNumber", type=str)
    args = parser.parse_args()

    key_cols = [args.patient_col, args.study_col, args.series_col]

    nifti = build_nifti_table(args.nifti_json)
    try:
        csv, join_cols = load_csv(args.csv_path, key_cols)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)

    for join_col, name in zip(join_cols, KEY_NAMES):
        nifti[join_col] = nifti[name]

    # the keys parsed from the path are reported; the CSV copies are dropped
    csv_payload = csv.drop(columns=key_cols)
    clashes = [c for c in csv_payload.columns if c in nifti.columns and c not in join_cols]
    csv_payload = csv_payload.rename(columns={c: f"{c}_csv" for c in clashes})

    merged = nifti.merge(csv_payload, how="left", on=join_cols, indicator=True)
    merged.insert(
        len(["nifti_path", "nifti_status"] + KEY_NAMES),
        "matched",
        merged["_merge"] == "both",
    )
    merged = merged.drop(columns=join_cols + ["_merge"])
    assert len(merged) == len(nifti), "join changed the number of NIfTI rows"

    save_dir = pathlib.Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{args.dataset}_nifti_series_metadata.csv"
    merged.to_csv(save_path, index=False)

    n_unparsed = int(nifti[KEY_NAMES].isna().any(axis=1).sum())
    for status in ("included", "excluded"):
        sub = merged[merged["nifti_status"] == status]
        logger.info(
            "%s nifti: %d, matched %d, unmatched %d",
            status, len(sub), int(sub["matched"].sum()), int((~sub["matched"]).sum()),
        )
    logger.info("NIfTI paths whose keys could not be parsed: %d", n_unparsed)
    logger.info("CSV rows with usable keys: %d", len(csv))
    logger.info("Saved %s", save_path)
