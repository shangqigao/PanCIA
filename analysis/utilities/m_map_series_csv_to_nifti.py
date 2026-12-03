"""Map a per-series metadata CSV onto converted NIfTI paths.

A NIfTI path is expected to end with

    <AnonPatientID>_<AnonStudyID>_<...>/<SeriesNumber>_<...>/<name>.nii.gz

e.g. ``9723_04053_QL3446A_CT/002_AbdoPelvis__5_0__B31s/AbdoPelvis_Contrast_2.nii.gz``
gives AnonPatientID=9723, AnonStudyID=4053, SeriesNumber=2. These three keys
are joined to the CSV (left join on the NIfTI list, all CSV columns kept).
CSV rows sharing the three keys are separated by modality, then by series
description (compared with the series folder name); a NIfTI that still has
several candidate rows is written as ``ambiguous`` with empty CSV columns.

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


def sanitise(text):
    """Folder-name form of a description: non-alphanumerics act as separators."""
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")


def parse_nifti_path(nifti_path):
    """Extract keys, modality and series-folder description from a NIfTI path."""
    empty = {name: None for name in KEY_NAMES}
    empty.update({"_modality": None, "_desc": None})
    path = pathlib.PurePosixPath(str(nifti_path))
    if len(path.parts) < 3:
        return empty
    series_folder = path.parent.name
    study_folder = path.parent.parent.name

    study_parts = study_folder.split("_")
    if len(study_parts) < 2:
        return empty
    match = re.match(r"^(\d+)_?(.*)$", series_folder)
    return {
        "AnonPatientID": normalise_key(study_parts[0]),
        "AnonStudyID": normalise_key(study_parts[1]),
        "SeriesNumber": normalise_key(match.group(1)) if match else None,
        "_modality": study_parts[-1].upper() if len(study_parts) > 2 else None,
        "_desc": sanitise(match.group(2)) if match else None,
    }


def build_nifti_table(nifti_json):
    with open(nifti_json, "r") as f:
        data = json.load(f)

    rows = []
    for status, key in (("included", "included nifti"), ("excluded", "excluded nifti")):
        for nifti_path in data.get(key, []):
            row = {"nifti_path": nifti_path, "nifti_status": status}
            row.update(parse_nifti_path(nifti_path))
            rows.append(row)
    return pd.DataFrame(
        rows, columns=["nifti_path", "nifti_status"] + KEY_NAMES + ["_modality", "_desc"]
    )


def load_csv(csv_path, key_cols):
    csv = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    csv.columns = [str(c).strip() for c in csv.columns]
    missing = [c for c in key_cols if c not in csv.columns]
    if missing:
        raise ValueError(
            f"CSV is missing key column(s) {missing}. Available: {list(csv.columns)}"
        )

    n_rows = len(csv)
    csv = csv.drop_duplicates().reset_index(drop=True)
    if len(csv) < n_rows:
        logger.info("Dropped %d fully identical CSV row(s)", n_rows - len(csv))

    join_cols = [f"_key_{name}" for name in KEY_NAMES]
    for join_col, col in zip(join_cols, key_cols):
        csv[join_col] = csv[col].map(normalise_key)

    has_keys = csv[join_cols].notna().all(axis=1)
    n_no_keys = int((~has_keys).sum())
    if n_no_keys:
        logger.warning("%d CSV row(s) have an empty key and are ignored", n_no_keys)
    csv = csv[has_keys].reset_index(drop=True)
    return csv, join_cols


def report_duplicates(csv, join_cols):
    """Log which CSV columns differ inside groups that share the three keys."""
    duplicated = csv.duplicated(subset=join_cols, keep=False)
    if not duplicated.any():
        return
    groups = csv[duplicated].groupby(join_cols, sort=False)
    logger.info(
        "%d CSV rows in %d groups share the three keys",
        int(duplicated.sum()), groups.ngroups,
    )
    payload = [c for c in csv.columns if c not in join_cols]
    differing = (groups[payload].nunique(dropna=False) > 1).sum()
    differing = differing[differing > 0].sort_values(ascending=False)
    logger.info(
        "Columns that differ inside those groups (column: number of groups): %s",
        differing.to_dict(),
    )


def choose_csv_row(nifti_row, candidates, csv, modality_col, desc_col):
    """Return (csv index or None, status) for one NIfTI among CSV candidates."""
    if len(candidates) == 0:
        return None, "unmatched"
    if len(candidates) == 1:
        return candidates[0], "matched"

    if modality_col and nifti_row["_modality"]:
        kept = [
            i for i in candidates
            if nifti_row["_modality"] in re.split(r"[\\,;|/ ]+", csv.at[i, modality_col].upper())
        ]
        if len(kept) == 1:
            return kept[0], "matched_by_modality"
        if kept:
            candidates = kept
    if desc_col and nifti_row["_desc"] is not None:
        kept = [i for i in candidates if sanitise(csv.at[i, desc_col]) == nifti_row["_desc"]]
        if len(kept) == 1:
            return kept[0], "matched_by_description"
    return None, "ambiguous"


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
    parser.add_argument('--modality_col', default="Modality", type=str,
                        help="CSV column used to separate rows sharing the three keys")
    parser.add_argument('--description_col', default="SeriesDescription", type=str,
                        help="CSV column compared with the series folder name")
    args = parser.parse_args()

    key_cols = [args.patient_col, args.study_col, args.series_col]

    nifti = build_nifti_table(args.nifti_json)
    try:
        csv, join_cols = load_csv(args.csv_path, key_cols)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)
    report_duplicates(csv, join_cols)

    tie_cols = {}
    for name, col in (("modality", args.modality_col), ("description", args.description_col)):
        tie_cols[name] = col if col in csv.columns else None
        if tie_cols[name] is None:
            logger.warning(
                "CSV has no column '%s'; %s is not used to separate duplicated keys",
                col, name,
            )

    candidates_by_key = csv.groupby(join_cols, sort=False).indices
    csv_patients = set(csv[join_cols[0]])
    csv_studies = set(zip(csv[join_cols[0]], csv[join_cols[1]]))
    study_descs = {}
    if tie_cols["description"]:
        for patient, study, desc in zip(
            csv[join_cols[0]], csv[join_cols[1]], csv[tie_cols["description"]]
        ):
            study_descs.setdefault((patient, study), set()).add(sanitise(desc))
    n_description_in_study = 0
    n_unmatched_series_by_modality = {}
    chosen, statuses, n_candidates = [], [], []
    for _, row in nifti.iterrows():
        key = tuple(row[name] for name in KEY_NAMES)
        parsed = not any(pd.isna(k) for k in key)
        candidates = list(candidates_by_key.get(key, [])) if parsed else []
        index, status = choose_csv_row(
            row, candidates, csv, tie_cols["modality"], tie_cols["description"]
        )
        if status == "unmatched" and parsed:
            # say at which level the keys stop agreeing with the CSV
            if key[0] not in csv_patients:
                status = "unmatched_patient"
            elif key[:2] not in csv_studies:
                status = "unmatched_study"
            else:
                status = "unmatched_series"
                n_unmatched_series_by_modality[row["_modality"]] = (
                    n_unmatched_series_by_modality.get(row["_modality"], 0) + 1
                )
                if row["_desc"] in study_descs.get(key[:2], ()):
                    n_description_in_study += 1
        chosen.append(-1 if index is None else index)
        statuses.append(status)
        n_candidates.append(len(candidates))

    # the keys parsed from the path are reported; the CSV copies are dropped
    out = nifti[["nifti_path", "nifti_status"] + KEY_NAMES].copy()
    out["matched"] = [s.startswith("matched") for s in statuses]
    out["match_status"] = statuses
    out["n_csv_candidates"] = n_candidates

    csv_payload = csv.drop(columns=key_cols + join_cols)
    csv_payload = csv_payload.rename(
        columns={c: f"{c}_csv" for c in csv_payload.columns if c in out.columns}
    )
    picked = csv_payload.reindex(chosen).reset_index(drop=True)
    merged = pd.concat([out.reset_index(drop=True), picked], axis=1)

    save_dir = pathlib.Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{args.dataset}_nifti_series_metadata.csv"
    merged.to_csv(save_path, index=False)

    for status in ("included", "excluded"):
        counts = merged.loc[merged["nifti_status"] == status, "match_status"]
        logger.info("%s nifti: %d, %s", status, len(counts), counts.value_counts().to_dict())
    logger.info(
        "unmatched_series by modality: %s; of these, %d have their folder "
        "description present in the same CSV study under another SeriesNumber",
        n_unmatched_series_by_modality, n_description_in_study,
    )
    n_unparsed = int(nifti[KEY_NAMES].isna().any(axis=1).sum())
    logger.info("NIfTI paths whose keys could not be parsed: %d", n_unparsed)
    logger.info("CSV rows with usable keys: %d", len(csv))
    logger.info("Saved %s", save_path)
