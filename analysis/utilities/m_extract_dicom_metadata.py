"""Extract DICOM header metadata for every converted NIfTI.

Two sources are supported:

* ``--tar_dir`` (extracted DICOM no longer on disk): the archives
  ``<study folder>.tar`` are searched recursively under this directory and the
  headers are read straight from the archive; nothing is extracted. The study
  folder is the NIfTI path component named like an archive
  (e.g. ``9723_04053_QL3446A_CT``), the series is the path below it.
* ``--path_replace OLD NEW`` (same, without searching): OLD is replaced by NEW
  in the NIfTI path and ``<study folder>.tar`` is expected at that place, e.g.
  ``--path_replace PanCancer/OV04_endometriosis_NIFTI OV04``.
* default: the extracted series folder, found by reversing the path rule of
  m_dicom2nii.py: ``/<dataset>_NIFTI/`` -> ``/<dataset>/``.

One DICOM file per series is read (header only); with ``--all_files`` every
file is read to get the earliest acquisition time and to check that the
series holds a single SeriesInstanceUID.

Output: <save_dir>/<dataset>_nifti_dicom_metadata.csv, one row per NIfTI,
with the study date and each patient's imaging timeline
(study_index, days_from_baseline, is_baseline).

Names, birth dates and addresses are not read.

Example:
    python m_extract_dicom_metadata.py \
        --nifti_json /path/OV04_endometriosis_included_nifti.json \
        --dataset OV04_endometriosis --save_dir /path/out \
        --tar_dir /path/to/folder_with_tar_archives
"""
import argparse
import json
import logging
import pathlib
import re
import tarfile

import joblib
import pandas as pd
import pydicom

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

KEY_NAMES = ["AnonPatientID", "AnonStudyID", "SeriesNumber_path"]

TAGS = [
    # identifiers (pseudonymised in the source data)
    "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "AccessionNumber",
    # dates and times
    "StudyDate", "StudyTime", "SeriesDate", "SeriesTime",
    "AcquisitionDate", "AcquisitionTime", "ContentDate", "ContentTime",
    # description
    "Modality", "StudyDescription", "SeriesDescription", "ProtocolName",
    "SeriesNumber", "AcquisitionNumber", "BodyPartExamined", "ImageType",
    "PatientPosition",
    # acquisition
    "Manufacturer", "ManufacturerModelName", "SliceThickness",
    "SpacingBetweenSlices", "PixelSpacing", "Rows", "Columns",
    "ContrastBolusAgent",
    # CT
    "KVP", "ConvolutionKernel",
    # MR
    "MagneticFieldStrength", "SequenceName", "ScanningSequence",
    "RepetitionTime", "EchoTime",
    # patient
    "PatientSex", "PatientAge",
]
DATE_PRIORITY = ["StudyDate", "SeriesDate", "AcquisitionDate", "ContentDate"]


def normalise_key(text):
    text = str(text).strip()
    return str(int(text)) if re.fullmatch(r"\d+", text) else text


def parse_nifti_path(nifti_path):
    """Keys from ``<AnonPatientID>_<AnonStudyID>_.../<SeriesNumber>_.../x.nii.gz``."""
    path = pathlib.PurePosixPath(str(nifti_path))
    keys = dict.fromkeys(KEY_NAMES)
    if len(path.parts) < 3:
        return keys
    study_parts = path.parent.parent.name.split("_")
    if len(study_parts) >= 2:
        keys["AnonPatientID"] = normalise_key(study_parts[0])
        keys["AnonStudyID"] = normalise_key(study_parts[1])
    match = re.match(r"^(\d+)", path.parent.name)
    if match:
        keys["SeriesNumber_path"] = normalise_key(match.group(1))
    return keys


def tag_to_text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple, pydicom.multival.MultiValue)):
        return "\\".join(str(v) for v in value)
    return str(value).strip()


def read_header(source):
    """Read the selected tags from a path or an open binary file."""
    return pydicom.dcmread(
        source, stop_before_pixels=True, specific_tags=TAGS, force=True
    )


def summarise_series(record, sources, all_files):
    """Fill ``record`` from the DICOM sources (callables returning path or file)."""
    record["n_dicom_files"] = len(sources)
    if not sources:
        record["dicom_status"] = "no_dicom"
        return record
    try:
        ds = read_header(sources[0]())
    except Exception as e:
        record["dicom_status"] = f"read_error: {type(e).__name__}"
        return record
    for tag in TAGS:
        record[tag] = tag_to_text(ds.get(tag, None))

    if all_files:
        series_uids, acquisition_times = set(), []
        for source in sources:
            try:
                ds = read_header(source())
            except Exception:
                continue
            series_uids.add(tag_to_text(ds.get("SeriesInstanceUID", None)))
            stamp = tag_to_text(ds.get("AcquisitionDate", None)) + tag_to_text(
                ds.get("AcquisitionTime", None)
            )
            if stamp:
                acquisition_times.append(stamp)
        record["n_series_uids"] = len(series_uids)
        record["earliest_acquisition"] = min(acquisition_times) if acquisition_times else ""
    return record


def read_series_folder(dicom_dir, all_files):
    """Metadata of one extracted DICOM series folder."""
    record = {"dicom_dir": str(dicom_dir), "dicom_status": "ok", "n_dicom_files": 0}
    dicom_dir = pathlib.Path(dicom_dir)
    if not dicom_dir.is_dir():
        record["dicom_status"] = "missing_dir"
        return [record]
    sources = [lambda p=p: str(p) for p in sorted(dicom_dir.glob("*.dcm"))]
    return [summarise_series(record, sources, all_files)]


def read_tar(tar_path, series_dirs, all_files):
    """Metadata of the requested series of one archive, read without extracting.

    ``series_dirs`` maps dicom_dir (``tar path::series path``) to the series
    path below the study folder, as a tuple of path components.
    """
    records = {
        d: {"dicom_dir": d, "dicom_status": "ok", "n_dicom_files": 0}
        for d in series_dirs
    }
    wanted = {parts: d for d, parts in series_dirs.items()}
    depths = sorted({len(parts) for parts in wanted})
    members = {d: [] for d in series_dirs}
    try:
        with tarfile.open(tar_path, "r:*") as archive:
            for member in archive:
                if not member.isfile() or not member.name.lower().endswith(".dcm"):
                    continue
                parent = pathlib.PurePosixPath(member.name).parent.parts
                for depth in depths:
                    dicom_dir = wanted.get(parent[-depth:]) if len(parent) >= depth else None
                    if dicom_dir is not None:
                        members[dicom_dir].append(member)
                        break
            for dicom_dir, found in members.items():
                found.sort(key=lambda m: m.name)
                sources = [lambda m=m: archive.extractfile(m) for m in found]
                summarise_series(records[dicom_dir], sources, all_files)
                if not found:
                    records[dicom_dir]["dicom_status"] = "series_not_in_tar"
    except Exception as e:
        for record in records.values():
            if record["dicom_status"] == "ok" and "StudyDate" not in record:
                record["dicom_status"] = f"tar_error: {type(e).__name__}"
    return list(records.values())


def locate_by_replace(nifti_path, old, new, cache):
    """Return (tar path, series path components) after replacing old by new."""
    nifti_path = str(nifti_path)
    if old not in nifti_path:
        return None, None
    parts = pathlib.PurePosixPath(nifti_path.replace(old, new, 1)).parent.parts
    for i in range(len(parts) - 1, 0, -1):
        tar_path = str(pathlib.PurePosixPath(*parts[:i + 1])) + ".tar"
        if tar_path not in cache:
            cache[tar_path] = pathlib.Path(tar_path).is_file()
        if cache[tar_path]:
            return tar_path, tuple(parts[i + 1:])
    return None, None


def locate_in_tar(nifti_path, tar_index):
    """Return (tar path, series path components) for a NIfTI, or (None, None)."""
    parts = pathlib.PurePosixPath(str(nifti_path)).parent.parts
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in tar_index:
            return tar_index[parts[i]], tuple(parts[i + 1:])
    return None, None


def add_timeline(table):
    """Add study_date and each patient's study order and days from baseline."""
    study_date = pd.Series("", index=table.index)
    date_source = pd.Series("", index=table.index)
    for tag in DATE_PRIORITY:
        if tag not in table.columns:
            continue
        values = table[tag].fillna("").astype(str).str.slice(0, 8)
        take = (study_date == "") & values.str.fullmatch(r"\d{8}")
        study_date[take] = values[take]
        date_source[take] = tag
    table["study_date"] = study_date
    table["study_date_source"] = date_source

    dates = pd.to_datetime(study_date, format="%Y%m%d", errors="coerce")
    patient = table["AnonPatientID"]
    usable = dates.notna() & patient.notna()
    baseline = dates[usable].groupby(patient[usable]).transform("min")
    table["days_from_baseline"] = (dates[usable] - baseline).dt.days.astype("Int64")
    table["study_index"] = (
        dates[usable].groupby(patient[usable]).rank(method="dense").astype("Int64") - 1
    )
    table["is_baseline"] = table["study_index"] == 0
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--nifti_json', required=True, type=str,
                        help="JSON written by m_dicom2nii.py (included/excluded nifti)")
    parser.add_argument('--dataset', default="OV04", type=str,
                        help="Same value as passed to m_dicom2nii.py")
    parser.add_argument('--save_dir', required=True, type=str)
    parser.add_argument('--tar_dir', default=None, type=str,
                        help="Folder searched recursively for <study folder>.tar; "
                             "headers are read from the archives without extracting")
    parser.add_argument('--path_replace', nargs=2, metavar=("OLD", "NEW"), default=None,
                        help="Replace OLD by NEW in the NIfTI path to get the folder "
                             "holding <study folder>.tar")
    parser.add_argument('--all_files', action='store_true',
                        help="Read every DICOM file of a series instead of the first")
    parser.add_argument('--n_jobs', default=32, type=int)
    args = parser.parse_args()

    with open(args.nifti_json, "r") as f:
        data = json.load(f)

    tar_index = {}
    if args.tar_dir is not None:
        for tar_path in pathlib.Path(args.tar_dir).rglob("*.tar"):
            if tar_path.stem in tar_index:
                logger.warning("Archive name found twice, first kept: %s", tar_path.name)
                continue
            tar_index[tar_path.stem] = str(tar_path)
        logger.info("Found %d tar archives under %s", len(tar_index), args.tar_dir)

    use_tar = args.tar_dir is not None or args.path_replace is not None
    exists_cache = {}
    rows = []
    tar_jobs = {}
    for status, key in (("included", "included nifti"), ("excluded", "excluded nifti")):
        for nifti_path in data.get(key, []):
            nifti_dir = str(pathlib.PurePosixPath(nifti_path).parent)
            row = {"nifti_path": nifti_path, "nifti_status": status}
            row.update(parse_nifti_path(nifti_path))
            if use_tar:
                if args.path_replace is not None:
                    tar_path, series_parts = locate_by_replace(
                        nifti_path, args.path_replace[0], args.path_replace[1], exists_cache
                    )
                else:
                    tar_path, series_parts = locate_in_tar(nifti_path, tar_index)
                if tar_path is None or not series_parts:
                    row["dicom_dir"] = None
                else:
                    row["dicom_dir"] = f"{tar_path}::{'/'.join(series_parts)}"
                    tar_jobs.setdefault(tar_path, {})[row["dicom_dir"]] = series_parts
            else:
                row["dicom_dir"] = nifti_dir.replace(
                    f"/{args.dataset}_NIFTI/", f"/{args.dataset}/"
                )
                if row["dicom_dir"] == nifti_dir:
                    logger.warning("No '/%s_NIFTI/' in %s", args.dataset, nifti_path)
            rows.append(row)
    nifti = pd.DataFrame(rows)

    if use_tar:
        logger.info("%d nifti in %d archives", len(nifti), len(tar_jobs))
        jobs = [
            joblib.delayed(read_tar)(tar_path, series_dirs, args.all_files)
            for tar_path, series_dirs in sorted(tar_jobs.items())
        ]
    else:
        dicom_dirs = sorted(set(nifti["dicom_dir"]))
        logger.info("%d nifti in %d series folders", len(nifti), len(dicom_dirs))
        jobs = [
            joblib.delayed(read_series_folder)(d, args.all_files) for d in dicom_dirs
        ]
    results = joblib.Parallel(n_jobs=args.n_jobs, backend="threading", verbose=1)(jobs)
    records = [record for result in results for record in result]
    if not records:
        records = [{"dicom_dir": "", "dicom_status": "", "n_dicom_files": 0}]
    series = pd.DataFrame(records)
    for tag in TAGS:
        if tag not in series.columns:
            series[tag] = ""

    table = nifti.merge(series, how="left", on="dicom_dir")
    table.loc[table["dicom_dir"].isna(), "dicom_status"] = "tar_not_found"
    table = add_timeline(table)

    leading = (
        ["nifti_path", "nifti_status"] + KEY_NAMES
        + ["study_date", "study_date_source", "study_index", "days_from_baseline",
           "is_baseline", "dicom_status", "n_dicom_files", "dicom_dir"]
    )
    table = table[leading + [c for c in table.columns if c not in leading]]

    save_dir = pathlib.Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{args.dataset}_nifti_dicom_metadata.csv"
    table.to_csv(save_path, index=False)

    for status in ("included", "excluded"):
        sub = table[table["nifti_status"] == status]
        logger.info(
            "%s nifti: %d, dicom_status %s, without study date %d",
            status, len(sub), sub["dicom_status"].value_counts().to_dict(),
            int((sub["study_date"] == "").sum()),
        )
    number_differs = (
        (table["dicom_status"] == "ok")
        & (table["SeriesNumber"].fillna("") != "")
        & (table["SeriesNumber"].map(lambda v: normalise_key(v) if v else None)
           != table["SeriesNumber_path"])
    )
    logger.info("SeriesNumber in DICOM differs from the folder prefix: %d",
                int(number_differs.sum()))
    logger.info("Date source used: %s",
                table["study_date_source"].value_counts().to_dict())
    logger.info("Saved %s", save_path)
