"""Read LAS and delimited tables without inferring units or depth datums."""
import csv
import json
from pathlib import Path

import lasio
import numpy as np
import pandas as pd

DEPTH = ("MD", "TVD", "TVDSS", "DEPT", "DEPTH", "DEPTH_M", "DEPTH_FT")
DATES = ("DATE", "DATETIME", "TIMESTAMP", "PRODUCTION_DATE", "TIME")
WELLS = ("WELL_ID", "WELL", "UWI", "API")


def match(columns, names):
    lookup = {str(c).strip().upper(): c for c in columns}
    return next((lookup[k] for k in names if k in lookup), None)


def read_table(path):
    path = Path(path)
    if path.stat().st_size > 96 * 1024 * 1024:
        raise ValueError("Tabular sources are limited to 96 MiB; import a well or time subset")
    units, well = {}, None
    if path.suffix.lower() == ".las":
        las = lasio.read(str(path))
        version = float(las.version.VERS.value)
        if version not in (1.2, 2.0):
            raise ValueError(f"Unsupported LAS version {version}")
        frame = las.df().reset_index()
        units = {c.mnemonic: str(c.unit) for c in las.curves}
        for name in ("UWI", "API", "WELL"):
            if name in las.well and str(las.well[name].value).strip():
                well = str(las.well[name].value).strip()
                break
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            header = f.readline(65536)
            sep = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
            labels = next(csv.reader([header], delimiter=sep))
        if len(set(labels)) != len(labels) or any(not c.strip() for c in labels):
            raise ValueError("CSV column names must be unique and nonempty")
        frame = pd.read_csv(path, sep=sep, encoding="utf-8-sig", nrows=500001)
        if len(frame) > 500000:
            raise ValueError("CSV limit is 500000 rows")
    else:
        raise ValueError("Expected LAS or CSV")
    if frame.empty or len(frame.columns) < 2 or len(frame.columns) > 512:
        raise ValueError("Expected a nonempty table with 2–512 columns")
    return frame.replace([np.inf, -np.inf], np.nan), units, well


def table_meta(frame, units, well):
    depth = match(frame.columns, DEPTH)
    date = match(frame.columns, DATES)
    key = match(frame.columns, WELLS)
    wells = frame[key].dropna().astype(str).unique().tolist() if key else []
    if len(wells) == 1:
        well = wells[0]
    numeric = frame.select_dtypes(include="number").columns.tolist()
    missing = frame.isna().sum().astype(int).to_dict()
    duplicates = int(frame.duplicated().sum())
    issues = []
    if duplicates:
        issues.append(f"Duplicate records: {duplicates}")
    if sum(missing.values()):
        issues.append(f"Missing values: {sum(missing.values())}")
    if not well:
        issues.append("A single well identifier has not been established")
    if not units:
        issues.append("Measurement units require confirmation")
    depth_range = None
    repeated_depths = None
    if depth:
        depths = pd.to_numeric(frame[depth], errors="coerce").dropna()
        if not depths.empty:
            depth_range = [float(depths.min()), float(depths.max())]
            repeated_depths = int(depths.duplicated().sum())
            if repeated_depths:
                issues.append(f"Repeated depth values: {repeated_depths}; confirm well and depth reference")
    time_range = None
    if date:
        dates = pd.to_datetime(frame[date], errors="coerce", utc=True)
        if dates.notna().any():
            time_range = [dates.min().isoformat(), dates.max().isoformat()]
        if dates.isna().any():
            issues.append(f"Missing or unparseable timestamps: {int(dates.isna().sum())}")
    return dict(columns=list(frame.columns), numeric_columns=numeric, rows=len(frame),
                preview=json.loads(frame.head(24).to_json(orient="records")),
                depth_column=depth, date_column=date, well_id=well,
                well_ids=wells[:200], well_column=key, units=units, missing=missing,
                duplicate_rows=duplicates, problems=issues, depth_range=depth_range, time_range=time_range,
                repeated_depths=repeated_depths,
                statistics=json.loads(frame[numeric].describe().to_json()) if numeric else {})


def select_well(frame, meta, params):
    key = meta["well_column"]
    if key:
        if params.get("well_id") is not None:
            frame = frame[frame[key].astype(str) == str(params["well_id"])]
        elif len(meta["well_ids"]) > 1 or (meta["well_ids"] and frame[key].isna().any()):
            raise ValueError("Select a single well_id to analyze")
    if frame.empty:
        raise ValueError("No matching well records")
    return frame

