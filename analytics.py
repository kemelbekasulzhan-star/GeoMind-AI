"""Public analytics entry points for trusted workspace files."""
import hashlib
from itertools import combinations
from pathlib import Path

from geomind_ml import forecast_analysis, well_analysis
from geomind_seismic import seismic
from geomind_tables import read_table, select_well, table_meta


def inspect_source(path, kind):
    path = Path(path)
    if kind == "seismic":
        meta = seismic(path)
    elif kind in ("well","forecast"):
        if kind == "forecast" and path.suffix.lower() != ".csv":
            raise ValueError("Expected a production CSV")
        frame, units, well = read_table(path)
        meta = table_meta(frame,units,well)
    else:
        raise ValueError("Unknown dataset kind")
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f,"sha256").hexdigest()
    meta.update(kind=kind,format=path.suffix[1:].upper(),sha256=checksum,size=path.stat().st_size,
                transformations=[],version=1)
    meta.setdefault("preview",[])
    meta.setdefault("numeric_columns",[])
    requirements = []
    if kind == "well":
        if not meta["depth_column"]:
            requirements.append("Specify the depth column and reference")
        if not set(meta["numeric_columns"]) - {meta["depth_column"], meta["well_column"]}:
            requirements.append("Supply a numeric well-log curve")
        if meta["rows"] < 16:
            requirements.append("Provide at least 16 usable measurements")
    if kind == "forecast":
        if not meta["date_column"]:
            requirements.append("Specify the observation timestamp column")
        if not set(meta["numeric_columns"]) - {meta["well_column"]}:
            requirements.append("Supply a numeric production target")
        if meta["rows"] < 35:
            requirements.append("Provide at least 35 consecutive observations")
    meta["readiness"] = dict(analysis=kind, requirements=requirements,
                             status="needs_review" if requirements else "ready_for_validation")
    return meta


def analyze(path, kind, params, output_dir):
    if kind == "seismic":
        return seismic(path,params)
    if kind not in ("well","forecast"):
        raise ValueError("Unsupported analysis kind")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    frame, units, well = read_table(path)
    meta = table_meta(frame,units,well)
    selected = select_well(frame,meta,params)
    fn = well_analysis if kind=="well" else forecast_analysis
    return fn(selected,meta,params,output_dir)


def cross_check(datasets):
    issues = []
    def add(code, severity, reason, ids):
        issues.append(dict(code=code,severity=severity,reason=reason,dataset_ids=ids))
    for left, right in combinations(datasets,2):
        a,b = left["passport"],right["passport"]
        ids=[left["id"],right["id"]]
        if not a.get("well_id") or not b.get("well_id"):
            add("WELL_UNKNOWN","Warning","A shared well identifier has not been established.",ids)
        elif a["well_id"] != b["well_id"]:
            add("WELL_MISMATCH","Blocking",f"Well identifiers differ: {a['well_id']} / {b['well_id']}",ids)
        da,db = a.get("depth_column"),b.get("depth_column")
        if da and db:
            if da.upper()!=db.upper():
                add("DEPTH_REFERENCE","Warning",f"Confirm depth references: {da} / {db}.",ids)
            ua,ub = a.get("units",{}).get(da),b.get("units",{}).get(db)
            if not ua or not ub or ua.lower()!=ub.lower():
                add("DEPTH_UNIT","Blocking",f"Depth units are missing or differ: {ua or '?'} / {ub or '?'}",ids)
        if "seismic" in (left["kind"],right["kind"]) and left["kind"]!=right["kind"]:
            add("SEISMIC_TIE","Blocking","Spatial reference, well coordinates and a validated time-depth tie are required.",ids)
        ta,tb = a.get("time_range"), b.get("time_range")
        if ta and tb and (ta[1]<tb[0] or tb[1]<ta[0]):
            add("PERIOD_DISJOINT","Warning",f"Observation periods do not overlap: {ta} / {tb}",ids)
        for curve in sorted(a.get("units",{}).keys() & b.get("units",{}).keys()):
            if curve in (da,db):
                continue
            unit_a,unit_b = a["units"][curve],b["units"][curve]
            if unit_a and unit_b and unit_a.upper()!=unit_b.upper():
                add("CURVE_UNITS","Blocking",f"Curve {curve} uses different units: {unit_a} / {unit_b}",ids)
        if a.get("sha256") and a["sha256"]==b.get("sha256"):
            add("IDENTICAL_FILE","Information","Source files have identical SHA-256 digests.",ids)
    if len(datasets)<2:
        add("MISSING_SOURCE","Warning","Select at least two datasets for cross-source checks.",[d["id"] for d in datasets])
    return dict(kind="crosscheck",issues=issues,checked_pairs=len(datasets)*(len(datasets)-1)//2)

