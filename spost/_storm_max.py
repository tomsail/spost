from __future__ import annotations

import logging
import pathlib
import re
import urllib.request
from collections.abc import Sequence

import multifutures as mf
import natsort
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from zarr.storage import ZipStore

from spost._clip import crop
from spost._to_zarr import find_nc_variable
from spost._to_zarr import missing_value_sentinels

logger = logging.getLogger(__name__)

TRACKS_URL = "https://zenodo.org/api/records/24130859/files/storm_tracks.zarr.zip/content"
TRACKS_GROUP = "storm_tracks.zarr"
# station-proximity radii for CDS and IBTrACS tracks
BUFFER_DEG = {"CDS": 10.0, "NOAA": 5.0}
NODE = "nSCHISM_hgrid_node"
FACE = "nSCHISM_hgrid_face"
MESH_VARS = ["SCHISM_hgrid_node_x", "SCHISM_hgrid_node_y", "SCHISM_hgrid_face_nodes", "depth"]
DRY_FLAG = "dryFlagNode"


def read_storms_file(path: pathlib.Path) -> list[str]:
    # one storm per line; "NAME - cds - YYYY-MM-DD" dashboard labels are reduced to NAME
    tokens = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            tokens.append(line.split(" - ", 1)[0].strip())
    return tokens


def infer_model_version(path: pathlib.Path) -> str:
    parts = path.resolve().parts
    for part in reversed(parts):
        if re.fullmatch(r"r\d{4}", part):
            return part
    return parts[-1]


def fetch_tracks(path: pathlib.Path) -> pathlib.Path:
    if path.exists():
        return path
    logger.info("Downloading storm tracks archive to %s", path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    try:
        urllib.request.urlretrieve(TRACKS_URL, partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def load_track_spans(path: pathlib.Path) -> pd.DataFrame:
    with ZipStore(fetch_tracks(path), mode="r") as store:
        with xr.open_dataset(store, group=TRACKS_GROUP, engine="zarr", consolidated=False) as ds:
            points = ds[["storm_idx", "time", "lat", "lon"]].to_dataframe().reset_index(drop=True)
            meta = ds[["sid", "name", "provider"]].to_dataframe()
    points["time"] = points["time"].dt.round("s")
    points["lon"] = (points["lon"].astype("f8") + 180.0) % 360.0 - 180.0
    return points.join(meta, on="storm_idx").groupby("storm_idx").agg(
        sid=("sid", "first"),
        name=("name", "first"),
        provider=("provider", "first"),
        start=("time", "min"),
        end=("time", "max"),
        lon_min=("lon", "min"),
        lon_max=("lon", "max"),
        lat_min=("lat", "min"),
        lat_max=("lat", "max"),
    )


def _describe(matches: pd.DataFrame) -> str:
    return ", ".join(f"{r.sid} ({r['name']}, {r.provider}, {r.start:%Y-%m-%d})" for _, r in matches.iterrows())


def resolve_storms(tokens: Sequence[str], spans: pd.DataFrame) -> pd.DataFrame:
    # a token is a sid or a storm name; names must be unique among the tracks given
    rows: dict[str, dict] = {}
    for token in dict.fromkeys(tokens):
        matches = spans[spans["sid"].eq(token)]
        by_sid = not matches.empty
        if not by_sid:
            matches = spans[spans["name"].eq(token)]
            if matches.empty:
                matches = spans[spans["name"].str.casefold().eq(token.casefold())]
        if matches.empty:
            logger.warning("%s: no storm track with this name or sid in the model period, skipping", token)
            continue
        if len(matches) > 1:
            logger.warning("%s: %d tracks match, pass a sid instead: %s", token, len(matches), _describe(matches))
            continue
        row = matches.iloc[0]
        if row.lon_max - row.lon_min > 180.0:
            logger.warning("%s: track crosses the antimeridian, not supported, skipping", token)
            continue
        stem = row.sid if by_sid else re.sub(r"[^A-Za-z0-9_.-]+", "_", row["name"])
        rows.setdefault(row.sid, {"token": token, "stem": stem, **row.to_dict()})
    return pd.DataFrame(list(rows.values()))


def prepare_catalogue(catalogue: pd.DataFrame) -> pd.DataFrame:
    required = {"sid", "name", "provider", "start", "end", "lon_min", "lon_max", "lat_min", "lat_max"}
    missing = sorted(required.difference(catalogue.columns))
    if missing:
        raise ValueError(f"Resolved storm catalogue is missing columns: {', '.join(missing)}")
    resolved = catalogue.drop_duplicates("sid").copy()
    resolved["start"] = pd.to_datetime(resolved["start"])
    resolved["end"] = pd.to_datetime(resolved["end"])
    resolved["token"] = resolved["sid"].astype(str)
    resolved["stem"] = resolved["name"].map(lambda name: re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)))
    duplicated = resolved.stem.duplicated(keep=False)
    resolved.loc[duplicated, "stem"] += "_" + resolved.loc[duplicated, "sid"].astype(str)
    return resolved


def storm_region(storm: pd.Series, buffer_deg: float | None) -> tuple[float, float, float, float]:
    b = BUFFER_DEG.get(storm.provider, 5.0) if buffer_deg is None else buffer_deg
    return (
        max(storm.lon_min - b, -180.0),
        max(storm.lat_min - b, -90.0),
        min(storm.lon_max + b, 180.0),
        min(storm.lat_max + b, 90.0),
    )


def index_outputs(base_path: pathlib.Path, pattern: str = "out2d_*.nc", exclude_last: int = 0) -> pd.DataFrame:
    files = natsort.natsorted(base_path.glob(f"**/{pattern}", recurse_symlinks=True))
    if exclude_last:
        files = files[:-exclude_last]
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} under {base_path}")
    rows = []
    for path in files:
        with xr.open_dataset(path, mask_and_scale=False) as ds:
            times = ds.indexes["time"]
        rows.append({"path": path, "start": times[0], "end": times[-1]})
    return pd.DataFrame(rows)


def load_mesh(path: pathlib.Path) -> tuple[xr.Dataset, str, float]:
    with xr.open_dataset(path, mask_and_scale=False) as ds:
        variable = find_nc_variable(ds, "elevation")
        if variable is None:
            raise KeyError(f"No elevation variable in {path}")
        h0 = float(ds["minimum_depth"].values.ravel()[0]) if "minimum_depth" in ds else 0.0
        mesh = ds.reset_coords()[MESH_VARS].load()
    return mesh, variable, h0


def clip_mesh(mesh: xr.Dataset, region: tuple[float, float, float, float]) -> tuple[xr.Dataset, np.ndarray]:
    # same triangle-only crop as clip_ds (1-based connectivity in the files)
    tri = mesh["SCHISM_hgrid_face_nodes"].values[:, :3].astype(int) - 1
    nodes, _, new_tri = crop(mesh["SCHISM_hgrid_node_x"].values, mesh["SCHISM_hgrid_node_y"].values, tri, shapely.box(*region))
    if len(nodes) == 0 or len(new_tri) == 0:
        raise ValueError(f"No mesh element inside {region}")
    clipped = xr.Dataset(
        {
            "SCHISM_hgrid_node_x": (NODE, mesh["SCHISM_hgrid_node_x"].values[nodes], mesh["SCHISM_hgrid_node_x"].attrs),
            "SCHISM_hgrid_node_y": (NODE, mesh["SCHISM_hgrid_node_y"].values[nodes], mesh["SCHISM_hgrid_node_y"].attrs),
            "SCHISM_hgrid_face_nodes": ((FACE, "nSCHISM_hgrid_face_nodes"), new_tri + 1, {"start_index": 1}),
            "depth": (NODE, mesh["depth"].values[nodes], mesh["depth"].attrs),
        }
    )
    return clipped, nodes


def file_max(
    path: pathlib.Path,
    variable: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    nodes: np.ndarray,
    h0: float,
    mask_dry: bool,
    block: int,
) -> tuple[np.ndarray, np.ndarray, int, pd.Timestamp | None, pd.Timestamp | None]:
    vmax = np.full(len(nodes), -np.inf, dtype="f4")
    tmax = np.full(len(nodes), np.datetime64("NaT", "ns"))
    with xr.open_dataset(path, mask_and_scale=False) as ds:
        times = ds.indexes["time"]
        steps = np.flatnonzero((times >= start) & (times <= end))
        if steps.size == 0:
            return vmax, tmax, 0, None, None
        da = ds[variable]
        sentinels = [np.float32(s) for s in missing_value_sentinels(da.attrs)]
        use_flag = mask_dry and DRY_FLAG in ds
        depth = ds["depth"].values[nodes] if mask_dry and not use_flag else None
        cols = np.arange(len(nodes))
        for i in range(steps[0], steps[-1] + 1, block):
            sl = slice(i, min(i + block, steps[-1] + 1))
            # out2d chunking is [1, n_nodes]: read full-mesh slabs, subset in memory
            e = da.isel(time=sl).values[:, nodes]
            bad = ~np.isfinite(e)
            for s in sentinels:
                bad |= e == s
            if use_flag:
                bad |= ds[DRY_FLAG].isel(time=sl).values[:, nodes] > 0.5
            elif depth is not None:
                bad |= (e + depth) <= h0
            e[bad] = -np.inf
            k = e.argmax(axis=0)
            b = e[k, cols]
            up = b > vmax
            vmax[up] = b[up]
            tmax[up] = times.values[sl][k[up]]
        return vmax, tmax, steps.size, times[steps[0]], times[steps[-1]]


def combine(parts: list[tuple]) -> tuple[np.ndarray, np.ndarray, int, pd.Timestamp | None, pd.Timestamp | None]:
    vmax, tmax = parts[0][0].copy(), parts[0][1].copy()
    for v, t, *_ in parts[1:]:
        up = v > vmax
        vmax[up] = v[up]
        tmax[up] = t[up]
    vmax[np.isneginf(vmax)] = np.nan
    firsts = [p[3] for p in parts if p[3] is not None]
    lasts = [p[4] for p in parts if p[4] is not None]
    return vmax, tmax, sum(p[2] for p in parts), min(firsts, default=None), max(lasts, default=None)


def build_output(clipped: xr.Dataset, info: dict, result: tuple) -> xr.Dataset:
    vmax, tmax, n_steps, first, last = result
    out = clipped.copy()
    out["max_elevation"] = (
        NODE,
        vmax,
        {
            "long_name": "maximum water surface elevation over the storm window",
            "units": "m",
            "mesh": "SCHISM_hgrid",
            "location": "node",
        },
    )
    out["time_of_max_elevation"] = (NODE, tmax, {"long_name": "time of maximum water surface elevation"})
    attrs = {**info, "data_start": str(first), "data_end": str(last), "n_steps": n_steps}
    if np.isfinite(vmax).any():
        k = int(np.nanargmax(vmax))
        attrs |= {
            "peak_elevation": float(vmax[k]),
            "peak_lon": float(out["SCHISM_hgrid_node_x"][k]),
            "peak_lat": float(out["SCHISM_hgrid_node_y"][k]),
            "peak_time": str(pd.Timestamp(tmax[k])),
        }
    out.attrs = {k: v for k, v in attrs.items() if v is not None}
    return out


def _task(job: str, **kwargs) -> tuple[str, tuple]:
    return job, file_max(**kwargs)


def write_summary(output_dir: pathlib.Path) -> pathlib.Path:
    rows = []
    for path in sorted(output_dir.glob("*.nc")):
        with xr.open_dataset(path) as ds:
            rows.append({"file": path.name, "n_nodes": ds.sizes[NODE], **{k: v for k, v in ds.attrs.items() if k != "source_files"}})
    target = output_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(target, index=False)
    return target


def storm_max_elevation(
    base_path: pathlib.Path,
    storms: Sequence[str] | None = None,
    tracks: pathlib.Path | None = None,
    output_dir: pathlib.Path = pathlib.Path("./max_elevation"),
    model_version: str | None = None,
    pad_hours: float = 24.0,
    buffer_deg: float | None = None,
    workers: int = 8,
    block: int = 12,
    mask_dry: bool = True,
    overwrite: bool = False,
    exclude_last: int = 0,
    dry_run: bool = False,
    catalogue: pd.DataFrame | None = None,
) -> list[pathlib.Path]:
    storms = list(storms or [])
    if not storms and catalogue is None:
        raise ValueError("No storms or resolved storm catalogue given")
    version = model_version or infer_model_version(base_path)
    pad = pd.Timedelta(hours=pad_hours)
    index = index_outputs(base_path, exclude_last=exclude_last)
    if catalogue is None:
        spans = load_track_spans(tracks or pathlib.Path("storm_tracks.zarr.zip"))
    else:
        spans = prepare_catalogue(catalogue)
    in_period = spans[spans["end"].ge(index.start.min() - pad) & spans["start"].le(index.end.max() + pad)]
    requested = len(spans) if catalogue is not None else len(dict.fromkeys(storms))
    catalogue = prepare_catalogue(in_period) if catalogue is not None else resolve_storms(storms, in_period)
    if catalogue.empty:
        raise ValueError("None of the requested storms could be resolved within the model period")
    catalogue = catalogue[catalogue.lon_max - catalogue.lon_min <= 180.0].copy()
    if catalogue.empty:
        raise ValueError("All resolved storm tracks cross the antimeridian, which is not supported")
    logger.info(
        "%s: %d/%d storms resolved, %d out2d files (%s -> %s)",
        version, len(catalogue), requested, len(index), index.start.min(), index.end.max(),
    )
    mesh, variable, h0 = load_mesh(index.path.iloc[0])
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    jobs: dict[str, dict] = {}
    tasks: list[dict] = []
    for _, storm in catalogue.iterrows():
        target = output_dir / f"{storm.stem}_{version}.nc"
        if target.exists() and not overwrite and not dry_run:
            logger.info("%s: %s exists, skipping", storm.token, target)
            continue
        start, end = storm.start - pad, storm.end + pad
        files = index[index.start.le(end) & index.end.ge(start)]
        if files.empty:
            logger.warning("%s: no output covers %s -> %s, skipping", storm.token, start, end)
            continue
        if files.start.min() > start or files.end.max() < end:
            logger.warning("%s: outputs only partly cover %s -> %s", storm.token, start, end)
        region = storm_region(storm, buffer_deg)
        clipped, nodes = clip_mesh(mesh, region)
        logger.info(
            "%s [%s %s]: %s -> %s, region %s, %d nodes, %d files -> %s",
            storm.token, storm.provider, storm.sid, start, end,
            tuple(round(r, 2) for r in region), len(nodes), len(files), target,
        )
        if dry_run:
            continue
        jobs[storm.sid] = {
            "target": target,
            "clipped": clipped,
            "info": {
                "model_version": version,
                "storm_name": storm["name"],
                "storm_sid": storm.sid,
                "storm_provider": storm.provider,
                **(
                    {"observed_surge_peak": float(storm.max_obs_surge)}
                    if "max_obs_surge" in storm and pd.notna(storm.max_obs_surge) else {}
                ),
                **(
                    {"nearby_stations": int(storm.nearby_stations)}
                    if "nearby_stations" in storm and pd.notna(storm.nearby_stations) else {}
                ),
                "track_start": str(storm.start),
                "track_end": str(storm.end),
                "window_start": str(start),
                "window_end": str(end),
                "region_lon_min": region[0],
                "region_lat_min": region[1],
                "region_lon_max": region[2],
                "region_lat_max": region[3],
                "elevation_variable": variable,
                "dry_masking": "dryFlagNode or elevation + depth <= minimum_depth" if mask_dry else "none",
                "source_files": ",".join(str(p) for p in files.path),
            },
        }
        tasks += [
            dict(job=storm.sid, path=p, variable=variable, start=start, end=end, nodes=nodes, h0=h0, mask_dry=mask_dry, block=block)
            for p in files.path
        ]
    if dry_run or not tasks:
        return []

    logger.info("Reading %d (storm, file) slabs with %d workers", len(tasks), workers)
    if workers > 1:
        results = mf.multiprocess(_task, tasks, max_workers=workers, check=True, include_kwargs=False, progress_bar=False)
        results = [r.result for r in results]
    else:
        results = [_task(**t) for t in tasks]
    parts: dict[str, list] = {}
    for job, part in results:
        parts.setdefault(job, []).append(part)

    written = []
    for sid, job in jobs.items():
        out = build_output(job["clipped"], job["info"], combine(parts[sid]))
        out.to_netcdf(job["target"], encoding={"max_elevation": {"zlib": True}, "time_of_max_elevation": {"zlib": True}})
        logger.info("%s: peak %.3f m", job["target"], out.attrs.get("peak_elevation", np.nan))
        written.append(job["target"])
    logger.info("Summary written to %s", write_summary(output_dir))
    return written
