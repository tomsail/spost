from __future__ import annotations

import json
import logging
import pathlib
import urllib.request
from collections.abc import Sequence

import numpy as np
import pandas as pd
import xarray as xr
from zarr.storage import ZipStore

logger = logging.getLogger(__name__)

META_URL = "https://zenodo.org/records/23241131/files/meta.csv"
RESAMPLE_DETIDE = 20
TRACKS_GROUP = "storm_tracks.zarr"
STORM_COLUMNS = [
    "storm_idx", "sid", "name", "provider", "start", "end",
    "lon_min", "lon_max", "lat_min", "lat_max", "max_obs_surge",
    "nearby_stations", "peak_station", "peak_time",
]


def _utc_naive(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_convert("UTC").tz_localize(None) if stamp.tz is not None else stamp


def split_tide_surge_coefs(ts: pd.Series, constituents=None, resample_minutes: int = RESAMPLE_DETIDE):
    from detide.detide import pytides_get_coefs
    from detide.detide import pytides_surge
    from detide.detide import resample

    if constituents is None:
        from detide.constants import NOAA

        constituents = NOAA
    ts = ts.dropna()
    coefs = pytides_get_coefs(resample(ts, resample_minutes), constituents)
    surge = pytides_surge(ts, coefs)
    return ts - surge, surge, coefs


def load_ioc_observation(station: str, obs_dir: pathlib.Path) -> pd.Series:
    import ioc_cleanup as C

    code, _, sensor = station.partition("_")
    if not sensor:
        raise ValueError(f"IOC station must include its sensor (code_sensor): {station!r}")
    df = C.load_station(code, obs_dir)
    ts = C.clean(df, code, sensor)
    ts = C._tools.demean_signal(ts)
    ts.attrs["sensor"] = sensor
    if ts.index.tz is not None:
        ts.index = ts.index.tz_localize(None)
    return ts.sort_index()


def load_station_surge(
    station: str,
    obs_dir: pathlib.Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    constituents=None,
) -> pd.Series:
    obs = load_ioc_observation(station, obs_dir).loc[start:end].dropna()
    if obs.empty:
        return obs
    return split_tide_surge_coefs(obs, constituents)[1]


def discover_ioc_stations() -> list[str]:
    import ioc_cleanup as C

    if hasattr(C, "get_transformation_paths"):
        paths = C.get_transformation_paths()
    else:
        paths = sorted(C.TRANSFORMATIONS_DIR.glob("*.json"))
    stations = []
    for path in paths:
        try:
            skipped = bool(json.loads(path.read_text()).get("skip"))
        except (OSError, json.JSONDecodeError):
            skipped = False
        if not skipped:
            stations.append(path.stem)
    return sorted(set(stations))


def load_station_metadata(path: pathlib.Path) -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(META_URL, path)
    meta = pd.read_csv(path)
    missing = {"ioc_code", "lon", "lat"}.difference(meta.columns)
    if missing:
        raise ValueError(f"Station metadata is missing columns: {', '.join(sorted(missing))}")
    return meta


def load_track_points(path: pathlib.Path) -> pd.DataFrame:
    from spost._storm_max import fetch_tracks

    with ZipStore(fetch_tracks(path), mode="r") as store:
        with xr.open_dataset(store, group=TRACKS_GROUP, engine="zarr", consolidated=False) as ds:
            points = ds[["storm_idx", "time", "lat", "lon"]].to_dataframe().reset_index(drop=True)
            metadata = ds[["sid", "name", "provider"]].to_dataframe()
    points["time"] = points["time"].dt.round("s")
    points["lon"] = (points["lon"].astype("f8") + 180.0) % 360.0 - 180.0
    return points.join(metadata, on="storm_idx")


def distance_degrees(
    latitude: np.ndarray | float,
    longitude: np.ndarray | float,
    other_latitude: np.ndarray | float,
    other_longitude: np.ndarray | float,
) -> np.ndarray:
    lat = np.radians(np.asarray(latitude, dtype=float))
    lon = np.radians(np.asarray(longitude, dtype=float))
    other_lat = np.radians(np.asarray(other_latitude, dtype=float))
    other_lon = np.radians(np.asarray(other_longitude, dtype=float))
    dlat = lat - other_lat
    dlon = (lon - other_lon + np.pi) % (2 * np.pi) - np.pi
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(other_lat) * np.sin(dlon / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def select_observed_storms(
    obs_dir: pathlib.Path,
    tracks: pathlib.Path,
    start,
    end,
    min_surge: float = 1.0,
    stations: Sequence[str] | None = None,
    metadata: pathlib.Path = pathlib.Path("meta.csv"),
    constituents=None,
) -> pd.DataFrame:
    start, end = _utc_naive(start), _utc_naive(end)
    if end < start:
        raise ValueError("Observation selection end precedes start")
    threshold = max(float(min_surge), 0.0)
    meta = load_station_metadata(metadata)
    station_ids = list(stations) if stations is not None else discover_ioc_stations()
    surges: dict[str, pd.Series] = {}
    station_rows = []
    for station in station_ids:
        code = station.partition("_")[0]
        coords = meta[meta.ioc_code.eq(code)]
        if coords.empty:
            logger.warning("%s: no IOC coordinates, skipping", station)
            continue
        try:
            surge = load_station_surge(station, obs_dir, start, end, constituents)
        except Exception as exc:  # one bad station must not stop the selection
            logger.warning("%s: observation cleaning/detiding failed: %s", station, exc)
            continue
        if surge.dropna().empty:
            logger.warning("%s: no observed surge in the selection period, skipping", station)
            continue
        surges[station] = surge
        station_rows.append({
            "station": station,
            "lon": float(coords.iloc[0].lon),
            "lat": float(coords.iloc[0].lat),
            "start": surge.index.min(),
            "end": surge.index.max(),
        })
    if not station_rows:
        raise ValueError("No usable cleaned and detided IOC observations")
    station_frame = pd.DataFrame(station_rows)

    points = load_track_points(tracks)
    points = points[points.time.between(start, end)]
    records = []
    for storm_idx, track in points.groupby("storm_idx", sort=False):
        track = track.sort_values("time")
        storm_start, storm_end = track.time.iloc[0], track.time.iloc[-1]
        distances = distance_degrees(
            track.lat.to_numpy()[:, None], track.lon.to_numpy()[:, None],
            station_frame.lat.to_numpy()[None, :], station_frame.lon.to_numpy()[None, :],
        )
        available = station_frame.start.le(storm_end) & station_frame.end.ge(storm_start)
        provider = str(track.provider.iloc[0])
        nearby_mask = available & (distances.min(axis=0) <= (10.0 if provider == "CDS" else 5.0))
        nearby = station_frame[nearby_mask]
        if nearby.empty:
            continue
        peaks = []
        for station in nearby.station:
            values = surges[station].loc[storm_start:storm_end].dropna()
            if not values.empty:
                peak_time = values.idxmax()
                peaks.append((float(values.loc[peak_time]), station, peak_time))
        peak, peak_station, peak_time = max(peaks, default=(np.nan, None, pd.NaT), key=lambda x: x[0])
        if threshold > 0 and not peak >= threshold:
            continue
        records.append({
            "storm_idx": storm_idx,
            "sid": str(track.sid.iloc[0]),
            "name": str(track["name"].iloc[0]),
            "provider": provider,
            "start": storm_start,
            "end": storm_end,
            "lon_min": float(track.lon.min()),
            "lon_max": float(track.lon.max()),
            "lat_min": float(track.lat.min()),
            "lat_max": float(track.lat.max()),
            "max_obs_surge": peak,
            "nearby_stations": len(nearby),
            "peak_station": peak_station,
            "peak_time": peak_time,
        })
    return pd.DataFrame(records, columns=STORM_COLUMNS).sort_values(
        ["start", "name", "sid"],
    ).reset_index(drop=True)


def log_observed_storms(selected: pd.DataFrame, threshold: float) -> None:
    print(f"storm events: {len(selected)} storms with an observed surge peak >= {threshold:.2f} m")
    for row in selected.itertuples(index=False):
        print(
            f"  {row.sid} {row.name:<20} "
            f"{row.start:%Y-%m-%d}/{row.end:%Y-%m-%d}  "
            f"max obs surge {row.max_obs_surge:6.3f} m  {row.nearby_stations:3d} nearby stations",
        )
    print(flush=True)


def write_observed_storms_file(
    selected: pd.DataFrame,
    path: pathlib.Path,
    obs_dir: pathlib.Path,
    threshold: float,
) -> pathlib.Path:
    lines = [f"# min_observed_surge={threshold:.2f} m; obs_dir={obs_dir}"]
    for row in selected.itertuples(index=False):
        bbox = f"{row.lon_min:.3f},{row.lat_min:.3f},{row.lon_max:.3f},{row.lat_max:.3f}"
        lines.append(
            f"{row.sid} # {row.name} - {row.provider} | {row.start:%Y-%m-%d}/{row.end:%Y-%m-%d} | "
            f"bbox={bbox} | max_obs_surge={row.max_obs_surge:.3f} m | "
            f"nearby_stations={row.nearby_stations} | peak_station={row.peak_station}",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path
