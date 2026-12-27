from __future__ import annotations

import json
import logging
import pathlib
import warnings
from dataclasses import dataclass
from importlib import resources

import natsort
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
import xarray as xr
import zarr
from shapely.geometry import shape

from ._fort import read_fort14
from ._to_zarr import find_nc_variable
from ._to_zarr import get_compressor
from ._to_zarr import mask_missing_values
from ._to_zarr import sanitize_attrs
from ._utils import open_schism_output

logger = logging.getLogger(__name__)

NODE_X = "SCHISM_hgrid_node_x"
NODE_Y = "SCHISM_hgrid_node_y"
FACE_NODES = "SCHISM_hgrid_face_nodes"
LAYER_DIM = "nSCHISM_vgrid_layers"
SECTORS_RESOURCE = "data/world_maritime_sectors.json"


@dataclass(slots=True)
class SchismMesh:
    lon: np.ndarray
    lat: np.ndarray
    faces: np.ndarray
    face_lon: np.ndarray
    face_lat: np.ndarray
    node_dim: str


@dataclass(slots=True)
class CmemsTarget:
    index: int
    time: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp


def _check_output(path: pathlib.Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output exists: {path}; use overwrite=True to replace it"
        )
    path.parent.mkdir(parents=True, exist_ok=True)


def _is_zarr(path: pathlib.Path) -> bool:
    return path.is_dir() and (path.suffix == ".zarr" or (path / "zarr.json").exists())


def _first_run_file(base_path: pathlib.Path, pattern: str) -> pathlib.Path:
    files = natsort.natsorted(base_path.glob(f"**/{pattern}", recurse_symlinks=True))
    if not files and pattern == "temperature_*.nc":
        files = natsort.natsorted(
            base_path.glob("**/out2d_*.nc", recurse_symlinks=True)
        )
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} found in {base_path}")
    return files[0]


def _xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon_r = np.deg2rad(lon)
    lat_r = np.deg2rad(lat)
    return np.column_stack(
        (np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r))
    )


def _orient_and_locate_faces(
    xyz: np.ndarray, faces: np.ndarray, block: int = 250_000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.sum(faces >= 0, axis=1)
    face_lon = np.empty(len(faces), dtype=np.float64)
    face_lat = np.empty(len(faces), dtype=np.float64)
    for start in range(0, len(faces), block):
        stop = min(start + block, len(faces))
        current = faces[start:stop]
        safe = np.maximum(current, 0)
        origin = xyz[safe[:, 0]]
        signed_area = np.zeros(len(current), dtype=np.float64)
        center = np.zeros_like(origin)
        for j in range(current.shape[1]):
            valid = current[:, j] >= 0
            center += np.where(valid[:, None], xyz[safe[:, j]], 0.0)
        for j in range(1, current.shape[1] - 1):
            valid = (current[:, j] >= 0) & (current[:, j + 1] >= 0)
            b = xyz[safe[:, j]]
            c = xyz[safe[:, j + 1]]
            numerator = np.einsum("ij,ij->i", origin, np.cross(b, c))
            denominator = (
                1.0
                + np.einsum("ij,ij->i", origin, b)
                + np.einsum("ij,ij->i", b, c)
                + np.einsum("ij,ij->i", c, origin)
            )
            signed_area += np.where(
                valid, 2.0 * np.arctan2(numerator, denominator), 0.0
            )
        for local in np.flatnonzero(signed_area < 0.0):
            n = counts[start + local]
            current[local, :n] = current[local, :n][::-1]
        norm = np.linalg.norm(center, axis=1)
        center = np.divide(
            center, norm[:, None], out=origin.copy(), where=norm[:, None] > 0.0
        )
        face_lon[start:stop] = np.degrees(np.arctan2(center[:, 1], center[:, 0]))
        face_lat[start:stop] = np.degrees(np.arcsin(np.clip(center[:, 2], -1.0, 1.0)))
    return faces, face_lon, face_lat


def _mesh_from_dataset(ds: xr.Dataset, block: int = 250_000) -> SchismMesh:
    missing = {NODE_X, NODE_Y, FACE_NODES}.difference(ds.variables)
    if missing:
        raise ValueError(f"SCHISM mesh variables missing: {sorted(missing)}")
    lon = np.asarray(ds[NODE_X].values, dtype=np.float64)
    lat = np.asarray(ds[NODE_Y].values, dtype=np.float64)
    raw = ds[FACE_NODES]
    start_index = int(raw.attrs.get("start_index", 1))
    values = np.asarray(raw.values)
    if values.ndim != 2 or values.shape[1] < 3:
        raise ValueError(
            f"{FACE_NODES} must have shape (n_face, n_max_face_nodes >= 3)"
        )
    valid = np.isfinite(values) & (values >= start_index)
    counts = valid.sum(axis=1)
    if np.any(counts < 3):
        raise ValueError("Every SCHISM face must contain at least three valid nodes")
    width = max(3, int(counts.max()))
    valid = valid[:, :width]
    counts = counts[:]
    expected = np.arange(width)[None, :] < counts[:, None]
    if not np.array_equal(valid, expected):
        raise ValueError(
            "Padded SCHISM connectivity must place all invalid nodes at row ends"
        )
    faces = np.full(valid.shape, -1, dtype=np.int32)
    valid_ids = values[:, :width][valid].astype(np.int64) - start_index
    if np.any((valid_ids < 0) | (valid_ids >= len(lon))):
        raise ValueError("SCHISM connectivity contains out-of-range node indices")
    faces[valid] = valid_ids.astype(np.int32)
    faces, face_lon, face_lat = _orient_and_locate_faces(
        _xyz(lon, lat), faces, block=block
    )
    return SchismMesh(lon, lat, faces, face_lon, face_lat, ds[NODE_X].dims[0])


def _mesh_from_hgrid(
    path: pathlib.Path, reference: xr.Dataset | None = None, block: int = 250_000
) -> SchismMesh:
    with read_fort14(path) as grid:
        mesh = _mesh_from_dataset(grid, block=block)
        if reference is not None:
            n_nodes = reference[NODE_X].size
            n_faces = reference[FACE_NODES].shape[0]
            if len(mesh.lon) != n_nodes or len(mesh.faces) != n_faces:
                raise ValueError(
                    f"{path} has {len(mesh.lon)} nodes/{len(mesh.faces)} faces, but the SCHISM "
                    f"output has {n_nodes} nodes/{n_faces} faces"
                )
    return mesh


def export_schism_ugrid(
    input_path: pathlib.Path | None,
    output_path: pathlib.Path,
    pattern: str = "temperature_*.nc",
    hgrid_path: pathlib.Path | None = None,
    overwrite: bool = False,
) -> pathlib.Path:
    output_path = pathlib.Path(output_path)
    _check_output(output_path, overwrite)
    if (input_path is None) == (hgrid_path is None):
        raise ValueError("Provide exactly one mesh source: input_path or hgrid_path")
    if hgrid_path is not None:
        mesh = _mesh_from_hgrid(pathlib.Path(hgrid_path))
    else:
        if input_path is None:
            raise ValueError("Provide input_path or hgrid_path")
        input_path = pathlib.Path(input_path)
        if _is_zarr(input_path):
            ds = xr.open_zarr(
                input_path, chunks=None, consolidated=False, mask_and_scale=False
            )
        elif input_path.is_file():
            ds = xr.open_dataset(input_path, mask_and_scale=False)
        else:
            ds = xr.open_dataset(
                _first_run_file(input_path, pattern), mask_and_scale=False
            )
        try:
            mesh = _mesh_from_dataset(ds)
        finally:
            ds.close()
    connectivity = np.where(mesh.faces >= 0, mesh.faces + 1, -1).astype(np.int32)
    out = xr.Dataset(
        data_vars={
            "mesh": (
                (),
                np.int32(0),
                {
                    "cf_role": "mesh_topology",
                    "topology_dimension": np.int32(2),
                    "node_coordinates": "node_lon node_lat",
                    "face_coordinates": "face_lon face_lat",
                    "face_node_connectivity": "face_nodes",
                },
            ),
            "face_nodes": (
                ("n_face", "n_max_face_nodes"),
                connectivity,
                {"cf_role": "face_node_connectivity", "start_index": np.int32(1)},
            ),
        },
        coords={
            "node_lon": (
                "n_node",
                mesh.lon,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
            "node_lat": (
                "n_node",
                mesh.lat,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "face_lon": (
                "n_face",
                mesh.face_lon,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
            "face_lat": (
                "n_face",
                mesh.face_lat,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
        },
    )
    out.to_netcdf(
        output_path,
        format="NETCDF4",
        encoding={"face_nodes": {"_FillValue": np.int32(-1), "dtype": "int32"}},
    )
    return output_path


def _coordinate_names(ds: xr.Dataset, var_name: str) -> tuple[str, str]:
    lon = next(
        (name for name in ("longitude", "lon") if name in ds[var_name].coords), None
    )
    lat = next(
        (name for name in ("latitude", "lat") if name in ds[var_name].coords), None
    )
    if lon is None or lat is None:
        lon = next(
            (name for name in ("longitude", "lon") if name in ds.variables), None
        )
        lat = next((name for name in ("latitude", "lat") if name in ds.variables), None)
    if lon is None or lat is None:
        raise ValueError("CMEMS longitude/latitude coordinates were not found")
    return lon, lat


def _regular_axis(values: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    original = np.asarray(values, dtype=np.float64)
    if original.ndim != 1 or len(original) < 2:
        raise ValueError(
            f"CMEMS {name} must be a one-dimensional axis with at least two cells"
        )
    differences = np.diff(original)
    step = float(np.median(differences))
    if step == 0.0 or not np.all(np.sign(differences) == np.sign(step)):
        raise ValueError(f"CMEMS {name} must be strictly monotonic")
    snapped = round(step * 12.0) / 12.0
    if snapped and np.isclose(step, snapped, rtol=2e-3, atol=2e-5):
        step = snapped
    if not np.allclose(differences, step, rtol=5e-3, atol=5e-5):
        raise ValueError(
            f"CMEMS {name} is not a regular axis; conservative bounds are ambiguous"
        )
    axis = original[0] + step * np.arange(len(original), dtype=np.float64)
    if name == "latitude":
        axis = np.clip(axis, -90.0, 90.0)
    bounds = np.column_stack((axis - step / 2.0, axis + step / 2.0))
    if name == "latitude":
        bounds = np.clip(bounds, -90.0, 90.0)
    return axis, bounds


def _cmems_surface(ds: xr.Dataset, var_name: str, first_time: bool) -> xr.DataArray:
    if var_name not in ds.variables:
        raise ValueError(f"CMEMS variable {var_name!r} not found")
    da = ds[var_name]
    for dim in ("depth", "deptht", "lev"):
        if dim in da.dims:
            da = da.isel({dim: 0}, drop=True)
            break
    if first_time and "time" in da.dims:
        da = da.isel(time=0, drop=True)
    lon_name, lat_name = _coordinate_names(ds, var_name)
    return (
        da.transpose("time", lat_name, lon_name)
        if "time" in da.dims
        else da.transpose(lat_name, lon_name)
    )


def _cmems_grid(
    ds: xr.Dataset, var_name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lon_name, lat_name = _coordinate_names(ds, var_name)
    lon, lon_bnds = _regular_axis(ds[lon_name].values, "longitude")
    lat, lat_bnds = _regular_axis(ds[lat_name].values, "latitude")
    return lon, lat, lon_bnds, lat_bnds


def export_cmems_cfgrid(
    cmems_path: pathlib.Path,
    output_path: pathlib.Path,
    var_name: str = "thetao",
    overwrite: bool = False,
) -> pathlib.Path:
    output_path = pathlib.Path(output_path)
    _check_output(output_path, overwrite)
    with xr.open_dataset(cmems_path, mask_and_scale=True) as ds:
        lon, lat, lon_bnds, lat_bnds = _cmems_grid(ds, var_name)
        surface_da = _cmems_surface(ds, var_name, first_time=True)
        surface = np.asarray(surface_da.values, dtype=np.float32)
        attrs = sanitize_attrs(surface_da.attrs)
    if surface.shape != (len(lat), len(lon)):
        raise ValueError(
            f"Unexpected CMEMS surface shape {surface.shape}; expected {(len(lat), len(lon))}"
        )
    fill = np.float32(1e20)
    for key in (
        "_FillValue",
        "missing_value",
        "scale_factor",
        "add_offset",
        "valid_min",
        "valid_max",
    ):
        attrs.pop(key, None)
    attrs["missing_value"] = fill
    out = xr.Dataset(
        data_vars={
            var_name: (
                ("latitude", "longitude"),
                np.where(np.isfinite(surface), surface, fill),
                attrs,
            ),
            "lon_bnds": (("longitude", "nv"), lon_bnds),
            "lat_bnds": (("latitude", "nv"), lat_bnds),
        },
        coords={
            "longitude": (
                "longitude",
                lon,
                {
                    "standard_name": "longitude",
                    "units": "degrees_east",
                    "bounds": "lon_bnds",
                },
            ),
            "latitude": (
                "latitude",
                lat,
                {
                    "standard_name": "latitude",
                    "units": "degrees_north",
                    "bounds": "lat_bnds",
                },
            ),
        },
    )
    out.to_netcdf(
        output_path,
        format="NETCDF4",
        encoding={
            var_name: {
                "_FillValue": fill,
                "dtype": "float32",
                "zlib": True,
                "complevel": 1,
            }
        },
    )
    return output_path


def load_esmf_weights(
    weights_path: pathlib.Path,
    n_source: int | None = None,
    n_destination: int | None = None,
) -> tuple[sp.csr_matrix, np.ndarray | None]:
    with xr.open_dataset(weights_path, mask_and_scale=False) as dw:
        n_a = dw.sizes.get("n_a", n_source)
        n_b = dw.sizes.get("n_b", n_destination)
        if n_a is None or n_b is None:
            raise ValueError(
                "Weight-only files need explicit n_source and n_destination sizes"
            )
        rows = np.asarray(dw["row"].values, dtype=np.int64) - 1
        cols = np.asarray(dw["col"].values, dtype=np.int64) - 1
        values = np.asarray(dw["S"].values, dtype=np.float32)
        frac_b = (
            np.asarray(dw["frac_b"].values, dtype=np.float32)
            if "frac_b" in dw
            else None
        )
    if len(rows) and (
        rows.min() < 0 or cols.min() < 0 or rows.max() >= n_b or cols.max() >= n_a
    ):
        raise ValueError(
            "ESMF row/col indices are outside the declared grid dimensions"
        )
    if frac_b is not None and len(frac_b) != n_b:
        raise ValueError("ESMF frac_b length does not match the destination grid")
    matrix = sp.csr_matrix((values, (rows, cols)), shape=(n_b, n_a), dtype=np.float32)
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix, frac_b


def esmf_weight_metadata(weights_path: pathlib.Path) -> dict[str, str]:
    with xr.open_dataset(weights_path, mask_and_scale=False) as dw:
        return {
            key: value.decode() if isinstance(value, bytes) else value
            for key, value in dw.attrs.items()
            if isinstance(value, (str, bytes))
        }


def _open_cmems(path: pathlib.Path, pattern: str) -> xr.Dataset:
    if path.is_file():
        return xr.open_dataset(path, mask_and_scale=True)
    files = natsort.natsorted(path.glob(f"**/{pattern}", recurse_symlinks=True))
    if not files:
        raise FileNotFoundError(f"No CMEMS files matching {pattern!r} found in {path}")
    return xr.open_mfdataset(
        files,
        combine="by_coords",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        mask_and_scale=True,
        parallel=False,
    )


def _open_temperature(
    path: pathlib.Path, pattern: str, exclude_last: int
) -> xr.Dataset:
    if _is_zarr(path):
        return xr.open_zarr(
            path, chunks={"time": -1}, consolidated=False, mask_and_scale=False
        )
    if path.is_file():
        return xr.open_dataset(path, chunks={"time": -1}, mask_and_scale=False)
    return open_schism_output(path, pattern, exclude_last=exclude_last)


def _temperature_da(ds: xr.Dataset, node_dim: str) -> xr.DataArray:
    name = find_nc_variable(ds, "temperature")
    if name is None and "sst" in ds.variables:
        name = "sst"
    if name is None:
        raise ValueError("Surface temperature was not found in the SCHISM input")
    da = ds[name]
    if LAYER_DIM in da.dims:
        da = da.isel({LAYER_DIM: -1}, drop=True)
    if "time" not in da.dims or node_dim not in da.dims:
        raise ValueError(f"SCHISM temperature must have time and {node_dim} dimensions")
    return da.transpose("time", node_dim)


def _unique_model_times(
    ds: xr.Dataset, da: xr.DataArray
) -> tuple[pd.DatetimeIndex, xr.DataArray]:
    raw = pd.DatetimeIndex(ds["time"].values)
    order = np.argsort(raw.values)
    sorted_values = raw.values[order]
    _, first = np.unique(sorted_values, return_index=True)
    indices = order[first]
    if len(indices) != len(raw):
        logger.warning(
            "Dropped %d duplicate SCHISM timestamps", len(raw) - len(indices)
        )
    return pd.DatetimeIndex(raw.values[indices]), da.isel(time=indices)


def _targets(times: pd.DatetimeIndex, frequency: str) -> list[CmemsTarget]:
    normalized = frequency.lower()
    if normalized in {"month", "monthly", "ms", "m"}:
        periods = times.to_period("M")
    elif normalized in {"day", "daily", "d"}:
        periods = times.to_period("D")
    else:
        raise ValueError("frequency must be 'monthly' or 'daily'")
    starts = periods.start_time
    if len(starts.unique()) != len(starts):
        raise ValueError("Several CMEMS timestamps fall in the same aggregation period")
    ends = (periods + 1).start_time
    return [
        CmemsTarget(i, time, start, end)
        for i, (time, start, end) in enumerate(zip(times, starts, ends))
    ]


def _aggregate_nodes(
    da: xr.DataArray,
    times: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    block: int,
    mask_missing: bool,
) -> np.ndarray:
    selected = np.flatnonzero((times >= start) & (times < end))
    total = np.zeros(da.shape[1], dtype=np.float64)
    count = np.zeros(da.shape[1], dtype=np.uint32)
    for first in range(int(selected[0]), int(selected[-1]) + 1, block):
        last = min(first + block, int(selected[-1]) + 1)
        values = np.asarray(da.isel(time=slice(first, last)).values)
        if mask_missing:
            values = mask_missing_values(values, da.attrs)
        valid = np.isfinite(values)
        total += np.where(valid, values, 0.0).sum(axis=0, dtype=np.float64)
        count += valid.sum(axis=0, dtype=np.uint32)
    mean = np.full(da.shape[1], np.nan, dtype=np.float64)
    np.divide(total, count, out=mean, where=count > 0)
    return mean.astype(np.float32)


def _nodes_to_elements(
    nodes: np.ndarray, faces: np.ndarray, block: int = 250_000
) -> np.ndarray:
    elements = np.empty(len(faces), dtype=np.float32)
    for start in range(0, len(faces), block):
        stop = min(start + block, len(faces))
        connectivity = faces[start:stop]
        valid_nodes = connectivity >= 0
        values = nodes[np.maximum(connectivity, 0)]
        valid = valid_nodes & np.isfinite(values)
        total = np.where(valid, values, 0.0).sum(axis=1, dtype=np.float64)
        count = valid.sum(axis=1)
        mean = np.full(len(connectivity), np.nan, dtype=np.float64)
        np.divide(total, count, out=mean, where=count > 0)
        elements[start:stop] = mean.astype(np.float32)
    return elements


def _normalization_base(
    matrix: sp.csr_matrix, frac_b: np.ndarray | None, normalization: str
) -> np.ndarray:
    normalized = normalization.lower()
    if normalized == "fracarea":
        return np.asarray(
            matrix @ np.ones(matrix.shape[1], dtype=np.float32), dtype=np.float32
        )
    if normalized in {"destarea", "dstarea"}:
        if frac_b is None:
            raise ValueError("Destination-area normalized weights require frac_b")
        return frac_b.astype(np.float32, copy=True)
    raise ValueError(
        f"Unsupported ESMF normalization {normalization!r}; use fracarea or destarea"
    )


def _apply_weights(
    matrix: sp.csr_matrix, elements: np.ndarray, base_norm: np.ndarray
) -> np.ndarray:
    valid = np.isfinite(elements)
    numerator = np.asarray(matrix @ np.where(valid, elements, 0.0), dtype=np.float32)
    denominator = (
        np.asarray(matrix @ valid.astype(np.float32), dtype=np.float32)
        if not valid.all()
        else base_norm
    )
    result = np.full(matrix.shape[0], np.nan, dtype=np.float32)
    np.divide(numerator, denominator, out=result, where=np.abs(denominator) > 1e-12)
    return result


def _sector_features(path: pathlib.Path | None) -> list[dict]:
    if path is None:
        text = resources.files("spost").joinpath(SECTORS_RESOURCE).read_text()
    else:
        text = path.read_text()
    return json.loads(text)["features"]


def _basin_labels(
    lon: np.ndarray, lat: np.ndarray, sectors_path: pathlib.Path | None
) -> tuple[np.ndarray, list[str]]:
    labels = np.zeros((len(lat), len(lon)), dtype=np.int16)
    names: list[str] = []
    for feature in _sector_features(sectors_path):
        name = str(feature["properties"]["name"])
        if name in names:
            raise ValueError(f"Duplicate maritime sector name {name!r}")
        names.append(name)
        geometry = shape(feature["geometry"])
        if not geometry.is_valid:
            geometry = shapely.make_valid(geometry)
        if geometry.is_empty:
            continue
        min_lon, min_lat, max_lon, max_lat = geometry.bounds
        if np.all(np.diff(lon) > 0):
            x0 = max(0, int(np.searchsorted(lon, min_lon, side="left")) - 1)
            x1 = min(len(lon), int(np.searchsorted(lon, max_lon, side="right")) + 1)
        else:
            x0, x1 = 0, len(lon)
        if np.all(np.diff(lat) > 0):
            y0 = max(0, int(np.searchsorted(lat, min_lat, side="left")) - 1)
            y1 = min(len(lat), int(np.searchsorted(lat, max_lat, side="right")) + 1)
        else:
            y0, y1 = 0, len(lat)
        if x0 >= x1 or y0 >= y1:
            continue
        inside = shapely.contains_xy(geometry, lon[None, x0:x1], lat[y0:y1, None])
        region = labels[y0:y1, x0:x1]
        region[inside & (region == 0)] = len(names)
    return labels, ["Global", *names]


def _basin_metrics(
    model: np.ndarray,
    cmems: np.ndarray,
    frac_b: np.ndarray,
    labels: np.ndarray,
    latitude: np.ndarray,
    n_basins: int,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(model) & np.isfinite(cmems) & (frac_b > 0.0)
    bias = np.full(n_basins, np.nan, dtype=np.float32)
    rmse = np.full(n_basins, np.nan, dtype=np.float32)
    if not valid.any():
        return bias, rmse
    difference = (model - cmems)[valid].astype(np.float64)
    weights = np.broadcast_to(np.cos(np.deg2rad(latitude))[:, None], model.shape)[valid]
    weights = weights.astype(np.float64)
    bias[0] = np.sum(weights * difference) / np.sum(weights)
    rmse[0] = np.sqrt(np.sum(weights * difference**2) / np.sum(weights))
    sector = labels[valid]
    weight_sums = np.bincount(sector, weights=weights, minlength=len(bias))
    bias_sums = np.bincount(sector, weights=weights * difference, minlength=len(bias))
    square_sums = np.bincount(
        sector, weights=weights * difference**2, minlength=len(bias)
    )
    occupied = weight_sums > 0.0
    occupied[0] = False
    bias[occupied] = bias_sums[occupied] / weight_sums[occupied]
    rmse[occupied] = np.sqrt(square_sums[occupied] / weight_sums[occupied])
    return bias, rmse


def _create_float_array(
    group: zarr.Group,
    name: str,
    shape: tuple[int, ...],
    dims: tuple[str, ...],
    chunks: tuple[int, ...],
    attrs: dict,
    clevel: int,
) -> None:
    group.create_array(
        name=name,
        shape=shape,
        dtype="float32",
        chunks=chunks,
        dimension_names=dims,
        attributes=attrs,
        fill_value=np.nan,
        compressors=(get_compressor(clevel),),
    )


def _create_string_array(
    group: zarr.Group, name: str, values: list[str], dim: str
) -> None:
    group.create_array(
        name=name,
        data=np.asarray(values, dtype=np.dtypes.StringDType()),
        chunks=(max(1, len(values)),),
        dimension_names=(dim,),
        fill_value="",
    )


def _create_comparison_store(
    store_path: pathlib.Path,
    model: str,
    times: pd.DatetimeIndex,
    latitude: np.ndarray,
    longitude: np.ndarray,
    basins: list[str],
    frequency: str,
    cmems_variable: str,
    clevel: int,
) -> zarr.Group:
    group = zarr.create_group(store=store_path, overwrite=False, zarr_format=3)
    n_model, n_time, n_basin = 1, len(times), len(basins)
    n_lat, n_lon = len(latitude), len(longitude)
    _create_string_array(group, "model", [model], "model")
    _create_string_array(group, "basin", basins, "basin")
    _create_string_array(group, "regrid_method", [""], "model")
    _create_string_array(group, "fraction_source", [""], "model")
    group.create_array(
        name="regrid_complete",
        shape=(n_model, n_time),
        dtype="bool",
        chunks=(1, max(1, n_time)),
        dimension_names=("model", "time"),
        fill_value=False,
    )
    group.create_array(
        name="time",
        data=times.astype("datetime64[ns]").asi8 // 1_000_000_000,
        chunks=(max(1, n_time),),
        dimension_names=("time",),
        attributes={
            "units": "seconds since 1970-01-01",
            "calendar": "proleptic_gregorian",
        },
    )
    for name, values, standard_name, units in (
        ("latitude", latitude, "latitude", "degrees_north"),
        ("longitude", longitude, "longitude", "degrees_east"),
    ):
        group.create_array(
            name=name,
            data=values,
            chunks=(len(values),),
            dimension_names=(name,),
            attributes={"standard_name": standard_name, "units": units},
        )
    y_chunk, x_chunk = min(512, n_lat), min(512, n_lon)
    _create_float_array(
        group,
        "sst_model",
        (n_model, n_time, n_lat, n_lon),
        ("model", "time", "latitude", "longitude"),
        (1, 1, y_chunk, x_chunk),
        {
            "long_name": "Conservatively regridded SCHISM surface temperature",
            "units": "degC",
        },
        clevel,
    )
    _create_float_array(
        group,
        "sst_cmems",
        (n_time, n_lat, n_lon),
        ("time", "latitude", "longitude"),
        (1, y_chunk, x_chunk),
        {"long_name": "CMEMS surface temperature", "units": "degC"},
        clevel,
    )
    _create_float_array(
        group,
        "frac_b",
        (n_model, n_lat, n_lon),
        ("model", "latitude", "longitude"),
        (1, y_chunk, x_chunk),
        {"long_name": "Destination wet coverage fraction", "units": "1"},
        clevel,
    )
    for name, long_name in (
        ("basin_bias", "Area-weighted SST model minus CMEMS bias"),
        ("basin_rmse", "Area-weighted SST RMSE"),
    ):
        _create_float_array(
            group,
            name,
            (n_model, n_basin, n_time),
            ("model", "basin", "time"),
            (1, n_basin, 1),
            {"long_name": long_name, "units": "degC"},
            clevel,
        )
    group.attrs.update(
        {
            "Conventions": "CF-1.12",
            "aggregation_frequency": frequency,
            "cmems_variable": cmems_variable,
        }
    )
    return group


def _resize_existing_store(
    group: zarr.Group,
    models: list[str],
    times: pd.DatetimeIndex,
    n_basin: int,
    n_lat: int,
    n_lon: int,
) -> None:
    n_model, n_time = len(models), len(times)
    group["model"].resize(n_model)
    group["basin"].resize(n_basin)
    group["time"].resize(n_time)
    group["regrid_method"].resize(n_model)
    group["fraction_source"].resize(n_model)
    group["regrid_complete"].resize((n_model, n_time))
    group["sst_model"].resize((n_model, n_time, n_lat, n_lon))
    group["sst_cmems"].resize((n_time, n_lat, n_lon))
    group["frac_b"].resize((n_model, n_lat, n_lon))
    group["basin_bias"].resize((n_model, n_basin, n_time))
    group["basin_rmse"].resize((n_model, n_basin, n_time))
    for index, model in enumerate(models):
        group["model"][index] = model
    for index, time in enumerate(times):
        group["time"][index] = np.int64(time.value // 1_000_000_000)


def _prepare_comparison_store(
    store_path: pathlib.Path,
    model: str,
    times: pd.DatetimeIndex,
    latitude: np.ndarray,
    longitude: np.ndarray,
    basins: list[str],
    frequency: str,
    cmems_variable: str,
    clevel: int,
    overwrite: bool,
) -> tuple[zarr.Group, int, dict[pd.Timestamp, int], list[pd.Timestamp], int]:
    existing_models: list[str] = []
    existing_times = pd.DatetimeIndex([])
    if (store_path / "zarr.json").exists():
        with xr.open_zarr(
            store_path, chunks=None, consolidated=False, mask_and_scale=False
        ) as old:
            required = {
                "sst_model",
                "sst_cmems",
                "frac_b",
                "basin_bias",
                "basin_rmse",
                "regrid_complete",
            }
            if not required.issubset(old.variables):
                raise ValueError(
                    f"Existing store is not an SST comparison store: {store_path}"
                )
            if old.sizes["latitude"] != len(latitude) or old.sizes["longitude"] != len(
                longitude
            ):
                raise ValueError(
                    "CMEMS grid shape differs from the existing comparison store"
                )
            np.testing.assert_allclose(
                old["latitude"].values, latitude, rtol=0.0, atol=1e-8
            )
            np.testing.assert_allclose(
                old["longitude"].values, longitude, rtol=0.0, atol=1e-8
            )
            old_basins = [str(value) for value in old["basin"].values]
            if old_basins != basins:
                raise ValueError(
                    "Maritime sectors differ from those in the existing comparison store"
                )
            if old.attrs.get("aggregation_frequency", frequency) != frequency:
                raise ValueError(
                    "Aggregation frequency differs from the existing comparison store"
                )
            if old.attrs.get("cmems_variable", cmems_variable) != cmems_variable:
                raise ValueError(
                    "CMEMS variable differs from the existing comparison store"
                )
            existing_models = [str(value) for value in old["model"].values]
            existing_times = pd.DatetimeIndex(old["time"].values)
        group = zarr.open_group(store=store_path, mode="r+", use_consolidated=False)
    elif store_path.exists():
        raise FileExistsError(f"Output exists and is not a Zarr v3 store: {store_path}")
    else:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        group = _create_comparison_store(
            store_path,
            model,
            times,
            latitude,
            longitude,
            basins,
            frequency,
            cmems_variable,
            clevel,
        )
        return group, 0, {time: i for i, time in enumerate(times)}, list(times), 0
    genuinely_new = times.difference(existing_times).sort_values()
    if (
        len(genuinely_new)
        and len(existing_times)
        and genuinely_new[0] <= existing_times[-1]
    ):
        raise ValueError(
            "New periods must be later than all existing store times; append-only time layout"
        )
    models = [*existing_models]
    if model not in models:
        models.append(model)
    all_times = existing_times.append(genuinely_new)
    _resize_existing_store(
        group, models, all_times, len(basins), len(latitude), len(longitude)
    )
    model_index = models.index(model)
    time_indices = {time: i for i, time in enumerate(all_times)}
    pending = [
        time
        for time in times
        if overwrite
        or time not in existing_times
        or model not in existing_models
        or not bool(group["regrid_complete"][model_index, time_indices[time]])
    ]
    for time in pending:
        group["regrid_complete"][model_index, time_indices[time]] = False
    return group, model_index, time_indices, pending, len(existing_times)


def _consolidate(store_path: pathlib.Path) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Consolidated metadata is currently not part.*"
        )
        zarr.consolidate_metadata(store_path)


def regrid_sst(
    input_path: pathlib.Path,
    weights_path: pathlib.Path,
    cmems_path: pathlib.Path,
    store_path: pathlib.Path,
    model: str,
    pattern: str = "temperature_*.nc",
    hgrid_path: pathlib.Path | None = None,
    cmems_pattern: str = "*.nc",
    cmems_variable: str = "thetao",
    frequency: str = "monthly",
    sectors_path: pathlib.Path | None = None,
    block: int = 12,
    face_block: int = 250_000,
    clevel: int = 3,
    exclude_last: int = 0,
    mask_missing: bool = True,
    allow_missing_fraction: bool = False,
    overwrite: bool = False,
) -> pathlib.Path:
    input_path = pathlib.Path(input_path)
    weights_path = pathlib.Path(weights_path)
    cmems_path = pathlib.Path(cmems_path)
    store_path = pathlib.Path(store_path)
    frequency = {
        "month": "monthly",
        "monthly": "monthly",
        "ms": "monthly",
        "m": "monthly",
        "day": "daily",
        "daily": "daily",
        "d": "daily",
    }.get(frequency.lower(), frequency.lower())
    if frequency not in {"monthly", "daily"}:
        raise ValueError("frequency must be 'monthly' or 'daily'")
    if block < 1 or face_block < 1:
        raise ValueError("block and face_block must be positive")
    cmems_ds = _open_cmems(cmems_path, cmems_pattern)
    schism_ds = _open_temperature(input_path, pattern, exclude_last)
    try:
        lon, lat, _, _ = _cmems_grid(cmems_ds, cmems_variable)
        cmems_da = _cmems_surface(cmems_ds, cmems_variable, first_time=False)
        cmems_times = pd.DatetimeIndex(cmems_da["time"].values)
        if not cmems_times.is_monotonic_increasing or not cmems_times.is_unique:
            raise ValueError("CMEMS timestamps must be strictly increasing and unique")
        if hgrid_path is None:
            mesh = _mesh_from_dataset(schism_ds, block=face_block)
        else:
            mesh = _mesh_from_hgrid(
                pathlib.Path(hgrid_path), reference=schism_ds, block=face_block
            )
        temperature = _temperature_da(schism_ds, mesh.node_dim)
        model_times, temperature = _unique_model_times(schism_ds, temperature)
        targets = []
        for target in _targets(cmems_times, frequency):
            if np.any((model_times >= target.start) & (model_times < target.end)):
                targets.append(target)
            else:
                logger.warning(
                    "No SCHISM samples for CMEMS period %s; skipping", target.time
                )
        if not targets:
            raise ValueError("No overlapping SCHISM and CMEMS aggregation periods")
        matrix, frac_b = load_esmf_weights(
            weights_path, n_source=len(mesh.faces), n_destination=len(lat) * len(lon)
        )
        metadata = esmf_weight_metadata(weights_path)
        normalization = metadata.get(
            "normalization", "destarea" if frac_b is not None else ""
        )
        if not normalization:
            raise ValueError(
                "Weight-only file has no normalization attribute; use a full ESMF weight file"
            )
        if frac_b is None and normalization.lower() in {"destarea", "dstarea"}:
            frac_b = np.asarray(
                matrix @ np.ones(matrix.shape[1], dtype=np.float32), dtype=np.float32
            )
            fraction_source = "derived from destination-area weights"
        elif frac_b is None:
            if not allow_missing_fraction:
                raise ValueError(
                    "Fraction-area weight-only files do not contain frac_b. Generate full weights "
                    "(without --weight_only), or explicitly allow binary mapped coverage."
                )
            frac_b = (matrix.getnnz(axis=1) > 0).astype(np.float32)
            fraction_source = "binary mapped coverage; not ESMF frac_b"
            logger.warning(
                "Using binary mapped coverage because the weight-only file has no frac_b"
            )
        else:
            fraction_source = "ESMF frac_b"
        base_norm = _normalization_base(matrix, frac_b, normalization)
        labels, basins = _basin_labels(lon, lat, sectors_path)
        target_times = pd.DatetimeIndex([target.time for target in targets])
        group, model_index, time_indices, pending, n_existing_times = (
            _prepare_comparison_store(
                store_path,
                model,
                target_times,
                lat,
                lon,
                basins,
                frequency,
                cmems_variable,
                clevel,
                overwrite,
            )
        )
        if not pending:
            _consolidate(store_path)
            return store_path
        group["regrid_method"][model_index] = metadata.get(
            "map_method", metadata.get("ESMF_regrid_method", "unknown")
        )
        group["fraction_source"][model_index] = fraction_source
        group["frac_b"][model_index] = frac_b.reshape(len(lat), len(lon))
        pending_times = set(pending)
        for target in targets:
            if target.time not in pending_times:
                continue
            nodes = _aggregate_nodes(
                temperature, model_times, target.start, target.end, block, mask_missing
            )
            elements = _nodes_to_elements(nodes, mesh.faces, block=face_block)
            regridded = _apply_weights(matrix, elements, base_norm).reshape(
                len(lat), len(lon)
            )
            observed = np.asarray(
                cmems_da.isel(time=target.index).values, dtype=np.float32
            )
            observed = np.where(np.isfinite(observed), observed, np.nan).astype(
                np.float32
            )
            regridded[
                (frac_b.reshape(regridded.shape) <= 0.0) | ~np.isfinite(observed)
            ] = np.nan
            time_index = time_indices[target.time]
            if time_index < n_existing_times:
                previous = np.asarray(group["sst_cmems"][time_index])
                if np.isfinite(previous).any():
                    if not np.allclose(
                        previous, observed, rtol=1e-6, atol=1e-6, equal_nan=True
                    ):
                        raise ValueError(
                            f"CMEMS data at {target.time} differ from the shared store slice"
                        )
                else:
                    group["sst_cmems"][time_index] = observed
            else:
                group["sst_cmems"][time_index] = observed
            group["sst_model"][model_index, time_index] = regridded
            bias, rmse = _basin_metrics(
                regridded,
                observed,
                frac_b.reshape(regridded.shape),
                labels,
                lat,
                len(basins),
            )
            group["basin_bias"][model_index, :, time_index] = bias
            group["basin_rmse"][model_index, :, time_index] = rmse
            group["regrid_complete"][model_index, time_index] = True
            logger.info("Wrote %s %s", model, target.time)
        _consolidate(store_path)
    finally:
        schism_ds.close()
        cmems_ds.close()
    return store_path
