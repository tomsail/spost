import functools
import logging
import pathlib
import typing as ty
from collections.abc import Sequence

import multifutures as mf
import numpy as np
import xarray as xr
import zarr.codecs

from ._utils import open_schism_output
from ._utils import sanitize_attrs

logger = logging.getLogger(__name__)


STATIC_VARIABLES = [
    "SCHISM_hgrid_edge_nodes",
    "SCHISM_hgrid_edge_x",
    "SCHISM_hgrid_edge_y",
    "SCHISM_hgrid_face_nodes",
    "SCHISM_hgrid_face_x",
    "SCHISM_hgrid_face_y",
    "SCHISM_hgrid_node_x",
    "SCHISM_hgrid_node_y",
    "crs",
    "depth",
    "time",
]

VELOCITY_X = "depth_average_velocity_x"
VELOCITY_Y = "depth_average_velocity_y"
VELOCITY_MAGNITUDE = "velocity_magnitude"
VELOCITY_ANGLE = "velocity_angle"
# Source attributes worth carrying over so downstream plotting keeps working.
_INHERITED_VELOCITY_ATTRS = ("grid_mapping", "mesh", "location")

class VariableSpec(ty.TypedDict):
    nc_variable: str
    zarr_variable: str
    pattern: str


VARIABLE_SPECS: dict[str, VariableSpec] = {
    "elevation": {
        "nc_variable": "elevation",
        "zarr_variable": "elevation",
        "pattern": "out2d_*.nc",
    },
    "depth_average_velocity_x": {
        "nc_variable": "depthAverageVelX",
        "zarr_variable": "depth_average_velocity_x",
        "pattern": "out2d_*.nc",
    },
    "depth_average_velocity_y": {
        "nc_variable": "depthAverageVelY",
        "zarr_variable": "depth_average_velocity_y",
        "pattern": "out2d_*.nc",
    },
    "salinity": {
        "nc_variable": "salinity",
        "zarr_variable": "sss",
        "pattern": "salinity_*.nc",
    },
    "temperature": {
        "nc_variable": "temperature",
        "zarr_variable": "sst",
        "pattern": "temperature_*.nc",
    },
}

# Alternative netCDF names seen across SCHISM versions/output formats. The
# canonical name in VARIABLE_SPECS is tried first, then these, then the CF
# ``standard_name`` lookup below. This keeps older outputs working while
# supporting newer CF-1.12 style out2d/salinity/temperature files.
NC_VARIABLE_ALIASES: dict[str, tuple[str, ...]] = {
    "elevation": ("elev",),
    "depth_average_velocity_x": (
        "depthAverageVelocityX",
        "depthAverageVelU",
        "depth_average_velocity_x",
    ),
    "depth_average_velocity_y": (
        "depthAverageVelocityY",
        "depthAverageVelV",
        "depth_average_velocity_y",
    ),
    "salinity": ("salt",),
    "temperature": ("temp",),
}

# CF ``standard_name`` fallbacks: the newer writer is CF compliant, so a
# variable can still be identified from metadata if it was renamed.
NC_STANDARD_NAMES: dict[str, tuple[str, ...]] = {
    "elevation": ("sea_surface_height_above_geoid",),
    "depth_average_velocity_x": (
        "barotropic_eastward_sea_water_velocity",
        "barotropic_sea_water_x_velocity",
    ),
    "depth_average_velocity_y": (
        "barotropic_northward_sea_water_velocity",
        "barotropic_sea_water_y_velocity",
    ),
    "salinity": ("sea_water_salinity",),
    "temperature": ("sea_water_temperature",),
}

# Attributes holding the sentinel used for missing data by the SCHISM writer.
_MISSING_VALUE_ATTRS = ("missing_value", "_FillValue")


def normalize_variables(variables: Sequence[str] | str | None) -> list[str]:
    """Normalize a variable selection to a list of canonical keys.

    Accepts comma/whitespace separated tokens (``"elevation,salinity"``, as
    produced by quoting the CLI argument or by a TOML config entry) as well as
    the already-split form (``["elevation", "salinity"]``). Order is preserved
    and duplicates dropped. ``None``/empty means ``["all"]``.
    """
    if variables is None:
        return ["all"]
    if isinstance(variables, str):
        variables = [variables]
    out: list[str] = []
    for token in variables:
        for part in str(token).replace(",", " ").split():
            if part not in out:
                out.append(part)
    return out or ["all"]


def find_nc_variable(ds: xr.Dataset, variable: str) -> str | None:
    """Locate the netCDF variable backing ``variable`` in ``ds``.

    Resolution order: canonical name, known aliases, CF ``standard_name``.
    Returns ``None`` when the variable is absent from the file.
    """
    spec = VARIABLE_SPECS[variable]
    for name in (spec["nc_variable"], *NC_VARIABLE_ALIASES.get(variable, ())):
        if name in ds.variables:
            return name
    wanted = {s.lower() for s in NC_STANDARD_NAMES.get(variable, ())}
    if wanted:
        for name, var in ds.variables.items():
            if str(var.attrs.get("standard_name", "")).lower() in wanted:
                return str(name)
    return None


def resolve_specs(
    base_path: pathlib.Path,
    variables: Sequence[str] | str | None,
    exclude_last: int = 0,
) -> list[tuple[str, VariableSpec]]:
    """Resolve requested variables against what the run actually contains.

    Returns ``(key, spec)`` pairs where ``spec["nc_variable"]`` is the concrete
    name found in the files. With ``["all"]``, anything absent (e.g.
    depth-averaged velocities that were not switched on in ``param.nml``, or a
    run without salinity/temperature output) is skipped with a warning;
    explicitly requested variables that are missing raise ``ValueError``.
    """
    keys = normalize_variables(variables)
    select_all = "all" in keys
    if select_all:
        keys = list(VARIABLE_SPECS)
    unknown = [k for k in keys if k not in VARIABLE_SPECS]
    if unknown:
        raise ValueError(f"Invalid variable(s): {unknown}. Valid options: {list(VARIABLE_SPECS)}")

    datasets: dict[str, xr.Dataset | None] = {}
    resolved: list[tuple[str, VariableSpec]] = []
    missing: list[str] = []
    try:
        for key in keys:
            spec = VARIABLE_SPECS[key]
            pattern = spec["pattern"]
            if pattern not in datasets:
                try:
                    datasets[pattern] = open_schism_output(base_path, pattern, exclude_last=exclude_last)
                except FileNotFoundError:
                    logger.warning("No files matching %r under %s", pattern, base_path)
                    datasets[pattern] = None
            ds = datasets[pattern]
            nc_variable = None if ds is None else find_nc_variable(ds, key)
            if nc_variable is None:
                missing.append(key)
                continue
            resolved.append((key, ty.cast(VariableSpec, {**spec, "nc_variable": nc_variable})))
    finally:
        for ds in datasets.values():
            if ds is not None:
                ds.close()

    if missing:
        if select_all:
            logger.warning("Skipping variables not present in %s: %s", base_path, missing)
        else:
            raise ValueError(f"Variable(s) not found in the SCHISM output under {base_path}: {missing}")
    if not resolved:
        raise ValueError(f"None of the requested variables were found under {base_path}")
    return resolved


def missing_value_sentinels(attrs: dict) -> list[float]:
    """Missing-data sentinels declared by a SCHISM variable's attributes."""
    sentinels: list[float] = []
    for key in _MISSING_VALUE_ATTRS:
        if key not in attrs:
            continue
        for value in np.atleast_1d(np.asarray(attrs[key])).ravel():
            try:
                sentinels.append(float(value))
            except (TypeError, ValueError):
                continue
    return sentinels


def mask_missing_values(data: np.ndarray, attrs: dict) -> np.ndarray:
    """Replace declared missing-value sentinels with NaN (float arrays only).

    The newer SCHISM writer declares ``missing_value = 9.96921e+36`` on 3D
    fields (salinity/temperature) for dry/below-bottom nodes, and the files are
    opened with ``mask_and_scale=False``, so without this the raw sentinel would
    land in the zarr store and wreck downstream statistics and rendering.
    """
    sentinels = missing_value_sentinels(attrs)
    if not sentinels or not np.issubdtype(data.dtype, np.floating):
        return data
    mask = np.zeros(data.shape, dtype=bool)
    for sentinel in sentinels:
        if np.isnan(sentinel):
            continue
        mask |= data == np.asarray(sentinel, dtype=data.dtype)
    if mask.any():
        data = np.where(mask, np.asarray(np.nan, dtype=data.dtype), data)
    return data


def _variable_attrs(da: xr.DataArray, mask_missing: bool = False) -> dict:
    """Attributes to store in zarr for a source variable.

    Float ``_FillValue`` attributes are dropped: the zarr arrays are created
    with ``fill_value=None``, and xarray's zarr backend expects a base64-encoded
    float there, so keeping a plain float makes the store unreadable. When the
    data itself has been NaN-masked, the (now stale) ``missing_value`` sentinel
    is dropped as well.
    """
    attrs = sanitize_attrs(da.attrs)
    if isinstance(attrs.get("_FillValue"), float):
        del attrs["_FillValue"]
    if mask_missing and missing_value_sentinels(da.attrs):
        for key in _MISSING_VALUE_ATTRS:
            attrs.pop(key, None)
    return attrs


def get_compressor(clevel: int = 3) -> zarr.codecs.BloscCodec:
    return zarr.codecs.BloscCodec(cname="zstd", clevel=clevel, shuffle="bitshuffle", blocksize=0)


def initialize_store(
    base_path: pathlib.Path,
    store_path: pathlib.Path,
    overwrite: bool = False,
    exclude_last: int = 0,
):
    group = zarr.create_group(store=store_path, overwrite=overwrite, zarr_format=3)
    ds = open_schism_output(base_path, "out2d_*.nc", exclude_last=exclude_last)
    for var in STATIC_VARIABLES:
        if var not in ds.variables:
            logger.warning("Static variable %r missing from the SCHISM output, skipping", var)
            continue
        da = ds[var]
        group.create_array(
            name=var,
            data=da.values,
            dimension_names=da.dims,
            attributes=_variable_attrs(da),
            chunks=da.shape,
            overwrite=True,
            fill_value=None,
        )
    # SCHISM_hgrid datatype is bytes which is not supported by zarr, so we need to change it via `.astype()`
    var = "SCHISM_hgrid"
    da = ds[var]
    group.create_array(
        name=var,
        data=da.values.astype(np.bool_),
        dimension_names=da.dims,
        attributes=_variable_attrs(da),
        chunks=da.shape,
        overwrite=True,
        fill_value=None,
    )


def create_2D_array(
    base_path: pathlib.Path,
    store_path: pathlib.Path,
    nc_variable: str,
    pattern: str,
    zarr_variable: str,
    clevel: int = 3,
    node_chunk: int = 500,
    node_shard: int = 50000,
    exclude_last: int = 0,
    mask_missing: bool = True,
):
    group = zarr.open_group(store=store_path)
    ds = open_schism_output(base_path, pattern, exclude_last=exclude_last)
    da = ds[nc_variable]
    # If 3D variable, convert to 2D by selecting the top layer
    if "nSCHISM_vgrid_layers" in da.dims:
        da = da.isel(nSCHISM_vgrid_layers=-1)
    group.create_array(
        name=zarr_variable,
        shape=da.shape,
        dtype=da.dtype,
        dimension_names=da.dims,
        attributes=_variable_attrs(da, mask_missing),
        chunks=(len(da.time), node_chunk),
        shards=(len(da.time), node_shard),
        overwrite=True,
        # NaN fill: unwritten shards (crashed/interrupted extraction) must read
        # back as NaN, not silently as 0 like the default fill would give.
        fill_value=np.nan if np.issubdtype(da.dtype, np.floating) else None,
        compressors=(get_compressor(clevel),),
    )


def process_spatial_chunk(
    store_path: pathlib.Path,
    zarr_variable: str,
    base_path: pathlib.Path,
    pattern: str,
    nc_variable: str,
    exclude_last: int,
    mask_missing: bool,
    node_start: int,
    node_end: int,
):
    # Read only this shard's node slab: loading the whole (time, node) array at
    # once needs tens of GB on the global mesh and OOMs on login nodes.
    with open_schism_output(base_path, pattern, exclude_last=exclude_last) as ds:
        da = ds[nc_variable]
        if "nSCHISM_vgrid_layers" in da.dims:
            da = da.isel(nSCHISM_vgrid_layers=-1)
        data = da[:, node_start:node_end].values
        if mask_missing:
            data = mask_missing_values(data, da.attrs)
    group = zarr.open_group(store_path)
    group[zarr_variable][:, node_start:node_end] = data


def populate_array(
    base_path: pathlib.Path,
    store_path: pathlib.Path,
    nc_variable: str,
    zarr_variable: str,
    pattern: str,
    node_shard: int = 50000,
    workers: int = 12,
    exclude_last: int = 0,
    mask_missing: bool = True,
):
    # Resolve the node count lazily; shards read their own slab (see
    # process_spatial_chunk), so peak memory is ~workers x shard size.
    with open_schism_output(base_path, pattern, exclude_last=exclude_last) as ds:
        n_nodes = ds[nc_variable].shape[1]
    # Partition writes by shard, not chunk: a sub-shard write is a read-modify-write
    # of the whole shard, so concurrent writers sharing a shard clobber each other.
    # Processes, not threads: concurrent netCDF4/HDF5 reads from threads segfault
    # unless HDF5 is built with --enable-threadsafe (it usually isn't on HPC).
    node_shard_ranges = [(i, min(i + node_shard, n_nodes)) for i in range(0, n_nodes, node_shard)]
    _ = mf.multiprocess(
        func=functools.partial(
            process_spatial_chunk,
            store_path=store_path,
            zarr_variable=zarr_variable,
            base_path=base_path,
            pattern=pattern,
            nc_variable=nc_variable,
            exclude_last=exclude_last,
            mask_missing=mask_missing,
        ),
        func_kwargs=[
            dict(node_start=ss, node_end=ee)
            for ss, ee in node_shard_ranges
        ],
        max_workers=workers,
        include_kwargs=False,
        check=True,
    )


def _write_velocity_shard(store_path: pathlib.Path, node_start: int, node_end: int):
    group = zarr.open_group(store_path)
    vx = group[VELOCITY_X][:, node_start:node_end]
    vy = group[VELOCITY_Y][:, node_start:node_end]
    group[VELOCITY_MAGNITUDE][:, node_start:node_end] = np.hypot(vx, vy)
    group[VELOCITY_ANGLE][:, node_start:node_end] = np.degrees(np.arctan2(vy, vx))


def derive_velocity_polar(
    store_path: pathlib.Path,
    clevel: int = 3,
    workers: int = 12,
):
    """Add ``velocity_magnitude`` (m s-1) and ``velocity_angle`` (degrees,
    ``atan2(vy, vx)`` math convention) derived from the depth-averaged velocity
    components already present in ``store_path``, mirroring their layout."""
    group = zarr.open_group(store=store_path)
    src = group[VELOCITY_X]
    inherited = {k: src.attrs[k] for k in _INHERITED_VELOCITY_ATTRS if k in src.attrs}
    for name, long_name, units in (
        (VELOCITY_MAGNITUDE, "depth-averaged velocity magnitude", "m s-1"),
        (VELOCITY_ANGLE, "depth-averaged velocity direction (atan2(vy, vx))", "degree"),
    ):
        group.create_array(
            name=name,
            shape=src.shape,
            dtype="float32",
            dimension_names=src.metadata.dimension_names,
            attributes={**inherited, "long_name": long_name, "units": units},
            chunks=src.chunks,
            shards=src.shards,
            overwrite=True,
            fill_value=np.nan,
            compressors=(get_compressor(clevel),),
        )
    zarr.consolidate_metadata(store_path)
    n_nodes = src.shape[1]
    node_shard = (src.shards or src.chunks)[1]
    node_shard_ranges = [(i, min(i + node_shard, n_nodes)) for i in range(0, n_nodes, node_shard)]
    _ = mf.multithread(
        func=functools.partial(_write_velocity_shard, store_path),
        func_kwargs=[dict(node_start=ss, node_end=ee) for ss, ee in node_shard_ranges],
        max_workers=workers,
        include_kwargs=False,
        check=True,
    )


def to_zarr(
    base_path: pathlib.Path,
    store_path: pathlib.Path,
    variables: Sequence[str],
    workers: int = 12,
    clevel: int = 3,
    node_chunk: int = 500,
    node_shard: int = 50000,
    overwrite: bool = False,
    exclude_last: int = 0,
    mask_missing: bool = True,
):
    # Resolve first: a typo, or a variable the run never wrote, should fail (or
    # warn) before we touch the store.
    specs = resolve_specs(base_path, variables, exclude_last=exclude_last)
    initialize_store(base_path, store_path, overwrite=overwrite, exclude_last=exclude_last)
    for _, spec in specs:
        create_2D_array(
            base_path,
            store_path,
            clevel=clevel,
            node_chunk=node_chunk,
            node_shard=node_shard,
            exclude_last=exclude_last,
            mask_missing=mask_missing,
            **spec,
        )
    zarr.consolidate_metadata(store_path)
    for _, spec in specs:
        populate_array(
            base_path,
            store_path,
            node_shard=node_shard,
            workers=workers,
            exclude_last=exclude_last,
            mask_missing=mask_missing,
            **spec,
        )
    # Auto-derive polar velocity when both components were written.
    written = {key for key, _ in specs}
    if VELOCITY_X in written and VELOCITY_Y in written:
        derive_velocity_polar(store_path, clevel=clevel, workers=workers)
