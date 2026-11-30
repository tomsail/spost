"""Variable-name resolution and missing-value masking.

SCHISM's newer (CF-1.12) writer keeps the same variable names as before but
adds ``standard_name`` / ``missing_value`` metadata, and a run may simply not
contain some of the variables we know about (e.g. ``depthAverageVel*`` when
``iof_hydro`` did not request them). These tests pin the resolution rules down
so both output flavours keep working.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pytest
import xarray as xr
import zarr

from spost._render import resolve_zarr_variable
from spost._to_zarr import find_nc_variable
from spost._to_zarr import mask_missing_values
from spost._to_zarr import normalize_variables
from spost._to_zarr import resolve_specs
from spost._to_zarr import to_zarr
from spost._to_zarr import VARIABLE_SPECS


# ---------------------------------------------------------------------------
# --variables parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        (["all"], ["all"]),
        (["elevation"], ["elevation"]),
        # Single comma-separated token (quoted CLI arg or TOML config entry).
        (["elevation,salinity,temperature"], ["elevation", "salinity", "temperature"]),
        (["elevation, salinity"], ["elevation", "salinity"]),
        ("elevation,salinity", ["elevation", "salinity"]),
        # Duplicates collapse, order preserved.
        (["salinity", "elevation", "salinity"], ["salinity", "elevation"]),
        ([], ["all"]),
        (None, ["all"]),
    ],
)
def test_normalize_variables(value, expected):
    assert normalize_variables(value) == expected


# ---------------------------------------------------------------------------
# netCDF variable lookup
# ---------------------------------------------------------------------------


def _ds(**variables: xr.DataArray) -> xr.Dataset:
    return xr.Dataset(variables)


def test_find_nc_variable_prefers_canonical_name():
    ds = _ds(elevation=xr.DataArray(np.zeros(2), dims="nSCHISM_hgrid_node"))
    assert find_nc_variable(ds, "elevation") == "elevation"


def test_find_nc_variable_falls_back_to_standard_name():
    """CF metadata identifies the variable even when the name is unknown."""
    da = xr.DataArray(
        np.zeros(2),
        dims="nSCHISM_hgrid_node",
        attrs={"standard_name": "sea_water_salinity"},
    )
    assert find_nc_variable(_ds(surface_salt=da), "salinity") == "surface_salt"


def test_find_nc_variable_returns_none_when_absent():
    ds = _ds(elevation=xr.DataArray(np.zeros(2), dims="nSCHISM_hgrid_node"))
    assert find_nc_variable(ds, "depth_average_velocity_x") is None


# ---------------------------------------------------------------------------
# missing-value masking
# ---------------------------------------------------------------------------


def test_mask_missing_values_replaces_sentinel_with_nan():
    data = np.array([[1.0, 9.96921e36], [2.0, 3.0]], dtype="float32")
    out = mask_missing_values(data, {"missing_value": np.float32(9.96921e36)})
    assert np.isnan(out[0, 1])
    np.testing.assert_allclose(out[[0, 1, 1], [0, 0, 1]], [1.0, 2.0, 3.0])


def test_mask_missing_values_leaves_integers_alone():
    data = np.array([[1, -1]], dtype="int32")
    out = mask_missing_values(data, {"_FillValue": -1})
    np.testing.assert_array_equal(out, data)


def test_mask_missing_values_noop_without_attrs():
    data = np.array([1.0, 2.0], dtype="float32")
    assert mask_missing_values(data, {}) is data


# ---------------------------------------------------------------------------
# resolution against a real run
# ---------------------------------------------------------------------------


def test_resolve_specs_all_finds_bundled_variables(pimesh0_root):
    resolved = dict(resolve_specs(pimesh0_root, ["all"]))
    assert set(resolved) == set(VARIABLE_SPECS)
    assert resolved["salinity"]["nc_variable"] == "salinity"
    assert resolved["depth_average_velocity_x"]["nc_variable"] == "depthAverageVelX"


def test_resolve_specs_rejects_unknown_key(pimesh0_root):
    with pytest.raises(ValueError, match="Invalid variable"):
        resolve_specs(pimesh0_root, ["elevation", "nope"])


def test_resolve_specs_accepts_comma_separated(pimesh0_root):
    resolved = dict(resolve_specs(pimesh0_root, ["elevation,salinity,temperature"]))
    assert list(resolved) == ["elevation", "salinity", "temperature"]


# ---------------------------------------------------------------------------
# end-to-end on a run that lacks the depth-averaged velocities
# ---------------------------------------------------------------------------


def _strip_velocities(run: pathlib.Path) -> None:
    """Rewrite out2d files without ``depthAverageVel*``, plus CF metadata."""
    for f in sorted(run.glob("**/out2d_*.nc")):
        ds = xr.open_dataset(f, mask_and_scale=False).load()
        ds = ds.drop_vars(["depthAverageVelX", "depthAverageVelY"])
        ds["elevation"].attrs["standard_name"] = "sea_surface_height_above_geoid"
        tmp = f.with_suffix(".rewrite.nc")
        ds.to_netcdf(tmp)
        ds.close()
        tmp.replace(f)


def test_to_zarr_skips_absent_variables_with_all(staged_run, tmp_path):
    """``all`` must not blow up on a run without depth-averaged velocities."""
    run = staged_run("20200101.00")
    _strip_velocities(run)
    store = tmp_path / "out.zarr"

    to_zarr(base_path=run, store_path=store, variables=["all"], workers=1, clevel=1, overwrite=True)

    ds = xr.open_zarr(store, chunks={})
    assert {"elevation", "sss", "sst"} <= set(ds.data_vars)
    assert "depth_average_velocity_x" not in ds.data_vars
    # No polar velocity either, since the components are missing.
    assert "velocity_magnitude" not in ds.data_vars


def test_to_zarr_raises_for_explicitly_requested_missing_variable(staged_run, tmp_path):
    run = staged_run("20200101.00")
    _strip_velocities(run)
    with pytest.raises(ValueError, match="not found"):
        to_zarr(
            base_path=run,
            store_path=tmp_path / "out.zarr",
            variables=["depth_average_velocity_x"],
            workers=1,
            clevel=1,
            overwrite=True,
        )


def test_to_zarr_masks_missing_value_sentinel(staged_run, tmp_path):
    """``missing_value`` must not leak into the store as 9.96921e+36."""
    import netCDF4

    run = staged_run("20200101.00")
    target = run / "20200101.00/outputs/salinity_1.nc"
    with netCDF4.Dataset(target, "a") as nc:
        var = nc.variables["salinity"]
        var.set_auto_mask(False)
        values = var[:]
        values[0, :5, -1] = np.float32(9.96921e36)
        var[:] = values

    store = tmp_path / "masked.zarr"
    to_zarr(base_path=run, store_path=store, variables=["salinity"], workers=1, clevel=1, overwrite=True)

    ds = xr.open_zarr(store, chunks={})
    assert np.isnan(ds["sss"].values[0, :5]).all()
    assert float(np.nanmax(ds["sss"].values)) < 100.0
    # The stale sentinel attribute is dropped once the data is NaN-masked.
    assert "missing_value" not in ds["sss"].attrs

    raw_store = tmp_path / "raw.zarr"
    to_zarr(
        base_path=run,
        store_path=raw_store,
        variables=["salinity"],
        workers=1,
        clevel=1,
        overwrite=True,
        mask_missing=False,
    )
    raw = zarr.open_group(raw_store)
    assert float(raw["sss"][0, :5].max()) > 1e30


# ---------------------------------------------------------------------------
# render-side name resolution
# ---------------------------------------------------------------------------


def _store_ds() -> xr.Dataset:
    node = np.zeros(3, dtype="float32")
    return xr.Dataset(
        {
            "elevation": ("nSCHISM_hgrid_node", node),
            "sss": ("nSCHISM_hgrid_node", node),
        }
    )


@pytest.mark.parametrize("name", ["sss", "salinity"])
def test_resolve_zarr_variable_accepts_both_spellings(name):
    assert resolve_zarr_variable(_store_ds(), name) == "sss"


def test_resolve_zarr_variable_errors_list_available():
    with pytest.raises(KeyError) as exc:
        resolve_zarr_variable(_store_ds(), "sst")
    message = str(exc.value)
    assert "sss" in message and "elevation" in message
