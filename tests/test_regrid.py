from __future__ import annotations

import json
import pathlib

import netCDF4
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import xarray as xr
import zarr

from spost._regrid import _apply_weights
from spost._regrid import export_cmems_cfgrid
from spost._regrid import export_schism_ugrid
from spost._regrid import load_esmf_weights
from spost._regrid import regrid_sst


def _write_run(path: pathlib.Path, base: list[float]) -> pathlib.Path:
    (path / "outputs").mkdir(parents=True)
    times = pd.date_range("2020-01-01", periods=len(base), freq="12h")
    surface = np.repeat(np.asarray(base, dtype=np.float32)[:, None], 4, axis=1)
    surface[1, 0] = np.float32(9.96921e36)
    temperature = np.stack((np.full_like(surface, -99.0), surface), axis=-1)
    ds = xr.Dataset(
        data_vars={
            "SCHISM_hgrid": (("one",), np.array([b""], dtype="S1")),
            "SCHISM_hgrid_node_x": (("nSCHISM_hgrid_node",), [0.0, 1.0, 1.0, 0.0]),
            "SCHISM_hgrid_node_y": (("nSCHISM_hgrid_node",), [0.0, 0.0, 1.0, 1.0]),
            "SCHISM_hgrid_face_nodes": (
                ("nSCHISM_hgrid_face", "nMaxSCHISM_hgrid_face_nodes"),
                np.array([[1, 2, 3, -1], [1, 3, 4, -1]], dtype=np.int32),
                {"start_index": np.int32(1), "_FillValue": np.int32(-1)},
            ),
            "temperature": (
                ("time", "nSCHISM_hgrid_node", "nSCHISM_vgrid_layers"),
                temperature,
                {"missing_value": np.float32(9.96921e36)},
            ),
        },
        coords={"time": times},
    )
    ds.to_netcdf(path / "outputs/temperature_1.nc")
    ds.close()
    return path


def _write_hgrid(path: pathlib.Path) -> pathlib.Path:
    lines = [
        "synthetic mesh",
        "2 4",
        *(
            f"{i + 1} {lon} {lat} 0.0"
            for i, (lon, lat) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)])
        ),
        "1 3 1 2 3",
        "2 3 1 3 4",
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_cmems(
    path: pathlib.Path, values: list[float], monthly: bool = False
) -> pathlib.Path:
    times = (
        pd.DatetimeIndex(["2020-01-16"])
        if monthly
        else pd.date_range("2020-01-01 12:00", periods=len(values), freq="D")
    )
    data = np.asarray(values, dtype=np.float32)[:, None, None, None] * np.ones(
        (1, 1, 2, 2), dtype=np.float32
    )
    ds = xr.Dataset(
        {"thetao": (("time", "depth", "latitude", "longitude"), data)},
        coords={
            "time": times,
            "depth": [0.5],
            "latitude": np.array([0.0, 1.0], dtype=np.float32),
            "longitude": np.array([0.0, 1.0], dtype=np.float32),
        },
    )
    ds.to_netcdf(path)
    ds.close()
    return path


def _write_weights(path: pathlib.Path, weight_only: bool = False) -> pathlib.Path:
    data_vars = {
        "S": ("n_s", np.ones(4, dtype=np.float32)),
        "col": ("n_s", np.array([1, 2, 1, 2], dtype=np.int32)),
        "row": ("n_s", np.array([1, 2, 3, 4], dtype=np.int32)),
    }
    if not weight_only:
        data_vars["n_a_marker"] = ("n_a", np.zeros(2, dtype=np.int32))
        data_vars["frac_b"] = ("n_b", np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32))
    ds = xr.Dataset(data_vars)
    ds.to_netcdf(path)
    ds.close()
    with netCDF4.Dataset(path, "a") as nc:
        nc.normalization = "fracarea"
        nc.map_method = "conserve2nd"
    return path


def _write_sectors(path: pathlib.Path) -> pathlib.Path:
    content = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Test sector"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-2, -2], [2, -2], [2, 2], [-2, 2], [-2, -2]]],
                },
            }
        ],
    }
    path.write_text(json.dumps(content))
    return path


@pytest.fixture
def synthetic_case(tmp_path: pathlib.Path):
    return {
        "run": _write_run(tmp_path / "run", [0, 2, 10, 14, 20, 24]),
        "cmems": _write_cmems(tmp_path / "cmems.nc", [3, 14, 24, 34]),
        "weights": _write_weights(tmp_path / "weights.nc"),
        "hgrid": _write_hgrid(tmp_path / "hgrid.gr3"),
        "sectors": _write_sectors(tmp_path / "sectors.json"),
        "store": tmp_path / "comparison.zarr",
        "tmp": tmp_path,
    }


def test_real_schism_mesh_exports_strict_ugrid(
    pimesh0_root: pathlib.Path, tmp_path: pathlib.Path
):
    output = export_schism_ugrid(pimesh0_root, tmp_path / "mesh.nc")
    with xr.open_dataset(output, mask_and_scale=False) as ds:
        assert ds["mesh"].shape == ()
        assert ds["mesh"].dtype == np.int32
        assert ds["face_nodes"].shape == (5839, 3)
        assert ds["face_nodes"].attrs["start_index"] == 1
        assert ds["face_nodes"].attrs["_FillValue"] == -1
        assert ds["node_lon"].attrs["units"] == "degrees_east"
        dateline = np.abs(ds["face_lon"].values) > 179.0
        assert dateline.any()
        assert np.all(np.abs(ds["face_lat"].values) <= 90.0)

    hgrid_output = export_schism_ugrid(
        None,
        tmp_path / "mesh_from_hgrid.nc",
        hgrid_path=pimesh0_root / "20200101.00" / "hgrid.gr3",
    )
    with xr.open_dataset(hgrid_output, mask_and_scale=False) as ds:
        assert ds["face_nodes"].shape == (5839, 3)


def test_ugrid_orientation_and_face_center_cross_dateline(tmp_path: pathlib.Path):
    source = xr.Dataset(
        {
            "SCHISM_hgrid_node_x": (("nSCHISM_hgrid_node",), [179.5, -179.5, 179.5]),
            "SCHISM_hgrid_node_y": (("nSCHISM_hgrid_node",), [0.0, 0.0, 1.0]),
            "SCHISM_hgrid_face_nodes": (
                ("nSCHISM_hgrid_face", "nMaxSCHISM_hgrid_face_nodes"),
                np.array([[1, 2, 3]], dtype=np.int32),
                {"start_index": 1},
            ),
        }
    )
    source_path = tmp_path / "source.nc"
    source.to_netcdf(source_path)
    source.close()
    output = export_schism_ugrid(source_path, tmp_path / "mesh.nc")
    with xr.open_dataset(output, mask_and_scale=False) as ds:
        nodes = ds["face_nodes"].values[0].astype(int) - 1
        lon = np.deg2rad(ds["node_lon"].values[nodes])
        lat = np.deg2rad(ds["node_lat"].values[nodes])
        xyz = np.column_stack(
            (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
        )
        signed = np.dot(np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0]), xyz[0])
        assert signed > 0.0
        assert abs(ds["face_lon"].values[0]) > 179.0


def test_ugrid_preserves_mixed_triangle_quad_connectivity(tmp_path: pathlib.Path):
    source = xr.Dataset(
        {
            "SCHISM_hgrid_node_x": (("node",), [0.0, 1.0, 1.0, 0.0, 2.0, 2.0]),
            "SCHISM_hgrid_node_y": (("node",), [0.0, 0.0, 1.0, 1.0, 0.0, 1.0]),
            "SCHISM_hgrid_face_nodes": (
                ("face", "four"),
                np.array([[1, 2, 3, -1], [2, 5, 6, 3]], dtype=np.int32),
                {"start_index": 1},
            ),
        }
    )
    source_path = tmp_path / "mixed.nc"
    source.to_netcdf(source_path)
    source.close()
    output = export_schism_ugrid(source_path, tmp_path / "mesh.nc")
    with xr.open_dataset(output, mask_and_scale=False) as ds:
        assert ds["face_nodes"].shape == (2, 4)
        assert ds["face_nodes"].values[0, 3] == -1
        np.testing.assert_array_equal(ds["face_nodes"].values[1], [2, 5, 6, 3])


def test_cmems_grid_unpacks_mask_and_clamps_polar_bounds(tmp_path: pathlib.Path):
    values = np.arange(8, dtype=np.float32).reshape(1, 1, 4, 2)
    values[0, 0, 0, 0] = np.nan
    source = xr.Dataset(
        {"thetao": (("time", "depth", "latitude", "longitude"), values)},
        coords={
            "time": pd.DatetimeIndex(["2019-11-16"]),
            "depth": [0.5],
            "latitude": np.array([89.75, 89.833336, 89.916664, 90.0], dtype=np.float32),
            "longitude": np.array([-180.0, -179.916672], dtype=np.float32),
        },
    )
    source_path = tmp_path / "cmems.nc"
    source.to_netcdf(
        source_path,
        encoding={
            "thetao": {
                "dtype": "int16",
                "scale_factor": 0.01,
                "add_offset": 0.0,
                "_FillValue": -32767,
            }
        },
    )
    source.close()
    output = export_cmems_cfgrid(source_path, tmp_path / "grid.nc")
    with xr.open_dataset(output, mask_and_scale=False) as ds:
        assert ds["longitude"].dtype == np.float64
        np.testing.assert_allclose(np.diff(ds["latitude"]), 1.0 / 12.0)
        assert ds["lat_bnds"].values[-1, 1] == 90.0
        assert ds["thetao"].values[0, 0] == np.float32(1e20)
        assert "valid_min" not in ds["thetao"].attrs
    with xr.open_dataset(output) as ds:
        assert np.isnan(ds["thetao"].values[0, 0])
        assert ds["thetao"].values[0, 1] == pytest.approx(1.0)


def test_daily_regrid_and_multi_model_time_upsert(synthetic_case):
    case = synthetic_case
    regrid_sst(
        case["run"],
        case["weights"],
        case["cmems"],
        case["store"],
        "r0001",
        frequency="daily",
        sectors_path=case["sectors"],
        hgrid_path=case["hgrid"],
        block=1,
        face_block=1,
    )
    with xr.open_zarr(case["store"], consolidated=False) as ds:
        assert ds.sizes["model"] == 1
        assert ds.sizes["time"] == 3
        np.testing.assert_allclose(ds["sst_model"].values[0, :, 0, 0], [2 / 3, 12, 22])
        assert np.isnan(ds["sst_model"].values[0, 0, 1, 1])
        np.testing.assert_allclose(ds["basin_bias"].values[0, 0], [-7 / 3, -2, -2])
        np.testing.assert_allclose(
            ds["basin_bias"].values[0, 1], ds["basin_bias"].values[0, 0]
        )
        assert ds["fraction_source"].values[0] == "ESMF frac_b"
        assert ds["sst_model"].encoding["chunks"] == (1, 1, 2, 2)

    second_run = _write_run(case["tmp"] / "run2", [0, 2, 10, 14, 20, 24, 30, 34])
    regrid_sst(
        second_run,
        case["weights"],
        case["cmems"],
        case["store"],
        "r0002",
        frequency="daily",
        sectors_path=case["sectors"],
        block=8,
    )
    with xr.open_zarr(case["store"], consolidated=False) as ds:
        assert ds.sizes["model"] == 2
        assert ds.sizes["time"] == 4
        np.testing.assert_array_equal(ds["model"].values, ["r0001", "r0002"])
        np.testing.assert_allclose(ds["sst_model"].values[0, :3, 0, 0], [2 / 3, 12, 22])
        assert np.isnan(ds["sst_model"].values[0, 3]).all()
        assert ds["sst_model"].values[1, 3, 0, 0] == pytest.approx(32.0)
        assert ds["sst_cmems"].values[3, 0, 0] == pytest.approx(34.0)
        np.testing.assert_allclose(ds["basin_bias"].values[1, 0], [-7 / 3, -2, -2, -2])


def test_incomplete_pair_is_resumed_without_overwrite(synthetic_case):
    case = synthetic_case
    regrid_sst(
        case["run"],
        case["weights"],
        case["cmems"],
        case["store"],
        "r0001",
        frequency="D",
        sectors_path=case["sectors"],
    )
    group = zarr.open_group(case["store"], mode="r+", use_consolidated=False)
    group["sst_model"][0, 0] = np.nan
    group["basin_bias"][0, :, 0] = np.nan
    group["regrid_complete"][0, 0] = False
    regrid_sst(
        case["run"],
        case["weights"],
        case["cmems"],
        case["store"],
        "r0001",
        frequency="daily",
        sectors_path=case["sectors"],
    )
    with xr.open_zarr(case["store"], consolidated=False) as ds:
        assert ds["sst_model"].values[0, 0, 0, 0] == pytest.approx(2 / 3)
        assert ds["basin_bias"].values[0, 0, 0] == pytest.approx(-7 / 3)
        assert ds["regrid_complete"].values.all()


def test_monthly_regrid_uses_calendar_period(synthetic_case):
    case = synthetic_case
    cmems = _write_cmems(case["tmp"] / "monthly.nc", [10], monthly=True)
    regrid_sst(
        case["run"],
        case["weights"],
        cmems,
        case["store"],
        "r0001",
        frequency="monthly",
        sectors_path=case["sectors"],
    )
    with xr.open_zarr(case["store"], consolidated=False) as ds:
        assert ds.sizes["time"] == 1
        assert ds["time"].values[0] == np.datetime64("2020-01-16")
        assert ds["sst_model"].values[0, 0, 0, 0] == pytest.approx(12.311111)
        assert ds["basin_bias"].values[0, 0, 0] == pytest.approx(2.311111)


def test_weight_only_requires_explicit_coverage_fallback(synthetic_case):
    case = synthetic_case
    weights = _write_weights(case["tmp"] / "weights_only.nc", weight_only=True)
    matrix, frac_b = load_esmf_weights(weights, n_source=2, n_destination=4)
    assert matrix.shape == (4, 2)
    assert frac_b is None
    with pytest.raises(ValueError, match="do not contain frac_b"):
        regrid_sst(
            case["run"],
            weights,
            case["cmems"],
            case["store"],
            "r0001",
            frequency="daily",
            sectors_path=case["sectors"],
        )
    regrid_sst(
        case["run"],
        weights,
        case["cmems"],
        case["store"],
        "r0001",
        frequency="daily",
        sectors_path=case["sectors"],
        allow_missing_fraction=True,
    )
    with xr.open_zarr(case["store"], consolidated=False) as ds:
        np.testing.assert_array_equal(ds["frac_b"].values[0].ravel(), [1, 1, 1, 1])
        assert ds["fraction_source"].values[0].startswith("binary")


def test_missing_elements_are_renormalized_not_replaced_with_zero_temperature():
    matrix = sp.csr_matrix(np.array([[0.5, 0.5]], dtype=np.float32))
    result = _apply_weights(
        matrix, np.array([np.nan, 10.0], dtype=np.float32), np.ones(1, dtype=np.float32)
    )
    assert result[0] == pytest.approx(10.0)
