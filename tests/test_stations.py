from __future__ import annotations

import datetime
import pathlib

import numpy as np
import pandas as pd
import xarray as xr

from spost._stations import _detect_staout_indices
from spost._stations import _extract_stations
from spost._stations import merge_staouts
from spost._stations import NC_FILL_FLOAT
from spost._stations import parse_staout
from spost._stations import STAOUT_NC_VARIABLES
from spost._stations import STAOUT_VARIABLES

UTC = datetime.timezone.utc


def _write_param(outputs_dir: pathlib.Path) -> None:
    (outputs_dir / "param.out.nml").write_text(
        "START_YEAR=2020,\n"
        "START_MONTH=1,\n"
        "START_DAY=2,\n"
        "START_HOUR=0,\n"
        "UTC_START=0,\n"
    )


def _write_netcdf(
    outputs_dir: pathlib.Path,
    variables: dict[str, np.ndarray],
    seconds: tuple[float, ...] = (60.0, 180.0),
) -> None:
    data_vars = {
        "time_in_sec": ("time", np.asarray(seconds, dtype=np.float32)),
        **{
            name: (("time", "nStations"), values)
            for name, values in variables.items()
        },
    }
    xr.Dataset(data_vars).to_netcdf(outputs_dir / "staout.nc")


def test_parse_staout_uses_netcdf_variables_and_exact_times(tmp_path: pathlib.Path):
    _write_param(tmp_path)
    variables = {
        name: np.full((2, 2), index, dtype=np.float32)
        for index, name in STAOUT_NC_VARIABLES.items()
    }
    _write_netcdf(tmp_path, variables)

    expected_index = pd.DatetimeIndex(
        ["2020-01-02 00:01:00+00:00", "2020-01-02 00:03:00+00:00"],
        name="time",
    )
    for index in STAOUT_NC_VARIABLES:
        result = parse_staout(tmp_path, index)
        assert result.index.equals(expected_index)
        np.testing.assert_array_equal(result.to_numpy(), np.full((2, 2), index))
        assert result.columns.tolist() == [0, 1]


def test_parse_staout_netcdf_converts_default_and_declared_fill_values(tmp_path: pathlib.Path):
    _write_param(tmp_path)
    elevation = np.array([[1.0, NC_FILL_FLOAT], [-9999.0, 4.0]], dtype=np.float32)
    ds = xr.Dataset(
        {
            "time_in_sec": ("time", [60.0, 120.0]),
            "elevation": (("time", "nStations"), elevation),
        }
    )
    ds.to_netcdf(
        tmp_path / "staout.nc",
        encoding={"elevation": {"_FillValue": np.float32(-9999.0)}},
    )

    result = parse_staout(tmp_path, 1)

    np.testing.assert_array_equal(
        result.to_numpy(),
        np.array([[1.0, np.nan], [np.nan, 4.0]], dtype=np.float32),
    )


def test_parse_staout_falls_back_to_ascii(tmp_path: pathlib.Path):
    _write_param(tmp_path)
    (tmp_path / "staout_1").write_text("60 1 2\n120 3 4\n")

    result = parse_staout(tmp_path, 1)

    assert result.index.tolist() == [
        datetime.datetime(2020, 1, 2, 0, 1, tzinfo=UTC),
        datetime.datetime(2020, 1, 2, 0, 2, tzinfo=UTC),
    ]
    np.testing.assert_array_equal(result.to_numpy(), [[1.0, 2.0], [3.0, 4.0]])
    assert _detect_staout_indices(tmp_path) == [1]


def test_merge_staouts_combines_netcdf_segments(tmp_path: pathlib.Path):
    segments = [tmp_path / "a", tmp_path / "b"]
    for segment, seconds, value in zip(segments, ((60.0,), (120.0,)), (1.0, 2.0)):
        segment.mkdir()
        _write_param(segment)
        _write_netcdf(
            segment,
            {"elevation": np.full((1, 2), value, dtype=np.float32)},
            seconds=seconds,
        )

    result = merge_staouts(segments)

    assert result.index.tolist() == [
        datetime.datetime(2020, 1, 2, 0, 1, tzinfo=UTC),
        datetime.datetime(2020, 1, 2, 0, 2, tzinfo=UTC),
    ]
    np.testing.assert_array_equal(result.to_numpy(), [[1.0, 1.0], [2.0, 2.0]])


def _write_station_in(outputs_dir: pathlib.Path) -> None:
    (outputs_dir / "station.in").write_text(
        "flags\n"
        "metadata\n"
        "1\t7.8\t53.6\t0\t0\t0\t0\t608\t13.7\t45.6\t0\t30\tTR22\trad\tTrieste\t1\n"
        "2\t1.7\t50.7\t0\t0\t0\t0\t665\t2.9\t51.2\t0\t30\toste\tflt\tOstend\t2\n"
    )


def test_extract_stations_autodetects_netcdf_variables(tmp_path: pathlib.Path):
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    output_path = tmp_path / "stations"
    _write_param(outputs)
    _write_station_in(outputs)
    _write_netcdf(
        outputs,
        {
            "elevation": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "windx": np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
        },
    )

    assert _detect_staout_indices(outputs) == [1, 3]
    _extract_stations([outputs], output_path)

    assert sorted(path.name for path in output_path.iterdir()) == ["elev", "windx"]
    station_files = sorted((output_path / "elev").glob("*.parquet"))
    assert [path.name for path in station_files] == ["TR22-rad.parquet", "oste-flt.parquet"]
    result = pd.read_parquet(station_files[0])
    assert result.columns.tolist() == ["elev"]
    np.testing.assert_array_equal(result.elev.to_numpy(), [1.0, 3.0])
    assert not (output_path / STAOUT_VARIABLES[2]).exists()
