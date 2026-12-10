from __future__ import annotations

import pathlib
import sys
import types

import pandas as pd
import pytest

from spost import app
from spost._cli import storm_max
from spost._storm_obs import load_ioc_observation
from spost._storm_obs import select_observed_storms
from spost._storm_obs import write_observed_storms_file


def test_load_ioc_observation_uses_cleanup_pipeline(monkeypatch, tmp_path: pathlib.Path):
    index = pd.date_range("2020-01-01", periods=3, freq="h", tz="UTC")
    cleaned = pd.Series([1.0, 2.0, 3.0], index=index)
    calls = []

    def load_station(code, obs_dir):
        calls.append(("load", code, obs_dir))
        return "raw"

    def clean(df, code, sensor):
        calls.append(("clean", df, code, sensor))
        return cleaned

    fake = types.SimpleNamespace(
        load_station=load_station,
        clean=clean,
        _tools=types.SimpleNamespace(demean_signal=lambda ts: ts - ts.mean()),
    )
    monkeypatch.setitem(sys.modules, "ioc_cleanup", fake)

    result = load_ioc_observation("aaa_rad", tmp_path)

    assert calls == [("load", "aaa", tmp_path), ("clean", "raw", "aaa", "rad")]
    assert result.index.tz is None
    assert result.tolist() == [-1.0, 0.0, 1.0]
    assert result.attrs["sensor"] == "rad"


def test_select_observed_storms_uses_surge_only(monkeypatch, tmp_path: pathlib.Path):
    metadata = tmp_path / "meta.csv"
    metadata.write_text("ioc_code,lon,lat\naaa,0.0,0.0\nbbb,0.1,0.1\nfar,50.0,50.0\n")
    series = {
        "aaa_rad": pd.Series(
            [0.8, 1.4],
            index=pd.to_datetime(["2020-01-01T06", "2020-01-03T06"]),
        ),
        "bbb_prs": pd.Series([1.2], index=pd.to_datetime(["2020-01-01T12"])),
    }

    def surge(station, obs_dir, start, end, constituents):
        assert obs_dir == tmp_path / "obs"
        assert start == pd.Timestamp("2020-01-01")
        assert end == pd.Timestamp("2020-01-04")
        return series[station]

    monkeypatch.setattr("spost._storm_obs.load_station_surge", surge)
    points = pd.DataFrame({
        "storm_idx": [0, 0, 1, 1, 2],
        "sid": ["LOW", "LOW", "HIGH", "HIGH", "FAR"],
        "name": ["UNNAMED", "UNNAMED", "UNNAMED", "UNNAMED", "FAR"],
        "provider": ["NOAA"] * 5,
        "time": pd.to_datetime([
            "2020-01-01", "2020-01-01T12", "2020-01-03", "2020-01-03T12", "2020-01-04",
        ], format="mixed"),
        "lon": [0.0, 0.0, 0.0, 0.0, 50.0],
        "lat": [0.0, 0.0, 0.0, 0.0, 50.0],
    })
    monkeypatch.setattr("spost._storm_obs.load_track_points", lambda path: points)

    selected = select_observed_storms(
        tmp_path / "obs", tmp_path / "tracks.zip", "2020-01-01", "2020-01-04",
        min_surge=1.0, stations=["aaa_rad", "bbb_prs"], metadata=metadata,
    )

    assert selected.sid.tolist() == ["LOW", "HIGH"]
    assert selected.max_obs_surge.tolist() == pytest.approx([1.2, 1.4])
    assert selected.peak_station.tolist() == ["bbb_prs", "aaa_rad"]
    assert selected.nearby_stations.tolist() == [2, 1]

    strict = select_observed_storms(
        tmp_path / "obs", tmp_path / "tracks.zip", "2020-01-01", "2020-01-04",
        min_surge=1.3, stations=["aaa_rad", "bbb_prs"], metadata=metadata,
    )
    assert strict.sid.tolist() == ["HIGH"]
    empty = select_observed_storms(
        tmp_path / "obs", tmp_path / "tracks.zip", "2020-01-01", "2020-01-04",
        min_surge=2.0, stations=["aaa_rad", "bbb_prs"], metadata=metadata,
    )
    assert empty.empty

    target = write_observed_storms_file(selected, tmp_path / "storms.txt", tmp_path / "obs", 1.0)
    lines = target.read_text().splitlines()
    assert lines[0].startswith("# min_observed_surge=1.00 m; obs_dir=")
    assert lines[1].startswith("LOW # UNNAMED - NOAA | 2020-01-01/2020-01-01")
    assert "max_obs_surge=1.200 m" in lines[1]
    assert "stats.zarr" not in target.read_text()


def test_cli_storm_max_obs_path_parses(tmp_path: pathlib.Path):
    run = tmp_path / "run"
    obs = tmp_path / "obs"
    run.mkdir()
    obs.mkdir()
    cmd, bound, _ = app.parse_args([
        "extract", "storm-max", "--input-path", str(run), "--obs-path", str(obs),
        "--threshold", "1.2", "--obs-start", "2020-01-01", "--obs-end", "2020-02-01",
    ])
    assert cmd.__name__ == "storm_max"
    assert bound.arguments.get("storms", ()) == ()
    assert bound.arguments["obs_path"] == obs
    assert bound.arguments["threshold"] == 1.2


def test_observation_cli_passes_resolved_catalogue(monkeypatch, tmp_path: pathlib.Path):
    run = tmp_path / "run"
    obs = tmp_path / "obs"
    run.mkdir()
    obs.mkdir()
    index = pd.DataFrame({
        "start": [pd.Timestamp("2020-01-01")],
        "end": [pd.Timestamp("2020-01-02")],
    })
    catalogue = pd.DataFrame({
        "storm_idx": [0], "sid": ["HIGH"], "name": ["UNNAMED"], "provider": ["NOAA"],
        "start": [pd.Timestamp("2020-01-01")], "end": [pd.Timestamp("2020-01-02")],
        "lon_min": [0.0], "lon_max": [1.0], "lat_min": [2.0], "lat_max": [3.0],
        "max_obs_surge": [1.4], "nearby_stations": [2], "peak_station": ["aaa_rad"],
        "peak_time": [pd.Timestamp("2020-01-01T12")],
    })
    monkeypatch.setattr("spost._storm_max.index_outputs", lambda *args, **kwargs: index)
    selection_calls = []

    def select(**kwargs):
        selection_calls.append(kwargs)
        return catalogue

    extraction_calls = []
    monkeypatch.setattr("spost._storm_obs.select_observed_storms", select)
    monkeypatch.setattr("spost._storm_max.storm_max_elevation", lambda **kwargs: extraction_calls.append(kwargs))

    output = tmp_path / "max_elevation"
    storm_max(input_path=run, obs_path=obs, output_dir=output, threshold=1.0, dry_run=True)

    assert selection_calls[0]["start"] == pd.Timestamp("2020-01-01")
    assert selection_calls[0]["end"] == pd.Timestamp("2020-01-02")
    assert extraction_calls[0]["catalogue"] is catalogue
    assert extraction_calls[0]["storms"] == []
    assert (output / "storms.txt").read_text().splitlines()[1].startswith("HIGH # UNNAMED")
