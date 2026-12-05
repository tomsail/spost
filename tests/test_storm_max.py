from __future__ import annotations

import pathlib
import zipfile

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from spost import app
from spost._storm_max import read_storms_file
from spost._storm_max import resolve_storms
from spost._storm_max import storm_max_elevation

NODE = "nSCHISM_hgrid_node"
# the fixture writes <U strings like the real archive (fixed_length_utf32)
pytestmark = pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")


def _write_tracks(path: pathlib.Path) -> None:
    # storm 0: Ciara (CDS), storm 1/2: two UNNAMED (NOAA), storm 3: Ciara outside the run period
    storms = [
        ("CIARA_SID", "Ciara", "CDS", "2020-01-01T06", [(0.5, 0.5), (1.5, 1.5)]),
        ("2020001N00001", "UNNAMED", "NOAA", "2020-01-01T00", [(1.0, 1.0)]),
        ("2020001N00002", "UNNAMED", "NOAA", "2020-01-01T12", [(2.0, 2.0)]),
        ("OLD_SID", "Ciara", "CDS", "1990-01-01T00", [(1.0, 1.0)]),
    ]
    idx, time, lat, lon = [], [], [], []
    for i, (_, _, _, t0, pts) in enumerate(storms):
        for j, (x, y) in enumerate(pts):
            idx.append(i)
            time.append(pd.Timestamp(t0) + pd.Timedelta(hours=6 * j))
            lon.append(x)
            lat.append(y)
    ds = xr.Dataset(
        {
            "sid": ("storm", np.array([s[0] for s in storms], dtype="<U13")),
            "name": ("storm", np.array([s[1] for s in storms], dtype="<U29")),
            "provider": ("storm", np.array([s[2] for s in storms], dtype="<U4")),
            "storm_idx": ("point", np.array(idx, dtype="i4")),
        },
        coords={
            "time": ("point", np.array(time, dtype="datetime64[ns]")),
            "lat": ("point", np.array(lat, dtype="f4")),
            "lon": ("point", np.array(lon, dtype="f4")),
        },
    )
    # same layout as the Zenodo archive: <zip>/storm_tracks.zarr/...
    root = path.parent / "tracks_src"
    ds.to_zarr(root / "storm_tracks.zarr", zarr_format=3, consolidated=False)
    with zipfile.ZipFile(path, "w") as zf:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(root).as_posix())


def _mesh(n: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.arange(n, dtype="f8"), np.arange(n, dtype="f8"))
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    return xs.ravel(), ys.ravel(), np.array(faces) + 1


def _write_out2d(run: pathlib.Path) -> None:
    x, y, faces = _mesh()
    n = x.size
    face_nodes = np.c_[faces, np.full(len(faces), -1)]
    for k, day in enumerate(("20200101.00", "20200102.00")):
        times = pd.date_range(f"2020-01-0{k + 1}", periods=24, freq="h")
        elev = np.tile(np.linspace(0.0, 1.0, n, dtype="f4"), (24, 1)) * (k + 1)
        elev[5, 0] = 9.0  # peak at node 0 (in region), first file
        dry = np.zeros((24, n), dtype="i4")
        dry[:, 5] = 1  # node 5 always dry
        if k == 1:
            elev[3, 1] = 9.96921e36  # declared missing value
        out = run / day / "outputs"
        out.mkdir(parents=True)
        xr.Dataset(
            {
                "SCHISM_hgrid_node_x": (NODE, x),
                "SCHISM_hgrid_node_y": (NODE, y),
                "SCHISM_hgrid_face_nodes": (("nSCHISM_hgrid_face", "nMaxSCHISM_hgrid_face_nodes"), face_nodes),
                "depth": (NODE, np.full(n, 10.0, dtype="f4")),
                "elevation": (("time", NODE), elev, {"missing_value": np.float32(9.96921e36)}),
                "dryFlagNode": (("time", NODE), dry),
                "minimum_depth": ((), 0.01),
            },
            coords={"time": times},
        ).to_netcdf(out / f"out2d_{k + 1}.nc")


@pytest.fixture
def run(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    base = tmp_path / "r1205" / "runs"
    _write_out2d(base)
    tracks = tmp_path / "storm_tracks.zarr.zip"
    _write_tracks(tracks)
    return base, tracks


def test_read_storms_file(tmp_path: pathlib.Path):
    f = tmp_path / "storms.txt"
    f.write_text("# header\nBrendan - cds - 2020-01-12\n\nLAURA\n  2020296N19087  # sid\n")
    assert read_storms_file(f) == ["Brendan", "LAURA", "2020296N19087"]


def test_resolve_by_name_sid_and_ambiguity(caplog):
    spans = pd.DataFrame(
        {
            "sid": ["A", "B", "C"],
            "name": ["Ciara", "UNNAMED", "UNNAMED"],
            "provider": ["CDS", "NOAA", "NOAA"],
            "start": pd.to_datetime(["2020-02-09", "2020-01-01", "2020-03-01"]),
            "end": pd.to_datetime(["2020-02-12", "2020-01-03", "2020-03-04"]),
            "lon_min": [-30.0, 10.0, 20.0],
            "lon_max": [10.0, 12.0, 22.0],
            "lat_min": [45.0, 0.0, 0.0],
            "lat_max": [65.0, 2.0, 2.0],
        }
    )
    cat = resolve_storms(["ciara", "UNNAMED", "C", "missing"], spans)
    assert list(cat.sid) == ["A", "C"]
    assert list(cat.stem) == ["Ciara", "C"]
    assert "2 tracks match" in caplog.text
    assert "missing" in caplog.text


def test_storm_max_elevation(run, tmp_path: pathlib.Path):
    base, tracks = run
    out_dir = tmp_path / "max_elevation"
    written = storm_max_elevation(
        base_path=base,
        storms=["Ciara", "UNNAMED", "2020001N00002"],
        tracks=tracks,
        output_dir=out_dir,
        pad_hours=24.0,
        buffer_deg=1.0,
        workers=1,
        block=5,
    )
    # Ciara resolves despite a 1990 namesake (outside the run period); UNNAMED is ambiguous
    assert sorted(p.name for p in written) == ["2020001N00002_r1205.nc", "Ciara_r1205.nc"]
    assert (out_dir / "summary.csv").exists()

    with xr.open_dataset(out_dir / "Ciara_r1205.nc") as ds:
        assert ds.attrs["model_version"] == "r1205"
        assert ds.attrs["storm_sid"] == "CIARA_SID"
        # bbox (0.5, 0.5)-(1.5, 1.5) + 1 deg buffer -> nodes x, y in [0, 2]
        assert ds.sizes[NODE] == 9
        assert float(ds.SCHISM_hgrid_node_x.max()) == 2.0
        # Native unstructured crop: complete local triangles, reindexed 1..n_nodes.
        assert ds.sizes["nSCHISM_hgrid_face"] == 8
        assert ds.SCHISM_hgrid_face_nodes.attrs["start_index"] == 1
        np.testing.assert_array_equal(ds.SCHISM_hgrid_face_nodes.values, _mesh(3)[2])
        assert int(ds.SCHISM_hgrid_face_nodes.max()) == ds.sizes[NODE]
        x, y = ds.SCHISM_hgrid_node_x.values, ds.SCHISM_hgrid_node_y.values
        vmax = ds.max_elevation.values
        node = lambda i, j: int(np.flatnonzero((x == i) & (y == j))[0])  # noqa: E731
        assert vmax[node(0, 0)] == pytest.approx(9.0)
        assert pd.Timestamp(ds.time_of_max_elevation.values[node(0, 0)]) == pd.Timestamp("2020-01-01T05")
        assert np.isnan(vmax[node(1, 1)])  # dry throughout
        # node 1 has the missing sentinel in file 2: the max must stay finite and physical
        assert vmax[node(1, 0)] < 10.0
        assert vmax[node(2, 2)] == pytest.approx(2 * 10 / 15, rel=1e-5)  # file 2 doubles the ramp
        assert ds.attrs["peak_elevation"] == pytest.approx(9.0)


def test_storm_max_from_resolved_catalogue(run, tmp_path: pathlib.Path):
    base, tracks = run
    catalogue = pd.DataFrame({
        "storm_idx": [0],
        "sid": ["CIARA_SID"],
        "name": ["Ciara"],
        "provider": ["CDS"],
        "start": [pd.Timestamp("2020-01-01T06")],
        "end": [pd.Timestamp("2020-01-01T12")],
        "lon_min": [0.5],
        "lon_max": [1.5],
        "lat_min": [0.5],
        "lat_max": [1.5],
        "max_obs_surge": [1.25],
        "nearby_stations": [3],
    })
    written = storm_max_elevation(
        base_path=base,
        catalogue=catalogue,
        tracks=tmp_path / "archive-must-not-be-read.zip",
        output_dir=tmp_path / "max_elevation",
        model_version="r1205-elev",
        buffer_deg=1.0,
        workers=1,
    )
    assert [p.name for p in written] == ["Ciara_r1205-elev.nc"]
    with xr.open_dataset(written[0]) as ds:
        assert ds.attrs["storm_sid"] == "CIARA_SID"
        assert ds.attrs["observed_surge_peak"] == 1.25
        assert ds.attrs["nearby_stations"] == 3


def test_storm_max_skips_existing(run, tmp_path: pathlib.Path):
    base, tracks = run
    out_dir = tmp_path / "out"
    kw = dict(base_path=base, storms=["Ciara"], tracks=tracks, output_dir=out_dir, workers=1, model_version="v1")
    assert [p.name for p in storm_max_elevation(**kw)] == ["Ciara_v1.nc"]
    assert storm_max_elevation(**kw) == []
    assert len(storm_max_elevation(**kw, overwrite=True)) == 1


def test_cli_storm_max_parses(tmp_path: pathlib.Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    storms = tmp_path / "storms.txt"
    storms.write_text("Ciara\n")
    cmd, bound, _ = app.parse_args(
        [
            "extract",
            "storm-max",
            "Dennis",
            "LAURA",
            "--input-path",
            str(run_dir),
            "--storms-file",
            str(storms),
            "--model-version",
            "r1205",
            "--no-mask-dry",
            "--dry-run",
        ]
    )
    assert cmd.__name__ == "storm_max"
    kw = bound.arguments
    assert kw["storms"] == ("Dennis", "LAURA")
    assert kw["storms_file"] == storms
    assert kw["model_version"] == "r1205"
    assert kw["mask_dry"] is False
    assert kw["dry_run"] is True
