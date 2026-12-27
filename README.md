# spost

Post processing tools for SCHISM output.

## Installation

```bash
git clone https://github.com/seareport/spost.git
cd spost
pip install -e .
```

There are three main subcommands:
 1. Extract: Convert and extract SCHISM files to readable outputs.
 2. Plot: Produce graphs from SCHISM outputs
 3. Skill: Compute skill by comparing against in-situ data or other datasets

The `skill` group hosts the full validation pipeline
(`pip install spost[validate]`):

| Command | Purpose |
| --- | --- |
| `spost skill fetch-obs` | Download IOC observations and apply `ioc_cleanup` transformations. |
| `spost skill compare` | Align model and obs and compute `seastats` skill metrics. |
| `spost skill tidal` | Full-mesh tidal harmonic decomposition (`pytides2` + `joblib`). |
| `spost skill report` | Render an HTML/PDF validation report. |
| `spost skill validate` | Run `fetch-obs` → `compare` → `report` end-to-end. |

## Usage

### Extract

Convert and extract SCHISM files to readable outputs.

#### Clip

```bash
$ spost extract clip
Usage: spost [OPTIONS]

Clip a SCHISM zarr store to a bounding box and write a new store.

╭─ Parameters ─────────────────────────────────────────────────────────────────────────────────────╮
│ --input-path                Path to the source zarr store.                                       │
│ --output-path               Path for the clipped zarr store.                                     │
│ --overwrite --no-overwrite  Overwrite existing output store. [default: False]                    │
│ --bbox                      Bounding box as (lon_min, lat_min, lon_max, lat_max) or a region     │
│                             string. Attention! If lon_min starts negative you need to use a =    │
│                             sign, eg: --bbox="-4 0 10 30" [choices: chile, north_sea, channel,   │
│                             gascogne, japan, southeast_us, west_us, east_us, northwest_atlantic, │
│                             indian, europe, med, world] [default: world]                         │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
```

#### Stations

```bash
$ spost extract stations
Usage: spost [OPTIONS] [ARGS...]

Extract station time series to parquet files.

Reads station.in and staout.nc files from one or more SCHISM outputs/ directories (for hotstart
segments) and writes per-station parquet files, organized by variable. Legacy staout_* files remain
supported. Variables are auto-detected from staout.nc; use --staout-indices to select a subset.

╭─ Arguments ──────────────────────────────────────────────────────────────────────────────────────╮
│ OUTPUTS_DIRS                                                                                     │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Parameters ─────────────────────────────────────────────────────────────────────────────────────╮
│ --output-path             Base directory for parquet output [default: stations]                  │
│ --staout-indices          Which staout indices to process (1-9). Defaults to auto-detect.        │
│   --empty-staout-indices                                                                         │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
```

#### Storm-Max

Per-storm maximum water elevation from the `out2d_*.nc` files, cropped to the storm track region.
Storms are given by name (or track `sid` when a name is ambiguous, e.g. `UNNAMED`) and looked up in
`storm_tracks.zarr.zip` (Zenodo record 24130859, downloaded if missing), restricted to tracks overlapping
the run period. Window: track span ± `--pad-hours` (24 h). Region: track bbox + `--buffer-deg`
(10° CDS, 5° IBTrACS). Output: `{storm}_{model_version}.nc` + `summary.csv` in `--output-dir`.

```bash
spost extract storm-max Ciara Dennis LAURA --input-path r1200/r1205/runs
spost extract storm-max --input-path r1200/r1205/runs --storms-file storms.txt --dry-run
spost extract storm-max --input-path r1200/r1205/runs --obs-path data/obs --threshold 1.0
```

`--storms-file` takes one name per line; `#` comments are ignored and dashboard labels
(`NAME - cds - YYYY-MM-DD`) are reduced to `NAME`. `--model-version` defaults to the last `rNNNN`
component of `--input-path`.

With `--obs-path`, `spost` discovers IOC stations, cleans and demeans them with `ioc_cleanup`,
decomposes them with `detide`, and applies `--threshold` directly to the maximum observed **surge**
near each storm. No model data or `skill_ioc` artifact is used. The cleaning/detiding window defaults
to the SCHISM output period and can be overridden with `--obs-start`/`--obs-end`; `--metadata`
points to the IOC station CSV. This mode writes `storms.txt` with SID, dates, bounds, peak surge,
and station details before extraction. Install the extra dependencies with `pip install 'spost[storms]'`.

At the Python API boundary, `select_observed_storms(...)` returns a resolved dataframe for
`storm_max_elevation(..., catalogue=selected)`. Selection metadata is propagated to the NetCDF
attributes and `summary.csv`. Downstream analysis and reporting remain in `skill_ioc`.

#### To-Zarr

```bash
$ spost extract to-zarr
Usage: spost [OPTIONS]

Convert SCHISM output to Zarr format.

Supported variables:

 • elevation
 • depth_average_velocity_x
 • depth_average_velocity_y
 • salinity
 • temperature.

╭─ Parameters ─────────────────────────────────────────────────────────────────────────────────────╮
│ --input-path                   Path to SCHISM run directory.                                     │
│ --output                       Output zarr path. Defaults to                                     │
│                                {input_path}/{input_path.stem}.zarr.                              │
│ --variables --empty-variables  Which variables to include. [default: ['all']]                    │
│ --workers                      Number of parallel workers. [default: 12]                         │
│ --clevel                       Compression level (1-9). [default: 3]                             │
│ --overwrite --no-overwrite     Overwrite existing store. [default: False]                        │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
```

`--variables` accepts both spellings: `--variables elevation salinity` and
`--variables elevation,salinity`. Salinity and temperature are stored as `sss`
and `sst` (surface layer only). Variables that a run did not write (e.g. the
depth-averaged velocities when they were not enabled in `param.nml`) are skipped
with a warning under the default `all`, but raise an error when requested
explicitly. Values equal to the source `missing_value`/`_FillValue` sentinel
(9.96921e+36 on salinity/temperature) are converted to NaN; pass
`--no-mask-missing` to keep them raw.

When both `depth_average_velocity_x` and `depth_average_velocity_y` are written,
`velocity_magnitude` (m s-1) and `velocity_angle` (degrees, `atan2(vy, vx)` math
convention) are derived and added to the store automatically.

#### SST regridding against CMEMS

The pipeline has four explicit inputs and three intermediate artifacts:

```text
r1205/
├── hgrid.gr3                              # optional mesh-source override
└── runs/
    └── 20200101.00/
        └── outputs/
            ├── temperature_1.nc           # --pattern 'temperature_*.nc'
            ├── temperature_2.nc
            └── ...

/data/cmems/monthly/
├── mercatorglorys12v1_gl12_mean_201911.nc # --cmems-pattern 'mercator*.nc'
└── ...

schism_ugrid.nc                            # 1. SCHISM source grid
glorys_grid.nc                             # 2. CMEMS destination grid
weights_r1205_to_glorys12_conserve2nd.nc    # 3. ESMF weights
sst_comparison.zarr/                       # 4. final comparison store
```

Install the scientific dependency extra with `pip install 'spost[regrid]'`.

##### 1. Export the SCHISM source grid

With a triangular `hgrid.gr3`, pass it directly; no SCHISM NetCDF output is needed
for this step:

```bash
spost extract ugrid \
    --hgrid-path r1205/hgrid.gr3 \
    --output-path schism_ugrid.nc
```

Alternatively, read the mesh embedded in a SCHISM output file or Zarr store. In
this form, `--input-path` is the **run root**, not the path to `hgrid.gr3`:

```bash
spost extract ugrid \
    --input-path r1205/runs \
    --pattern 'temperature_*.nc' \
    --output-path schism_ugrid.nc
```

`--pattern` is a filename glob searched recursively below `--input-path`; quote
it so the shell does not expand it. For `extract ugrid`, `--input-path` and
`--hgrid-path` are mutually exclusive and exactly one mesh source is required.
The first naturally sorted matching file
supplies `SCHISM_hgrid_node_x/y` and `SCHISM_hgrid_face_nodes`. If no temperature
files match, `out2d_*.nc` is tried. A direct `--hgrid-path` currently supports
triangular GR3 meshes; for mixed triangle/quad meshes, use the embedded NetCDF
mesh instead.

The command normalizes the mesh to scalar UGRID topology, CF coordinates,
spherical counterclockwise connectivity, and spherical face centers. Existing
outputs are protected unless `--overwrite` is supplied.

##### 2. Export the CMEMS destination grid

```bash
spost extract cmems-grid \
    --input-path /data/cmems/monthly/mercatorglorys12v1_gl12_mean_201911.nc \
    --var-name thetao \
    --output-path glorys_grid.nc
```

Here `--input-path` is **one CMEMS NetCDF file**, not a directory. The command
uses its longitude/latitude coordinates and the first time and depth levels of
`--var-name` to construct regular `float64` cell coordinates, cell bounds, and an
unpacked surface land mask. Latitude bounds are clamped to ±90°. The resulting
`glorys_grid.nc` is suitable for `--dst_type CFGRID --dst_missingvalue thetao`.

##### 3. Generate the ESMF weights on the HPC

Run `ESMF_RegridWeightGen` in the HPC ESMF module environment, separately from
the Python environment. For example:

```bash
srun ESMF_RegridWeightGen \
    -s schism_ugrid.nc --src_type UGRID \
    -d glorys_grid.nc --dst_type CFGRID --dst_missingvalue thetao \
    -w weights_r1205_to_glorys12_conserve2nd.nc \
    -m conserve2nd --norm_type fracarea \
    --ignore_unmapped --netcdf4
```

The source mesh, mesh ordering, and destination grid must be the same ones used
in the next step. **Omit `--weight_only`** to retain `frac_b` for coastal
coverage masking. A fracarea weight-only file can only be used with the explicit
`--allow-missing-fraction` fallback, which stores binary mapped coverage rather
than the actual ESMF fraction.

##### 4. Aggregate SCHISM SST and apply the weights

```bash
spost extract sst-regrid \
    --input-path r1205/runs \
    --hgrid-path r1205/hgrid.gr3 \
    --pattern 'temperature_*.nc' \
    --weights-path weights_r1205_to_glorys12_conserve2nd.nc \
    --cmems-path /data/cmems/monthly \
    --cmems-pattern 'mercatorglorys12v1_gl12_mean_*.nc' \
    --cmems-variable thetao \
    --model-version r1205 \
    --frequency monthly \
    --output-path sst_comparison.zarr
```

For this command, the inputs have distinct roles:

- `--input-path` is the SCHISM run root, a single temperature NetCDF, or a
  temperature Zarr store. A run root is searched recursively using `--pattern`.
- `--hgrid-path` is optional. Supplying it makes `hgrid.gr3` the mesh source;
  its node and element counts must match the temperature output. Omit it to use
  the mesh embedded in the NetCDF/Zarr input.
- `--pattern` selects the SCHISM temperature files, normally
  `'temperature_*.nc'`. `--exclude-last N` drops the last N naturally sorted
  files when the newest run segment is incomplete.
- `--weights-path` is the ESMF NetCDF file generated in step 3.
- `--cmems-path` accepts either one CMEMS file or a directory. For a directory,
  `--cmems-pattern` selects the files recursively, for example
  `'mercatorglorys12v1_gl12_mean_*.nc'` instead of the broader default `'*.nc'`.
- `--frequency monthly` aggregates over the calendar month containing each
  CMEMS timestamp; use `daily`/`D` for calendar-day means. The output keeps the
  CMEMS timestamps.
- `--model-version` is the model coordinate label. If omitted, it is inferred
  from the last `rNNNN` component of `--input-path`.

Surface-layer values are averaged on SCHISM nodes before conversion to element
means and one sparse multiplication per CMEMS period. Missing-value sentinels
are excluded by default. `--block` controls the number of time steps read at
once and `--face-block` controls the element-averaging block size; neither
changes the resulting mean.

The Zarr v3 store contains `sst_model`, shared `sst_cmems`, per-model
unthresholded `frac_b`, and `cos(latitude)`-weighted `basin_bias`/`basin_rmse`
for Global and each bundled maritime sector. Re-run with another
`--model-version` to append a model. New observation periods must be later than
existing store times. Completed pairs are skipped on a normal rerun, incomplete
pairs are resumed, and `--overwrite` forces recomputation.

Use `spost extract ugrid --help`, `spost extract cmems-grid --help`, and
`spost extract sst-regrid --help` for the complete option descriptions and
defaults.

### Plot

#### To-PNGs

```bash
$ spost plot to-pngs
Usage: spost [OPTIONS]

Render a variable from a zarr store to PNG frames.

╭─ Parameters ─────────────────────────────────────────────────────────────────────────────────────╮
│ --input-path                Path to the zarr store.                                              │
│ --variable                  Variable name to render.                                             │
│ --output-path               Directory for output PNGs. Defaults to ./{variable}_pngs/.           │
│ --width                     Image width in pixels. [default: 1920]                               │
│ --height                    Image height in pixels. [default: 1080]                              │
│ --cmap                      Colorcet colormap name (e.g. 'coolwarm', 'fire', 'rainbow')          │
│                             [default: coolwarm]                                                  │
│ --overwrite --no-overwrite  Re-render PNGs even if they already exist. [default: True]           │
│ --clip                      Clip the rendering to bbox as (lon_min, lat_min, lon_max, lat_max)   │
│                             or a region string. Attention! If lon_min starts negative you need   │
│                             to use a = sign, eg: --clip="-4 0 10 30" [choices: chile, north_sea, │
│                             channel, gascogne, japan, southeast_us, west_us, east_us,            │
│                             northwest_atlantic, indian, europe, med, world]                      │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
```

#### To-MP4


```bash
$ spost plot to-mp4
Usage: spost [OPTIONS]

Render a variable from a zarr store to an MP4 video.

Generates PNGs first, then stitches them with ffmpeg.

╭─ Parameters ─────────────────────────────────────────────────────────────────────────────────────╮
│ --input-path                Path to the zarr store.                                              │
│ --variable                  Variable name to render.                                             │
│ --output-path               Output MP4 file path. Defaults to ./{variable}.mp4.                  │
│ --width                     Image width in pixels. [default: 1920]                               │
│ --height                    Image height in pixels. [default: 1080]                              │
│ --framerate                 Video framerate (fps). [default: 48]                                 │
│ --cmap                      Colorcet colormap name. [default: coolwarm]                          │
│ --png-dir                   Directory for intermediate PNGs. Defaults to a hidden dir next to    │
│                             output.                                                              │
│ --overwrite --no-overwrite  Re-render PNGs and MP4 even if they already exist. [default: False]  │
│ --clip                      Clip the rendering to bbox as (lon_min, lat_min, lon_max, lat_max)   │
│                             or a region string. Attention! If lon_min starts negative you need   │
│                             to use a = sign, eg: --clip="-4 0 10 30" [choices: chile, north_sea, │
│                             channel, gascogne, japan, southeast_us, west_us, east_us,            │
│                             northwest_atlantic, indian, europe, med, world]                      │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
```

### Skill

The `skill` group houses the validation pipeline. Python API lives at
`spost.validate`; the CLI is exposed as `spost skill <stage>`. Heavy
dependencies (`searvey`, `ioc_cleanup`, `seastats`, `pytides2`, `joblib`,
`matplotlib`, `jinja2`) are gated behind the `validate` extra:

```bash
pip install spost[validate]
```

Common workflow:

```bash
# 1. Extract station timeseries from SCHISM output.
spost extract stations 100/20200101.00/outputs --output-path 100/stations

# 2. Run the full pipeline (fetch-obs → compare → report) for run 100.
spost skill validate --run 100 --start 2020-01-01 --end 2020-12-31

# Individual stages:
spost skill fetch-obs --run 100 --start 2020-01-01 --end 2020-12-31
spost skill compare   --run 100 --start 2020-01-01 --end 2020-12-31 --spinup-days 5
spost skill report    --run 100 --format html

# Heavy full-mesh tidal decomposition (kept separate from `validate`).
spost skill tidal --run 100 --start 2020-01-01 --end 2021-01-01 \
  --chunk-size 200 --n-jobs 32

# Pull tidal maps into the report.
spost skill report --run 100 --tides-nc 100_tides.nc
```

Default path resolution (overridable via CLI or TOML):

| Argument | Default |
| --- | --- |
| `--zarr-path` | `./{run}.zarr` |
| `--output-dir` | `./{run}.validation/` |
| `--station-data-path` | `./{run}/stations/{variable}` (falls back to `./stations/{variable}`) |
| `--meta-parquet` | `ioc_cleanup.get_meta()` |
| `--transformations-dir` | `ioc_cleanup.get_transformations_dir()` |

Defaults can also live in `pyproject.toml` (auto-discovered, hydrogen-style).
Tables follow the command path:

```toml
[spost.skill.validate]
output_dir = "./validation/"
report_format = "html"
spinup_days = 5

[spost.skill.tidal]
chunk_size = 100
n_jobs = -1
resample_minutes = 60

[spost.skill.report]
format = "html"
include_timeseries = true
include_scatter = true
include_taylor = true
include_tidal_maps = true
include_map = true
include_summary = true
```

A different config file can be supplied with `--config /path/to/file.toml`
(handled by the meta entry point on the main app).

#### Incremental runs

`spost skill validate` writes a `state.json` to the validation output
directory and uses it to skip already-fetched data on subsequent runs.
Pass `--force` to ignore prior state and reprocess everything. The IOC raw
data cache lives at `~/.cache/spost/ioc/` (override via `SPOST_CACHE_DIR`
or `XDG_CACHE_HOME`).

#### Python API

```python
from spost.validate import fetch_obs, compare, tidal_analysis, report

fetch_obs(start="2020-01-01", end="2020-12-31", run="100")
compare(start="2020-01-01", end="2020-12-31", run="100", spinup_days=5)
tidal_analysis(start="2020-01-01", end="2021-01-01", run="100")
report(run="100", tides_nc="100_tides.nc")
```
