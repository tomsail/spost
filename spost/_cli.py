import datetime
import pathlib
from typing import Annotated

import cyclopts
from cyclopts.types import ExistingDirectory
from cyclopts.types import ExistingPath
from cyclopts.types import ResolvedDirectory

from spost._region import BboxArg
from spost._region import resolve_region
from spost._region import WktArg


def to_zarr(
    *,
    input_path: ExistingDirectory | None = None,
    output: pathlib.Path | None = None,
    variables: Annotated[list[str], cyclopts.Parameter(consume_multiple=True, negative=())] = ["all"],
    workers: int = 12,
    node_chunk: int = 500,
    node_shard: int = 50000,
    clevel: int = 3,
    overwrite: Annotated[bool, cyclopts.Parameter(negative=())] = False,
    exclude_last: int = 0,
    mask_missing: bool = True,
):
    """
    Convert SCHISM output to Zarr format.

    Supported variables:
     * elevation
     * depth_average_velocity_x
     * depth_average_velocity_y
     * salinity
     * temperature.

    Parameters
    ----------
    input_path
        Path to SCHISM run directory.
    output
        Output zarr path. Defaults to {input_path}/{input_path.stem}.zarr.
    variables
        Which variables to include. Accepts repeated/space separated values
        (``--variables elevation salinity``) as well as a single
        comma-separated token (``--variables elevation,salinity``).
        Names absent from the run are skipped (with a warning) when using
        the default ``all``.
    workers
        Number of parallel workers.
    node_chunk
        Number of nodes per chunk. Adjust based on memory constraints and mesh size.
    node_shard
        Number of nodes per shard. Adjust based on mesh size and desired shard count.
    clevel
        Compression level (1-9).
    overwrite
        Overwrite existing store.
    exclude_last
        Drop the last N files of each pattern (out2d_*.nc, salinity_*.nc, ...)
        from the natsorted glob. Useful when the most recent SCHISM segment is
        still being written and the trailing file is truncated/corrupted.
    mask_missing
        Convert the sentinel declared by the source variable's
        ``missing_value``/``_FillValue`` attribute (e.g. 9.96921e+36 on
        salinity/temperature) to NaN. Use ``--no-mask-missing`` to store the
        raw values instead.
    """
    from spost._to_zarr import normalize_variables
    from spost._to_zarr import to_zarr as _to_zarr
    from spost._to_zarr import VARIABLE_SPECS

    variables = normalize_variables(variables)
    if "all" not in variables:
        invalid = [v for v in variables if v not in VARIABLE_SPECS]
        if invalid:
            raise ValueError(f"Invalid variable(s): {invalid}. Valid options: {list(VARIABLE_SPECS)}")
    if output is None:
        output = input_path / f"{input_path.stem}.zarr"

    _to_zarr(
        base_path=input_path,
        store_path=output,
        variables=variables,
        workers=workers,
        node_chunk=node_chunk,
        node_shard=node_shard,
        clevel=clevel,
        overwrite=overwrite,
        exclude_last=exclude_last,
        mask_missing=mask_missing,
    )


MESH_SOURCE_GROUP = cyclopts.Group(
    "Mesh Source (choose one)", validator=cyclopts.validators.MutuallyExclusive()
)


def ugrid(
    *,
    input_path: Annotated[
        ExistingPath | None,
        cyclopts.Parameter(
            group=MESH_SOURCE_GROUP,
            help="SCHISM run directory or Zarr store containing the mesh. Mutually exclusive with --hgrid-path; supply exactly one mesh source."
        ),
    ] = None,
    hgrid_path: Annotated[
        ExistingPath | None,
        cyclopts.Parameter(
            group=MESH_SOURCE_GROUP,
            help="Triangular SCHISM hgrid.gr3 file. Mutually exclusive with --input-path; supply exactly one mesh source."
        ),
    ] = None,
    output_path: Annotated[
        pathlib.Path,
        cyclopts.Parameter(help="NetCDF file to create in strict UGRID format for ESMF_RegridWeightGen -s."),
    ] = pathlib.Path("schism_ugrid.nc"),
    pattern: Annotated[
        str,
        cyclopts.Parameter(
            help="Output filename glob searched recursively under --input-path when reading the embedded mesh; not a shell-expanded file list."
        ),
    ] = "temperature_*.nc",
    overwrite: Annotated[
        bool, cyclopts.Parameter(negative=(), help="Replace the output NetCDF file if it already exists.")
    ] = False,
) -> None:
    from spost._regrid import export_schism_ugrid

    if (input_path is None) == (hgrid_path is None):
        raise ValueError("Provide exactly one mesh source: --input-path or --hgrid-path")
    export_schism_ugrid(
        input_path, output_path, pattern=pattern, hgrid_path=hgrid_path, overwrite=overwrite
    )
    print(output_path)


def cmems_grid(
    *,
    input_path: Annotated[
        ExistingPath,
        cyclopts.Parameter(
            help="One CMEMS/GLORYS NetCDF file, such as mercatorglorys12v1_gl12_mean_201911.nc. Its coordinates and surface mask define the target grid."
        ),
    ],
    output_path: Annotated[
        pathlib.Path,
        cyclopts.Parameter(help="Lightweight NetCDF CF grid to create for ESMF_RegridWeightGen -d."),
    ] = pathlib.Path("glorys_grid.nc"),
    var_name: Annotated[
        str,
        cyclopts.Parameter(
            help="3D/4D CMEMS variable used for the surface land mask; its first time and depth levels are selected."
        ),
    ] = "thetao",
    overwrite: Annotated[
        bool, cyclopts.Parameter(negative=(), help="Replace the output NetCDF file if it already exists.")
    ] = False,
) -> None:
    from spost._regrid import export_cmems_cfgrid

    export_cmems_cfgrid(input_path, output_path, var_name=var_name, overwrite=overwrite)
    print(output_path)


def sst_regrid(
    *,
    input_path: Annotated[
        ExistingPath,
        cyclopts.Parameter(
            help="SCHISM run directory or temperature Zarr store. A run directory is searched recursively for --pattern; it is not the hgrid.gr3 file itself."
        ),
    ],
    weights_path: Annotated[
        ExistingPath,
        cyclopts.Parameter(
            help="ESMF_RegridWeightGen NetCDF file matching this SCHISM mesh and the CMEMS grid. Use full weights without --weight_only to retain frac_b."
        ),
    ],
    cmems_path: Annotated[
        ExistingPath,
        cyclopts.Parameter(
            help="One CMEMS NetCDF file or a directory searched recursively with --cmems-pattern. These files supply comparison SST and timestamps."
        ),
    ],
    output_path: Annotated[
        pathlib.Path,
        cyclopts.Parameter(
            help="Zarr v3 comparison store to create or extend with another model or later CMEMS periods."
        ),
    ] = pathlib.Path("sst_comparison.zarr"),
    model_version: Annotated[
        str | None,
        cyclopts.Parameter(
            help="Model label stored on the model coordinate, e.g. r1205. Defaults to the last rNNNN component of --input-path."
        ),
    ] = None,
    hgrid_path: Annotated[
        ExistingPath | None,
        cyclopts.Parameter(
            help="Optional triangular hgrid.gr3 mesh override. Its node/element counts must match the SCHISM output; otherwise the embedded NetCDF/Zarr mesh is used."
        ),
    ] = None,
    pattern: Annotated[
        str,
        cyclopts.Parameter(
            help="SCHISM temperature filename glob searched recursively under --input-path. Quote it to prevent shell expansion, e.g. 'temperature_*.nc'."
        ),
    ] = "temperature_*.nc",
    cmems_pattern: Annotated[
        str,
        cyclopts.Parameter(
            help="CMEMS filename glob used when --cmems-path is a directory, e.g. 'mercatorglorys12v1_gl12_mean_*.nc'. Ignored for a single file."
        ),
    ] = "*.nc",
    cmems_variable: Annotated[
        str,
        cyclopts.Parameter(help="CMEMS temperature variable; the surface depth level is selected."),
    ] = "thetao",
    frequency: Annotated[
        str,
        cyclopts.Parameter(
            help="Calendar aggregation period: monthly/MS or daily/D. CMEMS timestamps select the periods and are retained in the output store."
        ),
    ] = "monthly",
    sectors_path: Annotated[
        ExistingPath | None,
        cyclopts.Parameter(
            help="Optional maritime-sector GeoJSON for basin summaries. Defaults to the bundled world_maritime_sectors.json."
        ),
    ] = None,
    block: Annotated[
        int,
        cyclopts.Parameter(
            help="Number of SCHISM time steps read per aggregation slab. Reduce it to lower memory; it does not change the temporal mean."
        ),
    ] = 12,
    face_block: Annotated[
        int,
        cyclopts.Parameter(help="Number of mesh elements processed per node-to-element averaging block."),
    ] = 250_000,
    clevel: Annotated[
        int, cyclopts.Parameter(help="Zstd compression level for the output Zarr arrays (1-9).")
    ] = 3,
    exclude_last: Annotated[
        int,
        cyclopts.Parameter(
            help="Drop the last N natsorted SCHISM temperature files, useful when the latest segment is still being written."
        ),
    ] = 0,
    mask_missing: Annotated[
        bool,
        cyclopts.Parameter(
            help="Convert SCHISM missing_value/_FillValue sentinels to NaN before averaging; use --no-mask-missing to retain raw values."
        ),
    ] = True,
    allow_missing_fraction: Annotated[
        bool,
        cyclopts.Parameter(
            negative=(),
            help="Allow fracarea --weight_only files without frac_b, storing binary mapped coverage instead. Not recommended for coastal fraction thresholds.",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        cyclopts.Parameter(
            negative=(),
            help="Recompute existing model/period pairs. Without it, only new or incomplete pairs are written.",
        ),
    ] = False,
) -> None:
    from spost._regrid import regrid_sst
    from spost._storm_max import infer_model_version

    regrid_sst(
        input_path=input_path,
        weights_path=weights_path,
        cmems_path=cmems_path,
        store_path=output_path,
        model=model_version or infer_model_version(input_path),
        pattern=pattern,
        hgrid_path=hgrid_path,
        cmems_pattern=cmems_pattern,
        cmems_variable=cmems_variable,
        frequency=frequency,
        sectors_path=sectors_path,
        block=block,
        face_block=face_block,
        clevel=clevel,
        exclude_last=exclude_last,
        mask_missing=mask_missing,
        allow_missing_fraction=allow_missing_fraction,
        overwrite=overwrite,
    )
    print(output_path)


def clip(
    *,
    input_path: pathlib.Path | None = None,
    output_path: pathlib.Path | None = None,
    overwrite: Annotated[bool, cyclopts.Parameter(negative=())] = False,
    bbox: BboxArg = None,
    wkt: WktArg = None,
) -> None:
    """
    Clip a SCHISM zarr store to a bounding box and write a new store.

    Parameters
    ----------
    input_path
        Path to the source zarr store.
    output_path
        Path for the clipped zarr store.
    overwrite
        Overwrite existing output store.
    bbox
        Explicit bounding box, four floats: lon_min lat_min lon_max lat_max.
        Mutually exclusive with --wkt.
    wkt
        WKT polygon file, or the name of a bundled region under
        spost/regions/ (e.g. ``--wkt med``). Mutually exclusive with --bbox.
    """
    from spost._clip import clip_zarr

    region = resolve_region(bbox, wkt)

    clip_zarr(
        input_path=input_path,
        output_path=output_path or (input_path.parent / f"{input_path.stem}_clipped.zarr"),
        region=region,
        overwrite=overwrite,
    )

PLOT_GROUP = cyclopts.Group("Plotting Options")

def to_pngs(
    *,
    input_path: ExistingPath,
    variable: str,
    output_path: pathlib.Path | None = None,
    overwrite: Annotated[bool, cyclopts.Parameter(negative=())] = False,
    width: Annotated[int, cyclopts.Parameter(group=PLOT_GROUP)] = 1920,
    height: Annotated[int, cyclopts.Parameter(group=PLOT_GROUP)] = 1080,
    cmap: Annotated[str, cyclopts.Parameter(group=PLOT_GROUP)] = "coolwarm",
    show_mesh: Annotated[bool, cyclopts.Parameter(group=PLOT_GROUP, negative=())] = False,
    depth_shading: Annotated[bool, cyclopts.Parameter(group=PLOT_GROUP, negative=())] = False,
    bbox: Annotated[BboxArg, cyclopts.Parameter(negative=())] = None,
    wkt: WktArg = None,
    workers: int = 4,
):
    """Render a variable from a zarr store to PNG frames.

    Parameters
    ----------
    input_path
        Path to the zarr store.
    variable
        Variable name to render (as stored in zarr).
    output_path
        Directory for output PNGs. Defaults to ./{variable}_pngs/.
    width
        Image width in pixels.
    height
        Image height in pixels.
    cmap
        Colorcet colormap name (e.g. 'coolwarm', 'fire', 'rainbow').
        Append '_r' to reverse the colormap (e.g. 'fire_r', 'coolwarm_r').
    overwrite
        Re-render PNGs even if they already exist.
    bbox
        Explicit bounding box, four floats: lon_min lat_min lon_max lat_max.
        Mutually exclusive with --wkt.
    wkt
        WKT polygon file, or the name of a bundled region (e.g. ``--wkt med``).
        Mutually exclusive with --bbox.
    show_mesh
        If True, overlays the mesh edges on top of the variable rendering.
    depth_shading
        If True, overlays a hillshade shading based on the depth variable
    workers
        Parallel worker count. Use ``--workers 1`` to run sequentially in
        the parent process - recommended on HPC login nodes where loky
        workers may be killed by cgroup memory limits and the failure
        otherwise surfaces only as a UserWarning.
    """
    if output_path is None:
        output_path = pathlib.Path(f"./{variable}_pngs")

    from spost._render import _to_pngs

    _to_pngs(
        input_path=input_path,
        variable=variable,
        output_path=output_path,
        width=width,
        height=height,
        cmap=cmap,
        overwrite=overwrite,
        region=resolve_region(bbox, wkt),
        show_mesh=show_mesh,
        depth_shading=depth_shading,
        workers=workers,
    )


def to_mp4(
    *,
    input_path: ExistingPath | None = None,
    variable: str | None = None,
    output_path: pathlib.Path | None = None,
    width: int = 1920,
    height: int = 1080,
    framerate: int = 48,
    cmap: str = "coolwarm",
    png_dir: pathlib.Path | None = None,
    overwrite: Annotated[bool, cyclopts.Parameter(negative=())] = False,
    bbox: Annotated[BboxArg, cyclopts.Parameter(negative=())] = None,
    wkt: WktArg = None,
    workers: int = 4,
):
    """Render a variable from a zarr store to an MP4 video.

    Generates PNGs first, then stitches them with ffmpeg.

    Parameters
    ----------
    input_path
        Path to the zarr store.
    variable
        Variable name to render.
    output_path
        Output MP4 file path. Defaults to ./{variable}.mp4.
    width
        Image width in pixels.
    height
        Image height in pixels.
    framerate
        Video framerate (fps).
    cmap
        Colorcet colormap name.
    png_dir
        Directory for intermediate PNGs. Defaults to a hidden dir next to output.
    overwrite
        Re-render PNGs and MP4 even if they already exist.
    bbox
        Explicit bounding box: lon_min lat_min lon_max lat_max.
        Mutually exclusive with --wkt.
    wkt
        WKT polygon file, or the name of a bundled region (e.g. ``--wkt med``).
        Mutually exclusive with --bbox.
    """
    if output_path is None:
        output_path = pathlib.Path(f"./{variable}.mp4")

    from spost._render import _to_mp4

    _to_mp4(
        input_path=input_path,
        variable=variable,
        output_path=output_path,
        width=width,
        height=height,
        framerate=framerate,
        cmap=cmap,
        overwrite=overwrite,
        png_dir=png_dir,
        region=resolve_region(bbox, wkt),
        workers=workers,
    )


def stations(
    *outputs_dirs: pathlib.Path,
    output_path: pathlib.Path = pathlib.Path("./stations"),
    staout_indices: Annotated[list[int], cyclopts.Parameter(consume_multiple=True)] | None = None,
):
    """Extract station time series to parquet files.

    Reads station.in and staout.nc (or legacy staout_*) files from one or more
    SCHISM outputs/ directories (for hotstart segments) and writes per-station
    parquet files, organized by variable.

    Parameters
    ----------
    outputs_dirs
        One or more SCHISM outputs/ directories.
    output_path
        Base directory for parquet output
    staout_indices
        Which staout indices to process (1-9). Defaults to auto-detect.
    """
    for d in outputs_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"Directory not found: {d}")
    if output_path is None:
        output_path = pathlib.Path("./stations")

    from spost._stations import _extract_stations

    _extract_stations(
        outputs_dirs=outputs_dirs,
        output_path=output_path,
        staout_indices=staout_indices,
    )

def tide(
    *,
    input_path: ExistingPath,
    output: ResolvedDirectory,
    tide_dir: ExistingDirectory,
    models: Annotated[
        list[str], cyclopts.Parameter(consume_multiple=True, negative=())
    ],
    chunk_size: int = 100,
    overwrite: Annotated[bool, cyclopts.Parameter(negative=())] = False,
):
    """
    Compute tidal constituent maps from SCHISM elevation output.

    Parameters
    ----------
    input_path
        Path to the zarr store.
    output : Path
        Output zarr store path for tidal coefficients.
    chunk_size : int
        Number of nodes per joblib chunk.
    overwrite : bool
        Overwrite existing output store if it exists.
    tide_dir
        Root of the pyTMD-style model store, i.e. the parent of the per-model
        sub-directories (``fes2014/``, ``fes2022b/``, ``TPXO10_atlas_v2/`` ...).
    models
        pyTMD database model names to interpolate onto the mesh (each becomes
        its own output variable). pyTMD resolves the sub-directory layout under
        --tide-dir, e.g.:
          * FES2014               -> fes2014/ocean_tide
          * FES2014_extrapolated  -> fes2014/ocean_tide_extrapolated
          * FES2022               -> fes2022b/ocean_tide_20241025
          * FES2022_extrapolated  -> fes2022b/ocean_tide_extrapolated
          * TPXO10-atlas-v2-nc    -> TPXO10_atlas_v2

        Example: ``--models FES2014 FES2022_extrapolated TPXO10-atlas-v2-nc``
        Full list: https://pytmd.readthedocs.io/en/latest/getting_started/Getting-Started.html#directories
    """
    from spost._tide import compute_tidemap

    compute_tidemap(
        input_path=input_path,
        output=output,
        chunk_size=chunk_size,
        overwrite=overwrite,
        tide_dir=tide_dir,
        models=models or None,
    )


def sal(
    *,
    input_path: ExistingPath | None = None,
    fes: ExistingDirectory | None = None,
    tides: ExistingPath | None = None,
    tides_var: str = "model",
    grid_n: int = 360,
    output_dir: ResolvedDirectory = pathlib.Path("."),
    constituents: Annotated[
        list[str], cyclopts.Parameter(consume_multiple=True, negative=())
    ] = [],
    overwrite: Annotated[bool, cyclopts.Parameter(negative=())] = False,
    start_date: Annotated[str | None, cyclopts.Parameter()] = None,
):
    """
    Generate SCHISM self-attraction & loading (SAL) gr3 files.

    Writes one ``loadtide_<C>.gr3`` per constituent, where each node line holds
    the SAL amplitude (metres) and Greenwich phase lag (degrees). Provide
    exactly one source:

    * ``--fes``   FES ``load_tide`` atlas, interpolated onto the mesh read from
      ``--input-path`` (legacy behaviour).
    * ``--tides`` a tidal-constituents artifact (``*-tides.zarr`` from
      ``extract tide``); SAL is computed directly from the ocean-tide constants
      (``--tides-var``) via a spherical-harmonic convolution, and the mesh is
      read from the artifact itself.

    The Greenwich phase lags are corrected by pre-subtracting the tidal
    equilibrium argument (V0+u, a.k.a. "tear" in SCHISM) at the simulation
    start date, so that SCHISM's iloadtide=1 formula produces correct results
    (see https://github.com/schism-dev/schism/issues/225).

    Parameters
    ----------
    input_path
        SCHISM zarr store (mesh source) — required with ``--fes``.
    fes
        Directory containing FES ``load_tide`` netCDF files
        (e.g. ``m2_fes2022.nc``, ``s2_fes2022.nc`` ...).
    tides
        Tidal-constituents artifact (``*-tides.zarr``) produced by
        ``extract tide``. Enables spherical-harmonic SAL mode; the mesh and
        constituents are both read from it.
    tides_var
        Which complex-constituent variable of the artifact to convolve
        (e.g. ``model``, ``FES2022_extrapolated``). Default ``model``.
    grid_n
        Driscoll-Healy grid resolution (latitude bands) for the spherical-
        harmonic transform. SAL is smooth, so 180-360 is ample. Default 360.
    output_dir
        Directory for the generated ``loadtide_<C>.gr3`` files.
    constituents
        Constituents to export. Defaults to the 8 major SAL constituents
        (M2, S2, K2, N2, O1, P1, Q1, K1) present in the source.
    overwrite
        Overwrite existing gr3 files.
    start_date
        Simulation start date (ISO-8601, e.g. "2020-01-01"). Required for
        correct phase adjustment. Without it, raw Greenwich phases are used
        (legacy behaviour, only valid when t=0 coincides with the tidal epoch).
    """
    from spost._tide import compute_sal

    compute_sal(
        input_path=input_path,
        fes=fes,
        tides=tides,
        tides_var=tides_var,
        grid_n=grid_n,
        output_dir=output_dir,
        constituents=constituents or None,
        overwrite=overwrite,
        start_date=start_date,
    )


def storm_max(
    *storms: str,
    input_path: ExistingDirectory,
    storms_file: ExistingPath | None = None,
    obs_path: ExistingDirectory | None = None,
    threshold: float = 1.0,
    obs_start: datetime.datetime | None = None,
    obs_end: datetime.datetime | None = None,
    metadata: pathlib.Path = pathlib.Path("meta.csv"),
    tracks: pathlib.Path = pathlib.Path("storm_tracks.zarr.zip"),
    output_dir: pathlib.Path = pathlib.Path("./max_elevation"),
    model_version: str | None = None,
    pad_hours: float = 24.0,
    buffer_deg: float | None = None,
    workers: int = 8,
    block: int = 12,
    mask_dry: bool = True,
    overwrite: Annotated[bool, cyclopts.Parameter(negative=())] = False,
    exclude_last: int = 0,
    dry_run: Annotated[bool, cyclopts.Parameter(negative=())] = False,
):
    """Per-storm maximum water elevation, cropped to the storm track region.

    Storms are looked up by name in the merged storm-track catalogue
    (CDS European windstorms + IBTrACS), restricted to tracks overlapping the
    run period. The time window is the track span +/- ``--pad-hours`` and the
    region is the track bounding box + ``--buffer-deg``. Writes one
    ``{storm}_{model_version}.nc`` per storm (cropped mesh, ``max_elevation``,
    ``time_of_max_elevation``) and a ``summary.csv`` in ``--output-dir``.

    Examples: ``spost extract storm-max Ciara Dennis LAURA --input-path r1205/runs``
    or ``spost extract storm-max --input-path r1205/runs --obs-path data/obs --threshold 1``.

    Parameters
    ----------
    storms
        Storm names (e.g. ``Ciara LAURA``). A name shared by several tracks in
        the run period (e.g. ``UNNAMED``) is skipped with a warning listing the
        candidates; pass the track ``sid`` instead (e.g. ``2020296N19087``).
    input_path
        SCHISM run directory; ``out2d_*.nc`` files are searched recursively.
    storms_file
        Text file with one storm name (or sid) per line, added to ``storms``.
        ``#`` comments are ignored and dashboard labels
        (``NAME - cds - YYYY-MM-DD``) are reduced to ``NAME``.
    obs_path
        IOC observation directory. When supplied, clean and detide the observations,
        then select storms using their maximum observed surge instead of ``storms``.
    threshold
        Minimum observed surge peak in metres for ``--obs-path`` selection.
    obs_start, obs_end
        Observation cleaning/detiding window. Defaults to the SCHISM output period.
    metadata
        IOC station metadata CSV, downloaded from Zenodo if missing.
    tracks
        ``storm_tracks.zarr.zip`` (Zenodo record 24130859); downloaded if missing.
    output_dir
        Directory for the per-storm NetCDF files and ``summary.csv``.
    model_version
        Model version used in the file names and attributes. Defaults to the
        last ``rNNNN`` component of ``--input-path`` (e.g. ``r1205``).
    pad_hours
        Padding added before the track start and after the track end.
    buffer_deg
        Buffer around the track bounding box [deg]. Defaults to 10 for CDS and
        5 for IBTrACS tracks.
    workers
        Parallel processes, one task per (storm, out2d file).
    block
        Time steps read per slab. Peak memory per worker is about
        4 x block x n_nodes x 4 B (~2 GB at 12 x 11M nodes).
    mask_dry
        Ignore dry nodes (``dryFlagNode``, else elevation + depth <= h0), so
        never-wet nodes are NaN.
    overwrite
        Recompute storms whose output file already exists.
    exclude_last
        Drop the last N out2d files (e.g. a segment still being written).
    dry_run
        Only log the resolved storms, windows, regions and files.
    """
    from spost._storm_max import read_storms_file
    from spost._storm_max import storm_max_elevation

    names = [*storms, *(read_storms_file(storms_file) if storms_file else [])]
    if obs_path is not None and names:
        raise ValueError("Storm names/files and --obs-path are mutually exclusive")
    catalogue = None
    if obs_path is not None:
        from spost._storm_max import index_outputs
        from spost._storm_obs import log_observed_storms
        from spost._storm_obs import select_observed_storms
        from spost._storm_obs import write_observed_storms_file

        index = index_outputs(input_path, exclude_last=exclude_last)
        start = obs_start or index.start.min()
        end = obs_end or index.end.max()
        catalogue = select_observed_storms(
            obs_dir=obs_path,
            tracks=tracks,
            start=start,
            end=end,
            min_surge=threshold,
            metadata=metadata,
        )
        log_observed_storms(catalogue, threshold)
        if catalogue.empty:
            raise ValueError(f"No storm reaches the observed surge threshold of {threshold:.2f} m")
        selection_file = write_observed_storms_file(
            catalogue, output_dir / "storms.txt", obs_path, threshold,
        )
        print(f"storm selection: {selection_file}", flush=True)
    storm_max_elevation(
        base_path=input_path,
        storms=names,
        catalogue=catalogue,
        tracks=tracks,
        output_dir=output_dir,
        model_version=model_version,
        pad_hours=pad_hours,
        buffer_deg=buffer_deg,
        workers=workers,
        block=block,
        mask_dry=mask_dry,
        overwrite=overwrite,
        exclude_last=exclude_last,
        dry_run=dry_run,
    )
