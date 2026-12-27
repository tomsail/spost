import typing

import cyclopts
from cyclopts import Group
from cyclopts.types import ResolvedExistingFile

from ._cli import clip
from ._cli import cmems_grid
from ._cli import sal
from ._cli import sst_regrid
from ._cli import stations
from ._cli import storm_max
from ._cli import tide
from ._cli import to_mp4
from ._cli import to_pngs
from ._cli import to_zarr
from ._cli import ugrid
from .validate._cli import compare_cmd
from .validate._cli import fetch_obs_cmd
from .validate._cli import report_cmd
from .validate._cli import tidal_cmd
from .validate._cli import validate

# Store all subcommand apps in a list for easy config application
_Subcommands: list[cyclopts.App] = []


def register_subcommand(parent_app: cyclopts.App, name: str, help: str) -> cyclopts.App:
    """Helper to register subcommands and track them for config setup."""
    subcommand_app = cyclopts.App(name=name, help=help)
    _ = parent_app.command(subcommand_app)
    _Subcommands.append(subcommand_app)
    return subcommand_app


app = cyclopts.App()
app.meta.group_parameters = Group("Parameters",sort_key=None)

# Child apps
extract_app = register_subcommand(app, "extract", "Convert/Extract SCHISM files to readable outputs")
plot_app = register_subcommand(app, "plot", "Produce graphs from SCHISM outputs")
skill_app = register_subcommand(app, "skill", "Validation pipeline: fetch obs, compare, tidal harmonics, report.")

# Groups in extract
convert_group = Group("Conversion", sort_key=0)
extract1D_group = Group("Extract Time Series", sort_key=2)
extract2D_group = Group("Extract Maps", sort_key=3)
transects_group = Group("Extract Transects", sort_key=4)
group_commands=Group("Commands", sort_key=3),

# Groups in plot
render_group = Group("Render tools", sort_key=0)

# Groups in skill
station_group = Group("1D TS analysis", sort_key=0)
map_group = Group("2D analysis", sort_key=1)
report_group = Group("Reporting", sort_key=2)
auto_group = Group("Auto", sort_key=3)

_ = extract_app.command(to_zarr, group=convert_group)
_ = extract_app.command(
    ugrid,
    group=extract2D_group,
    help="Export hgrid.gr3 or an embedded SCHISM NetCDF/Zarr mesh as an ESMF-ready UGRID file",
)
_ = extract_app.command(
    cmems_grid,
    group=extract2D_group,
    help="Build an ESMF-ready CF grid and surface land mask from one CMEMS NetCDF file",
)
_ = extract_app.command(
    sst_regrid,
    group=extract2D_group,
    help="Aggregate SCHISM SST by CMEMS period and apply precomputed ESMF conservative weights",
)
_ = extract_app.command(stations, group=extract1D_group)
_ = extract_app.command(clip, group=extract2D_group)
_ = extract_app.command(tide, group=extract2D_group)
_ = extract_app.command(sal, group=extract2D_group)
_ = extract_app.command(storm_max, group=extract2D_group)
_ = plot_app.command(to_pngs, group=render_group)
_ = plot_app.command(to_mp4, group=render_group)
_ = skill_app.command(fetch_obs_cmd, name="fetch-obs", group=station_group)
_ = skill_app.command(compare_cmd, name="compare", group=station_group)
_ = skill_app.command(tidal_cmd, name="tidal", group=map_group)
_ = skill_app.command(report_cmd, name="report", group=report_group)
_ = skill_app.command(validate, name="validate", group=auto_group)

@app.meta.default
def _meta(
    *tokens: typing.Annotated[str, cyclopts.Parameter(show=False, allow_leading_hyphen=True)],
    config: ResolvedExistingFile | None = None,
    verbose: typing.Annotated[bool, cyclopts.Parameter(negative=())] = False,
):
    """
    Post processing tools for SCHISM output

    Args:
        config: Path to configuration file (default: pyproject.toml)
        verbose: Enable verbose output
    """
    import logging

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s")

    if verbose:
        print(f"Loading configuration from: {config}")


    if config is not None:
        config_handler = cyclopts.config.Toml(
            config,
            root_keys=["spost"],
            use_commands_as_keys=True,
            allow_unknown=True,
            search_parents=False,
        )

        # Apply config to main app
        app.config = config_handler

        # Apply config to all registered subcommands
        for sub in _Subcommands:
            sub.config = config_handler

    if verbose and config is not None:
        print(f"Configuration loaded successfully from {config.absolute()}")
    elif verbose:
        print(f"Config file {config} not found, using defaults")

    app(tokens)
