"""Readers for ADCIRC / OceanMesh2D ``fort.14`` grids and ``fort.24`` SAL forcing.

``fort.14`` holds the mesh (node coordinates + triangular connectivity),
``fort.24`` holds the self-attraction & loading (SAL) tide forcing as an
amplitude / phase pair per constituent and per node.

The readers return SCHISM-style :class:`xarray.Dataset` objects
(``SCHISM_hgrid_node_x/y``, ``SCHISM_hgrid_face_nodes`` 1-based, ``depth``) so
that the existing mesh helpers in :mod:`spost._utils` (``build_faces``,
``build_simplices``, ``is_overlapping``) can be reused directly.
"""
from __future__ import annotations

import pathlib

import numpy as np
import xarray as xr


def read_fort14(path: str | pathlib.Path) -> xr.Dataset:
    """Read an ADCIRC / OceanMesh2D ``fort.14`` grid file.

    Parameters
    ----------
    path
        Path to the ``fort.14`` file.

    Returns
    -------
    xarray.Dataset
        Dataset with SCHISM-style mesh variables:

        - ``SCHISM_hgrid_node_x`` / ``SCHISM_hgrid_node_y`` -- node lon/lat,
          dims ``(nSCHISM_hgrid_node,)``.
        - ``depth`` -- nodal depth/bathymetry, dims ``(nSCHISM_hgrid_node,)``.
        - ``SCHISM_hgrid_face_nodes`` -- **1-based** triangle connectivity,
          dims ``(nSCHISM_hgrid_face, 3)`` (matches the SCHISM convention used
          by :func:`spost._utils.build_faces`).
    """
    path = pathlib.Path(path)
    with path.open() as fh:
        title = fh.readline().strip()
        ne, nn = (int(tok) for tok in fh.readline().split()[:2])

    # Node table: id, lon, lat, depth  (NN rows starting after the 2 header lines)
    nodes = np.loadtxt(path, skiprows=2, max_rows=nn)
    lon = nodes[:, 1].astype("float64")
    lat = nodes[:, 2].astype("float64")
    depth = nodes[:, 3].astype("float64")

    # Element table: id, nvertices(=3), n1, n2, n3  (NE rows after the nodes)
    elems = np.loadtxt(path, skiprows=2 + nn, max_rows=ne, dtype="int64")
    if np.any(elems[:, 1] != 3):
        raise ValueError("The fort.14/GR3 reader only supports triangular elements")
    faces = elems[:, 2:5]  # 1-based node indices, keep 1-based for SCHISM convention

    ds = xr.Dataset(
        data_vars={
            "SCHISM_hgrid_node_x": ("nSCHISM_hgrid_node", lon),
            "SCHISM_hgrid_node_y": ("nSCHISM_hgrid_node", lat),
            "depth": ("nSCHISM_hgrid_node", depth),
            "SCHISM_hgrid_face_nodes": (
                ("nSCHISM_hgrid_face", "nMaxSCHISM_hgrid_face_nodes"),
                faces,
            ),
        },
        attrs={"title": title, "source": str(path)},
    )
    return ds


def read_fort24(
    path: str | pathlib.Path,
    n_nodes: int | None = None,
) -> xr.Dataset:
    """Read an ADCIRC ``fort.24`` self-attraction & loading (SAL) forcing file.

    The file is a sequence of per-constituent blocks::

        <NAME> SAL          # label
        <frequency>         # constituent angular frequency (rad/s)
        1                   # forcing flag
        <NAME>              # constituent name
        <node_id> <amp> <phase>
        ... (one line per node)

    Parameters
    ----------
    path
        Path to the ``fort.24`` file.
    n_nodes
        Number of nodes per block. If ``None`` (default) the block length is
        auto-detected by reading data lines until the next header.

    Returns
    -------
    xarray.Dataset
        ``amplitude`` (metres) and ``phase`` (degrees) with dims
        ``(nSCHISM_hgrid_node, constituent)``, plus a ``frequency`` coordinate
        indexed by ``constituent``.
    """
    path = pathlib.Path(path)
    lines = path.read_text().splitlines()

    def _is_data(line: str) -> bool:
        parts = line.split()
        if len(parts) != 3:
            return False
        try:
            int(parts[0])
            float(parts[1])
            float(parts[2])
        except ValueError:
            return False
        return True

    names: list[str] = []
    freqs: list[float] = []
    amps: list[np.ndarray] = []
    phases: list[np.ndarray] = []

    i = 0
    n = len(lines)
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        # 4-line header: label, frequency, flag, constituent name
        freq = float(lines[i + 1].split()[0])
        name = lines[i + 3].strip()
        i += 4

        block = []
        if n_nodes is not None:
            block = lines[i : i + n_nodes]
            i += n_nodes
        else:
            while i < n and _is_data(lines[i]):
                block.append(lines[i])
                i += 1

        arr = np.array([ln.split() for ln in block], dtype="float64")
        # columns: node_id, amplitude, phase
        names.append(name)
        freqs.append(freq)
        amps.append(arr[:, 1])
        phases.append(arr[:, 2])

    amp = np.stack(amps, axis=1)  # (nn, nconst)
    phase = np.stack(phases, axis=1)

    ds = xr.Dataset(
        data_vars={
            "amplitude": (("nSCHISM_hgrid_node", "constituent"), amp),
            "phase": (("nSCHISM_hgrid_node", "constituent"), phase),
        },
        coords={
            "constituent": np.array(names, dtype=object),
            "frequency": ("constituent", np.array(freqs, dtype="float64")),
        },
        attrs={"source": str(path)},
    )
    return ds


def read_fort_tides(
    fort14: str | pathlib.Path,
    fort24: str | pathlib.Path,
) -> xr.Dataset:
    """Read a ``fort.14`` grid and a ``fort.24`` SAL file into a single dataset.

    The mesh from ``fort.14`` (coordinates + connectivity) is merged with the
    ``amplitude`` / ``phase`` fields from ``fort.24``. The result is directly
    usable with :func:`spost._render.plot_trimesh`.

    Parameters
    ----------
    fort14
        Path to the ``fort.14`` grid file.
    fort24
        Path to the ``fort.24`` SAL forcing file.

    Returns
    -------
    xarray.Dataset
        Merged mesh + ``amplitude`` / ``phase`` (dims ``(nSCHISM_hgrid_node,
        constituent)``).
    """
    mesh = read_fort14(fort14)
    n_nodes = mesh.sizes["nSCHISM_hgrid_node"]
    sal = read_fort24(fort24, n_nodes=n_nodes)

    if sal.sizes["nSCHISM_hgrid_node"] != n_nodes:
        raise ValueError(
            f"Node count mismatch: fort.14 has {n_nodes} nodes but fort.24 has "
            f"{sal.sizes['nSCHISM_hgrid_node']} amplitude/phase rows per constituent."
        )

    return xr.merge([mesh, sal], combine_attrs="override")
