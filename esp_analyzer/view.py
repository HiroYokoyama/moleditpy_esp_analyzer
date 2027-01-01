"""3D PyVista rendering of the ESP isosurface and surface extrema."""

from __future__ import annotations

import logging

import numpy as np

ACTOR_SURFACE = "esp_surface"
ACTOR_MAXIMA = "esp_extrema_max"
ACTOR_MINIMA = "esp_extrema_min"
BAR_TITLE_AU = "ESP (a.u.)\n"
BAR_TITLE_KCAL = "ESP (kcal/mol)\n"
#: At the bottom right of the 3D view, alike in all analyzers.
COLOR_BAR = {
    "vertical": False,
    "width": 0.45,
    "height": 0.08,
    "position_x": 0.5,
    "position_y": 0.03,
}

#: Colormaps matching MoleditPy's Mapped Cube Viewer / ORCA Result Analyzer.
#: The first (jet_r) draws negative (electron-rich) regions in red and positive in blue.
COLORMAPS = (
    "jet_r", "jet", "rainbow_r", "rainbow", "bwr_r", "bwr", "seismic_r", "seismic",
    "coolwarm_r", "coolwarm", "viridis_r", "viridis", "plasma_r", "plasma",
    "magma_r", "magma", "inferno_r", "inferno",
)  # fmt: skip

_LOG = logging.getLogger(__name__)


def draw_esp_surface(
    plotter,
    surface,
    values,
    limits,
    cmap="jet_r",
    opacity=0.85,
    bar_title=BAR_TITLE_AU,
    fmt="%.3f",
    color_bar=True,
    render=True,
):
    """Draw *surface* colored by *values* within *limits* on *plotter*."""
    if plotter is None:
        return
    clear_esp_surface(plotter)
    mesh = surface.copy()
    mesh.point_data["V"] = np.asarray(values, dtype=float)
    plotter.add_mesh(
        mesh,
        scalars="V",
        cmap=cmap,
        clim=list(limits),
        opacity=float(opacity),
        smooth_shading=True,
        name=ACTOR_SURFACE,
        show_scalar_bar=color_bar,
        scalar_bar_args={
            "title": bar_title,
            "fmt": fmt,
            "n_labels": 5,
            **COLOR_BAR,
        },
        render=False,
    )
    if render:
        plotter.render()


def draw_extrema_markers(plotter, extrema, radius=0.14, render=True):
    """Draw spheres at local surface maxima (blue) and minima (red)."""
    import pyvista as pv

    if plotter is None:
        return
    clear_extrema_markers(plotter)
    max_pts = [
        (e["x_ang"], e["y_ang"], e["z_ang"]) for e in extrema if e["kind"] == "Max"
    ]
    min_pts = [
        (e["x_ang"], e["y_ang"], e["z_ang"]) for e in extrema if e["kind"] == "Min"
    ]
    sphere = pv.Sphere(radius=radius, theta_resolution=12, phi_resolution=12)
    if max_pts:
        cloud = pv.PolyData(np.array(max_pts, dtype=float))
        plotter.add_mesh(
            cloud.glyph(geom=sphere, scale=False, orient=False),
            color="#1f77b4",
            smooth_shading=True,
            name=ACTOR_MAXIMA,
        )
    if min_pts:
        cloud = pv.PolyData(np.array(min_pts, dtype=float))
        plotter.add_mesh(
            cloud.glyph(geom=sphere, scale=False, orient=False),
            color="#d62728",
            smooth_shading=True,
            name=ACTOR_MINIMA,
        )
    if render:
        plotter.render()


def clear_esp_surface(plotter):
    """Remove the ESP surface actor and any ESP scalar bar."""
    if plotter is None:
        return
    plotter.remove_actor(ACTOR_SURFACE)
    for title in (BAR_TITLE_AU, BAR_TITLE_KCAL):
        try:
            plotter.remove_scalar_bar(title)
        except (AttributeError, KeyError, IndexError, StopIteration):
            _LOG.debug("No ESP scalar bar %r to remove", title)


def clear_extrema_markers(plotter):
    """Remove the extrema sphere actors."""
    if plotter is None:
        return
    plotter.remove_actor(ACTOR_MAXIMA)
    plotter.remove_actor(ACTOR_MINIMA)


def clear_all(plotter):
    """Remove all ESP actors and scalar bars from *plotter*."""
    clear_esp_surface(plotter)
    clear_extrema_markers(plotter)
    if plotter is not None:
        plotter.render()
