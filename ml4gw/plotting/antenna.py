"""
Mollweide plots of interferometer antenna patterns, computed with
``ml4gw.gw.compute_antenna_responses``, in the same sky coordinates
as ``plot_skymap`` so that the two can be compared or overlaid::

    fig = plt.figure()
    ax = fig.add_subplot(projection="mollweide")
    plot_antenna_pattern(["H1", "L1"], gmst=gmst, ax=ax, cmap="Greys")
    plot_skymap("amplfi.fits", ax=ax, shade=False)
"""

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from matplotlib import patheffects
from matplotlib.axes import Axes

from ..gw import compute_antenna_responses, get_ifo_geometry
from ..utils.interferometer import InterferometerGeometry
from .skymap import (
    _format_ra_axis,
    _mollweide_axis,
    _mollweide_grid,
    _ra_to_x,
)

LABELS = {
    "plus": r"$F_{+}$",
    "cross": r"$F_{\times}$",
    "rms": r"$\sqrt{F_{+}^2 + F_{\times}^2}$",
}


def _zenith(ifo: str) -> tuple[float, float]:
    """
    Earth-fixed longitude and latitude, in radians, of the direction
    normal to an interferometer's arms, where its response is largest
    """
    geometry = InterferometerGeometry(ifo)
    normal = torch.linalg.cross(geometry.x_arm, geometry.y_arm).double()
    if torch.dot(normal, geometry.vertex.double()) < 0:
        normal = -normal
    normal = normal / normal.norm()
    lon = torch.atan2(normal[1], normal[0]).item()
    lat = torch.asin(normal[2]).item()
    return lon, lat


def plot_antenna_pattern(
    ifos: str | Sequence[str],
    quantity: Literal["rms", "plus", "cross"] = "rms",
    gmst: float = 0,
    psi: float = 0,
    ax: Axes | None = None,
    cmap: str | None = None,
    colorbar: bool = True,
    mark_ifos: bool = True,
    center_ra: float = np.pi,
    flip_ra: bool = True,
    resolution: tuple[int, int] = (360, 180),
) -> Axes:
    """
    Plot the antenna pattern of an interferometer, or the combined
    sensitivity of a network of interferometers, on a Mollweide
    projection of the sky.

    Args:
        ifos:
            Name of an interferometer, e.g. ``"H1"``, or a list
            of names. For a list, the network response
            :math:`\\sqrt{\\sum_i F_{+,i}^2 + F_{\\times,i}^2}` is
            plotted, so ``quantity`` must be ``"rms"``.
        quantity:
            The response to plot. ``"plus"`` and ``"cross"`` plot
            the signed responses :math:`F_+` and :math:`F_\\times`
            to each polarization, which depend on ``psi``, while
            ``"rms"`` plots :math:`\\sqrt{F_+^2 + F_\\times^2}`,
            which doesn't.
        gmst:
            Greenwich mean sidereal time in radians, which sets the
            right ascension of each Earth-fixed direction. A source
            at right ascension ``ra`` has ``phi = ra - gmst`` in the
            convention of ``compute_antenna_responses``.
        psi:
            Polarization angle in radians, used for ``"plus"``
            and ``"cross"``
        ax:
            Axis with ``projection="mollweide"`` to plot on.
            If ``None``, a new figure and axis are created.
        cmap:
            Colormap for the response. Defaults to ``"RdBu_r"``,
            centered on 0, for the signed responses and
            ``"viridis"`` for ``"rms"``.
        colorbar: Whether to draw a colorbar
        mark_ifos:
            Whether to mark the direction overhead of each
            interferometer, where its response is largest
        center_ra:
            Right ascension in radians at the center of the plot.
            See ``plot_skymap``.
        flip_ra:
            If ``True``, right ascension increases to the left.
            See ``plot_skymap``.
        resolution:
            Number of ``(longitude, latitude)`` grid points the
            antenna pattern is evaluated at for plotting

    Returns:
        The axis the antenna pattern was drawn on
    """
    ifos = [ifos] if isinstance(ifos, str) else list(ifos)
    if not ifos:
        raise ValueError("Pass at least one interferometer")
    if quantity not in LABELS:
        raise ValueError(
            f"quantity must be one of {list(LABELS)}, got {quantity!r}"
        )
    if len(ifos) > 1 and quantity != "rms":
        raise ValueError(
            "Only quantity='rms' can be plotted for a network of "
            f"interferometers, got {quantity!r}"
        )

    ax = _mollweide_axis(ax)

    # evaluate the response on a regular grid in the plot's coordinates
    x_edges, y_edges, x, y = _mollweide_grid(resolution)
    xx, yy = np.meshgrid(x, y)
    ra = np.mod(center_ra - xx if flip_ra else center_ra + xx, 2 * np.pi)
    dec = torch.as_tensor(yy.ravel(), dtype=torch.float64)
    phi = torch.as_tensor(ra.ravel() - gmst, dtype=torch.float64)

    tensors, _ = get_ifo_geometry(*ifos)
    responses = compute_antenna_responses(
        theta=torch.pi / 2 - dec,
        psi=torch.full_like(dec, psi),
        phi=phi,
        detector_tensors=tensors.double(),
        modes=["plus", "cross"],
    )  # (num_points, 2, num_ifos)

    if quantity == "plus":
        response = responses[:, 0, 0]
    elif quantity == "cross":
        response = responses[:, 1, 0]
    else:
        response = responses.square().sum(dim=(1, 2)).sqrt()
    response = response.reshape(xx.shape).numpy()

    if quantity == "rms":
        kwargs = {"cmap": cmap or "viridis", "vmin": 0}
    else:
        vmax = np.abs(response).max()
        kwargs = {"cmap": cmap or "RdBu_r", "vmin": -vmax, "vmax": vmax}
    mesh = ax.pcolormesh(x_edges, y_edges, response, rasterized=True, **kwargs)
    if colorbar:
        label = LABELS[quantity]
        if len(ifos) > 1:
            label = r"Network $\sqrt{\sum_i F_{+,i}^2 + F_{\times,i}^2}$"
        ax.figure.colorbar(
            mesh,
            ax=ax,
            orientation="horizontal",
            pad=0.08,
            shrink=0.6,
            label=label,
        )

    if mark_ifos:
        for ifo in ifos:
            lon, lat = _zenith(ifo)
            px = _ra_to_x(lon + gmst, center_ra, flip_ra)
            ax.plot(
                px,
                lat,
                marker="o",
                markersize=6,
                markerfacecolor="white",
                markeredgecolor="black",
                linestyle="none",
                zorder=5,
            )
            ax.annotate(
                ifo,
                (px, lat),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
                zorder=5,
                # keep labels legible against any colormap
                path_effects=[
                    patheffects.withStroke(linewidth=2.5, foreground="white")
                ],
            )

    _format_ra_axis(ax, center_ra, flip_ra)
    return ax
