"""
Time-frequency plots of the spectrograms produced by
``ml4gw.transforms``. ``plot_qtransform`` reads the frequency and time
axes directly from the transform that produced a spectrogram, so that
Q-transform rows are drawn at the frequencies they actually represent,
while ``plot_spectrogram`` is a general-purpose function for any
spectrogram whose bin centers are known.

As with ``plot_skymap``, plots are drawn onto a caller-provided axis
when one is given, so that styling and layout are left to the caller::

    qscan = QScan(duration, sample_rate, (128, 512), frange=[20, 500])
    spec = qscan(X)  # X has shape (B, C, T)

    fig, axs = plt.subplots(1, 2, sharey=True)
    for i, (ax, ifo) in enumerate(zip(axs, ["H1", "L1"])):
        plot_qtransform(spec, qscan, ax=ax, index=(0, i))
        ax.set_title(ifo)
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm

from ..transforms.qtam import QTAMScan, SingleQTAM
from ..transforms.qtransform import QScan, SingleQTransform
from ._utils import ArrayLike, Index, _select, _to_numpy


def _edges(centers: np.ndarray, log: bool) -> np.ndarray:
    """
    Compute bin edges from bin centers, taking midpoints
    in log space if ``log`` is ``True``
    """
    centers = np.asarray(centers, dtype=np.float64)
    if log:
        if (centers <= 0).any():
            raise ValueError(
                "Frequencies must be positive to be plotted on a log scale"
            )
        return np.exp(_edges(np.log(centers), log=False))
    if len(centers) == 1:
        return centers + np.array([-0.5, 0.5])
    mid = (centers[:-1] + centers[1:]) / 2
    first = 2 * centers[0] - mid[0]
    last = 2 * centers[-1] - mid[-1]
    return np.concatenate([[first], mid, [last]])


def _select_2d(spectrogram: np.ndarray, index: Index) -> np.ndarray:
    """Select a single 2D ``(frequency, time)`` spectrogram"""
    example = "index=(0, 0) for the first channel of the first batch element"
    spectrogram = _select(spectrogram, index, 2, example)
    if spectrogram.ndim != 2:
        raise ValueError(
            "index must select a 2D (frequency, time) spectrogram, "
            f"got shape {spectrogram.shape}"
        )
    return spectrogram


def plot_spectrogram(
    spectrogram: ArrayLike,
    frequencies: ArrayLike,
    times: ArrayLike,
    ax: Axes | None = None,
    index: Index = None,
    log_freq: bool = True,
    t0: float = 0,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    log_color: bool = False,
    colorbar: bool = True,
    colorbar_label: str | None = None,
) -> Axes:
    """
    Plot a spectrogram whose frequency and time bin centers are known.

    Bins are drawn with ``pcolormesh``, so frequencies need not be
    evenly spaced. For example, to plot the output of
    ``MultiResolutionSpectrogram``, whose frequency bins evenly span
    0 Hz to the Nyquist frequency::

        spec = transform(X)
        num_freqs, num_times = spec.shape[-2:]
        plot_spectrogram(
            spec,
            frequencies=np.linspace(0, sample_rate / 2, num_freqs),
            times=np.linspace(0, kernel_length, num_times),
            index=(0, 0),
            log_freq=False,
        )

    Args:
        spectrogram:
            Real or complex spectrogram with shape
            ``(..., num_freqs, num_times)``. Complex values are
            plotted as energy, i.e. ``abs(spectrogram) ** 2``.
        frequencies:
            Center frequency in Hz of each of the ``num_freqs`` rows
        times:
            Center time in seconds of each of the ``num_times`` columns
        ax:
            Axis to plot on. If ``None``, a new figure and axis
            are created.
        index:
            Index into the leading dimensions of ``spectrogram``
            selecting the single spectrogram to plot, e.g. ``(0, 1)``
            for the second channel of the first batch element of a
            ``(B, C, F, T)`` tensor. May be omitted if every leading
            dimension has size 1.
        log_freq:
            Whether to use a log-scaled frequency axis. Bin edges
            are then placed at the geometric midpoints between
            neighboring frequencies.
        t0:
            Offset in seconds added to ``times``, e.g. to plot
            against GPS time or relative to an event
        cmap: Colormap for the spectrogram
        vmin: Lower limit of the color scale
        vmax: Upper limit of the color scale
        log_color: Whether to use a log-scaled color scale
        colorbar: Whether to draw a colorbar
        colorbar_label: Label for the colorbar

    Returns:
        The axis the spectrogram was drawn on
    """
    spectrogram = _to_numpy(spectrogram)
    if np.iscomplexobj(spectrogram):
        spectrogram = np.abs(spectrogram) ** 2
    spectrogram = _select_2d(spectrogram, index)

    frequencies = _to_numpy(frequencies)
    times = _to_numpy(times) + t0
    num_freqs, num_times = spectrogram.shape
    if frequencies.shape != (num_freqs,):
        raise ValueError(
            f"Expected {num_freqs} frequencies to match the spectrogram's "
            f"shape {spectrogram.shape}, got shape {frequencies.shape}"
        )
    if times.shape != (num_times,):
        raise ValueError(
            f"Expected {num_times} times to match the spectrogram's "
            f"shape {spectrogram.shape}, got shape {times.shape}"
        )

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    if log_color:
        norm = LogNorm(vmin=vmin, vmax=vmax)
        vmin = vmax = None
    else:
        norm = None

    mesh = ax.pcolormesh(
        _edges(times, log=False),
        _edges(frequencies, log=log_freq),
        spectrogram,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    if log_freq:
        ax.set_yscale("log")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    if colorbar:
        ax.figure.colorbar(mesh, ax=ax, label=colorbar_label)
    return ax


def _single_qtransform_axes(
    transform: SingleQTransform, num_freqs: int, num_times: int
) -> tuple[np.ndarray, np.ndarray]:
    dt = transform.duration / num_times
    if transform.interpolation_method == "spline":
        # rows and columns are evaluated exactly at these points
        frequencies = np.geomspace(*transform.frange, num_freqs)
        times = np.arange(num_times) * dt
        return frequencies, times

    # Otherwise, the Q-tile rows at ``transform.freqs`` are resampled
    # by ``F.interpolate``, which is evenly spaced in row index, i.e.
    # roughly in log frequency, and uses ``align_corners=False``
    freqs = transform.freqs.double().cpu().numpy()
    n = len(freqs)
    coords = (np.arange(num_freqs) + 0.5) * n / num_freqs - 0.5
    coords = np.clip(coords, 0, n - 1)
    frequencies = np.exp(np.interp(coords, np.arange(n), np.log(freqs)))
    times = (np.arange(num_times) + 0.5) * dt
    return frequencies, times


def _qtam_axes(
    transform: SingleQTAM, num_freqs: int, num_times: int
) -> tuple[np.ndarray, np.ndarray]:
    if num_freqs != len(transform.freqs):
        raise ValueError(
            f"Spectrogram has {num_freqs} frequency rows, but the "
            f"transform has {len(transform.freqs)}"
        )
    frequencies = transform.freqs.double().cpu().numpy()
    # sample i of each row's inverse FFT is at time i * duration / num_time
    times = np.arange(num_times) * transform.duration / num_times
    return frequencies, times


def _resolve_transform(
    transform: SingleQTransform | QScan | SingleQTAM | QTAMScan,
    q_index: int | None,
) -> SingleQTransform | SingleQTAM:
    if isinstance(transform, (SingleQTransform, SingleQTAM)):
        if q_index is not None:
            raise ValueError(
                "q_index is only used with a QScan or QTAMScan transform"
            )
        return transform

    if isinstance(transform, QTAMScan):
        if q_index is None:
            raise ValueError(
                "q_index must be given to plot the output of a QTAMScan. "
                "Pass the index returned alongside the coefficients."
            )
        return transform.transforms[q_index]

    if isinstance(transform, QScan):
        if q_index is not None:
            return transform.q_transforms[q_index]
        # QScan doesn't report which Q plane it chose, but if every
        # plane spans the same frequency range, the axes are identical
        planes = transform.q_transforms
        franges = {tuple(t.frange) for t in planes}
        methods = {t.interpolation_method for t in planes}
        if len(franges) == 1 and methods == {"spline"}:
            return planes[0]
        raise ValueError(
            "The Q planes of this QScan cover different frequencies, "
            "so the frequency axis of its output depends on which "
            "Q value was chosen. Pass q_index to choose one, or pass "
            "an explicit frange when constructing the QScan and use "
            "interpolation_method='spline'."
        )

    raise TypeError(
        "transform must be a SingleQTransform, QScan, SingleQTAM or "
        f"QTAMScan, got {type(transform).__name__}"
    )


def plot_qtransform(
    spectrogram: ArrayLike,
    transform: SingleQTransform | QScan | SingleQTAM | QTAMScan,
    ax: Axes | None = None,
    index: Index = None,
    q_index: int | None = None,
    t0: float = 0,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    log_color: bool = False,
    colorbar: bool = True,
    colorbar_label: str | None = None,
) -> Axes:
    """
    Plot the output of a Q-transform, with the frequency and time
    axes taken from the transform that produced it.

    For ``SingleQTransform`` and ``QScan``, the frequency of each
    row accounts for how the Q-tiles were interpolated. For
    ``SingleQTAM`` and ``QTAMScan``, rows are plotted at the
    transform's ``freqs`` and complex coefficients are plotted as
    energy, ``abs(Z) ** 2``.

    Args:
        spectrogram:
            Output of ``transform``, with shape
            ``(..., num_freqs, num_times)``
        transform:
            The transform that produced ``spectrogram``
        ax:
            Axis to plot on. If ``None``, a new figure and axis
            are created.
        index:
            Index into the leading dimensions of ``spectrogram``
            selecting the single spectrogram to plot. See
            ``plot_spectrogram``.
        q_index:
            For a scan, the index of the Q plane that produced
            ``spectrogram``. Required for a ``QTAMScan``, whose
            ``forward`` returns this index. A ``QScan`` doesn't
            report it, so it may be omitted only if every Q plane
            has the same frequency axis, which requires an explicit
            ``frange`` and ``interpolation_method="spline"``.
        t0:
            Offset in seconds added to the times, e.g. to plot
            against GPS time or relative to an event
        cmap: Colormap for the spectrogram
        vmin: Lower limit of the color scale
        vmax: Upper limit of the color scale
        log_color: Whether to use a log-scaled color scale
        colorbar: Whether to draw a colorbar
        colorbar_label:
            Label for the colorbar. Defaults to "Normalized energy"
            for ``SingleQTransform`` and ``QScan``, and "Energy"
            for ``SingleQTAM`` and ``QTAMScan``.

    Returns:
        The axis the spectrogram was drawn on
    """
    plane = _resolve_transform(transform, q_index)
    num_freqs, num_times = spectrogram.shape[-2:]
    if isinstance(plane, SingleQTAM):
        frequencies, times = _qtam_axes(plane, num_freqs, num_times)
        default_label = "Energy"
    else:
        expected = tuple(plane.spectrogram_shape)
        if (num_freqs, num_times) != expected:
            raise ValueError(
                f"Spectrogram has shape {(num_freqs, num_times)}, but the "
                f"transform's spectrogram_shape is {expected}"
            )
        frequencies, times = _single_qtransform_axes(
            plane, num_freqs, num_times
        )
        default_label = "Normalized energy"

    return plot_spectrogram(
        spectrogram,
        frequencies,
        times,
        ax=ax,
        index=index,
        log_freq=True,
        t0=t0,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        log_color=log_color,
        colorbar=colorbar,
        colorbar_label=(
            default_label if colorbar_label is None else colorbar_label
        ),
    )
