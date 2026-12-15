"""
Plots of the power spectral densities produced by
``ml4gw.transforms.SpectralDensity``, ``ml4gw.data.PsdEstimator``
and ``ml4gw.spectral``, e.g. to compare the noise in each
interferometer::

    spectral_density = SpectralDensity(sample_rate, fftlength=2)
    psd = spectral_density(X.double())  # X has shape (B, C, T)
    plot_asd(psd, sample_rate, index=0, labels=["H1", "L1"])
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from ._utils import ArrayLike, Index, _labels, _select_lines, _to_numpy


def _frequencies(
    num_freqs: int,
    sample_rate: float | None,
    frequencies: ArrayLike | None,
) -> np.ndarray:
    if (sample_rate is None) == (frequencies is None):
        raise ValueError("Pass exactly one of sample_rate or frequencies")
    if frequencies is None:
        return np.linspace(0, sample_rate / 2, num_freqs)
    frequencies = _to_numpy(frequencies)
    if frequencies.shape != (num_freqs,):
        raise ValueError(
            f"Expected {num_freqs} frequencies to match the spectrum, "
            f"got shape {frequencies.shape}"
        )
    return frequencies


def _plot_spectrum(
    psd: ArrayLike,
    sample_rate: float | None,
    frequencies: ArrayLike | None,
    ax: Axes | None,
    index: Index,
    labels: Sequence[str] | None,
    frange: tuple[float, float] | None,
    asd: bool,
    **kwargs,
) -> Axes:
    lines = _select_lines(psd, index)
    if np.iscomplexobj(lines):
        raise ValueError(
            "Spectrum is complex, e.g. a cross spectral density. "
            "Pass its absolute value to plot its magnitude."
        )
    freqs = _frequencies(lines.shape[-1], sample_rate, frequencies)
    labels = _labels(labels, len(lines))

    # the DC bin can't be shown on a log scale
    mask = freqs > 0
    if frange is not None:
        mask &= (freqs >= frange[0]) & (freqs <= frange[1])

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    for line, label in zip(lines, labels, strict=True):
        y = np.sqrt(line) if asd else line
        ax.plot(freqs[mask], y[mask], label=label, **kwargs)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency [Hz]")
    if asd:
        ax.set_ylabel(r"Amplitude spectral density [Hz$^{-1/2}$]")
    else:
        ax.set_ylabel(r"Power spectral density [Hz$^{-1}$]")
    ax.grid(True, which="both", linewidth=0.5, alpha=0.3)
    if labels[0] is not None:
        ax.legend()
    return ax


def plot_psd(
    psd: ArrayLike,
    sample_rate: float | None = None,
    frequencies: ArrayLike | None = None,
    ax: Axes | None = None,
    index: Index = None,
    labels: Sequence[str] | None = None,
    frange: tuple[float, float] | None = None,
    **kwargs,
) -> Axes:
    """
    Plot one or more power spectral densities on log-log axes,
    one line per channel.

    Args:
        psd:
            One-sided power spectral density with shape
            ``(..., num_freqs)``, e.g. the ``(B, C, F)`` output
            of ``SpectralDensity``
        sample_rate:
            Sample rate in Hz of the timeseries the PSD was
            computed from. The frequency bins are then taken
            to evenly span 0 Hz to the Nyquist frequency, which
            is the case for the output of ``SpectralDensity``
            whenever ``fftlength * sample_rate`` is even.
            Pass either this or ``frequencies``.
        frequencies:
            Frequency in Hz of each of the ``num_freqs`` bins
        ax:
            Axis to plot on. If ``None``, a new figure and axis
            are created.
        index:
            Index into the leading dimensions of ``psd`` selecting
            a 1D spectrum, or a 2D ``(channel, frequency)`` array
            whose channels are plotted as separate lines, e.g.
            ``0`` for the first batch element of a ``(B, C, F)``
            tensor. May be omitted if ``psd`` has at most two
            dimensions, or every other dimension has size 1.
        labels:
            Legend label for each channel, e.g. interferometer names
        frange:
            Lower and upper frequency limit in Hz to plot.
            The DC bin is never plotted.
        **kwargs:
            Additional arguments passed to ``ax.plot``

    Returns:
        The axis the PSDs were drawn on
    """
    return _plot_spectrum(
        psd,
        sample_rate,
        frequencies,
        ax,
        index,
        labels,
        frange,
        asd=False,
        **kwargs,
    )


def plot_asd(
    psd: ArrayLike,
    sample_rate: float | None = None,
    frequencies: ArrayLike | None = None,
    ax: Axes | None = None,
    index: Index = None,
    labels: Sequence[str] | None = None,
    frange: tuple[float, float] | None = None,
    **kwargs,
) -> Axes:
    """
    Plot the amplitude spectral density, i.e. the square root,
    of one or more power spectral densities on log-log axes,
    one line per channel.

    Takes a PSD, not an ASD, so that the output of ``SpectralDensity``
    can be passed directly. All arguments are as for ``plot_psd``.

    Returns:
        The axis the ASDs were drawn on
    """
    return _plot_spectrum(
        psd,
        sample_rate,
        frequencies,
        ax,
        index,
        labels,
        frange,
        asd=True,
        **kwargs,
    )
