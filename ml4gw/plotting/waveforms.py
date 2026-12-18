"""
Plots of timeseries such as waveform polarizations, the strain they
project onto each interferometer, and whitened data.

Generators place their waveforms differently in time, so the time
axis is set by the caller. The burst generators in
``ml4gw.waveforms.adhoc`` store the time of each sample, centered on
0, in their ``times`` buffer::

    generator = SineGaussian(sample_rate, duration)
    cross, plus = generator(**params)
    plot_polarizations(times=generator.times, index=0, plus=plus, cross=cross)

while ``TimeDomainCBCWaveformGenerator`` places coalescence
``right_pad`` seconds before the end of the window, so its waveforms
can be plotted relative to coalescence with
``t0=right_pad - duration``.

Calling these functions repeatedly on the same axis overlays the
plots, e.g. to draw a whitened injection over whitened background::

    ax = plot_timeseries(background, sample_rate, index=(0, 0), color="0.7")
    plot_timeseries(injected, sample_rate, ax=ax, index=(0, 0))
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from ._utils import ArrayLike, Index, _labels, _select_lines, _to_numpy

POLARIZATION_LABELS = {
    "plus": r"$h_{+}$",
    "cross": r"$h_{\times}$",
    "breathing": r"$h_{b}$",
}


def _times(
    num_samples: int,
    sample_rate: float | None,
    times: ArrayLike | None,
    t0: float,
) -> np.ndarray:
    if (sample_rate is None) == (times is None):
        raise ValueError("Pass exactly one of sample_rate or times")
    if times is None:
        return np.arange(num_samples) / sample_rate + t0
    times = _to_numpy(times)
    if times.shape != (num_samples,):
        raise ValueError(
            f"Expected {num_samples} times to match the timeseries, "
            f"got shape {times.shape}"
        )
    return times + t0


def plot_timeseries(
    x: ArrayLike,
    sample_rate: float | None = None,
    times: ArrayLike | None = None,
    ax: Axes | None = None,
    index: Index = None,
    labels: Sequence[str] | None = None,
    t0: float = 0,
    **kwargs,
) -> Axes:
    """
    Plot one or more timeseries, one line per channel, e.g. the
    ``(B, C, T)`` strain returned by ``compute_observed_strain``
    or ``WaveformProjector``, or whitened data.

    Args:
        x:
            Timeseries with shape ``(..., num_samples)``
        sample_rate:
            Sample rate in Hz, in which case the samples are
            plotted at times ``t0 + arange(num_samples) / sample_rate``.
            Pass either this or ``times``.
        times:
            Time in seconds of each of the ``num_samples`` samples,
            e.g. the ``times`` buffer of an adhoc waveform generator
        ax:
            Axis to plot on. If ``None``, a new figure and axis
            are created.
        index:
            Index into the leading dimensions of ``x`` selecting
            a 1D timeseries, or a 2D ``(channel, time)`` array
            whose channels are plotted as separate lines, e.g.
            ``0`` for the first batch element of a ``(B, C, T)``
            tensor. May be omitted if ``x`` has at most two
            dimensions, or every other dimension has size 1.
        labels:
            Legend label for each channel, e.g. interferometer names
        t0:
            Offset in seconds added to the times, e.g. to plot
            against GPS time or relative to an event
        **kwargs:
            Additional arguments passed to ``ax.plot``

    Returns:
        The axis the timeseries were drawn on
    """
    lines = _select_lines(x, index)
    t = _times(lines.shape[-1], sample_rate, times, t0)
    labels = _labels(labels, len(lines))

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    for line, label in zip(lines, labels, strict=True):
        ax.plot(t, line, label=label, **kwargs)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Strain")
    ax.grid(True, linewidth=0.5, alpha=0.3)
    if labels[0] is not None:
        ax.legend()
    return ax


def plot_polarizations(
    sample_rate: float | None = None,
    times: ArrayLike | None = None,
    ax: Axes | None = None,
    index: Index = None,
    t0: float = 0,
    **polarizations: ArrayLike,
) -> Axes:
    """
    Plot the polarizations of a gravitational waveform, labeled
    by name. Polarizations are passed by keyword, as for
    ``compute_observed_strain``, e.g.
    ``plot_polarizations(sample_rate, index=0, plus=hp, cross=hc)``.

    Args:
        sample_rate:
            Sample rate in Hz. Pass either this or ``times``.
            See ``plot_timeseries``.
        times:
            Time in seconds of each sample, e.g. the ``times``
            buffer of an adhoc waveform generator
        ax:
            Axis to plot on. If ``None``, a new figure and axis
            are created.
        index:
            Index into the leading dimensions of each polarization
            selecting a 1D timeseries, e.g. ``0`` for the first
            waveform in a ``(batch, time)`` tensor. May be omitted
            if every polarization is 1D.
        t0:
            Offset in seconds added to the times
        **polarizations:
            Timeseries for each polarization, e.g. ``plus``,
            ``cross`` and ``breathing``

    Returns:
        The axis the polarizations were drawn on
    """
    if not polarizations:
        raise ValueError("Pass at least one polarization, e.g. plus=hp")

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    for name, h in polarizations.items():
        h = _select_lines(h, index)
        if len(h) != 1:
            raise ValueError(
                f"index must select a 1D timeseries from {name!r}, "
                f"got shape {h.shape}"
            )
        label = POLARIZATION_LABELS.get(name, rf"$h_{{\mathrm{{{name}}}}}$")
        plot_timeseries(h, sample_rate, times, ax=ax, labels=[label], t0=t0)
    return ax
