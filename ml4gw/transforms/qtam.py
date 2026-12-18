"""
Invertible Q-transform based on the Q-Transform Amplitude Modulation
(QTAM) of L. Asprea, https://github.com/dottormale/Qtransform_torch
(GPL-3.0). The tiling and normalization conventions follow GWpy's
Q-transform (see ``ml4gw.transforms.qtransform``), but here each row
of tiles is a set of complex coefficients that, taken together, can be
inverted back into the original time series.

Each frequency row is computed by windowing the one-sided spectrum of
the input around an integer FFT bin, shifting that band down to
baseband, and taking an inverse FFT of an arbitrary length
``num_time``. As long as ``num_time`` is at least as large as each
window's support, no information is lost and the original time series
can be recovered exactly (up to frequencies not covered by any window)
via a weighted least-squares combination of all rows.
"""

import math
import warnings

import torch
import torch.nn.functional as F
from jaxtyping import Complex, Float, Int
from torch import Tensor

from .qtransform import get_qs

WINDOWS = ("bisquare", "hann", "tukey", "planck-taper", "kaiser")


def _bisquare(n: int) -> Tensor:
    x = torch.linspace(-1, 1, n, dtype=torch.float64)
    return (1 - x**2) ** 2


def _tukey(n: int, alpha: float) -> Tensor:
    window = torch.ones(n, dtype=torch.float64)
    ramp = int(alpha * n / 2)
    if ramp > 0:
        w = torch.linspace(0, 1, ramp, dtype=torch.float64)
        cosine = 0.5 * (1 + torch.cos(math.pi * (w - 1)))
        window[:ramp] = cosine
        window[-ramp:] = cosine.flip(0)
    return window


def _planck_taper(n: int, epsilon: float) -> Tensor:
    y = torch.linspace(0, 1, n, dtype=torch.float64)
    window = torch.ones(n, dtype=torch.float64)

    def taper(t):
        z = epsilon / t + epsilon / (t - epsilon)
        return 1 / (torch.exp(z) + 1)

    rise = (y > 0) & (y < epsilon)
    window[rise] = taper(y[rise])
    fall = (y > 1 - epsilon) & (y < 1)
    window[fall] = taper(1 - y[fall])
    window[0] = window[-1] = 0
    return window


def make_window(
    window: str | Tensor,
    size: int,
    tau: float = 0.5,
    beta: float = 8.6,
) -> Float[Tensor, " size"]:
    """
    Build a frequency-domain window of length ``size``.

    Args:
        window:
            One of ``"bisquare"``, ``"hann"``, ``"tukey"``,
            ``"planck-taper"``, ``"kaiser"``, or a 1D tensor
            giving a custom window shape, which will be linearly
            interpolated to ``size`` samples.
        size:
            Number of samples in the window
        tau:
            Taper fraction for the ``"tukey"`` and ``"planck-taper"``
            windows
        beta:
            Shape parameter for the ``"kaiser"`` window

    Returns:
        The window as a float64 tensor
    """
    if isinstance(window, Tensor):
        w = window.flatten().to(torch.float64)
        if w.shape[0] != size:
            w = F.interpolate(
                w[None, None], size=size, mode="linear", align_corners=False
            )[0, 0]
        return w

    name = window.lower()
    if name == "bisquare":
        return _bisquare(size)
    if name == "hann":
        return torch.hann_window(size, periodic=False, dtype=torch.float64)
    if name == "tukey":
        return _tukey(size, tau)
    if name == "planck-taper":
        return _planck_taper(size, tau)
    if name == "kaiser":
        return torch.kaiser_window(
            size, periodic=False, beta=beta, dtype=torch.float64
        )
    raise ValueError(
        f"Unknown window {window!r}; expected one of {WINDOWS} or a tensor"
    )


def get_center_frange(
    q: float,
    duration: float,
    sample_rate: float,
    frange: list[float],
) -> tuple[float, float]:
    """
    Range of tile center frequencies for a given analysis band.
    A lower limit of 0 is replaced with ``q' / duration``, the
    lowest frequency whose window spans more than one FFT bin.
    An infinite upper limit is replaced with the highest center
    frequency whose window's upper edge does not exceed Nyquist.
    Here ``q' = q / sqrt(11)``.
    """
    qprime = q / 11**0.5
    fmin, fmax = frange
    if fmin <= 0:
        fmin = qprime / duration
    if math.isinf(fmax):
        fmax = (sample_rate / 2) / (1 + 1 / (2 * qprime))
    return fmin, fmax


def get_geometric_freqs(
    q: float,
    fmin: float,
    fmax: float,
    num_freq: int | None = None,
) -> Float[Tensor, " nfreq"]:
    """
    Geometrically spaced tile center frequencies spanning
    ``[fmin, fmax]``. If ``num_freq`` is not given, the grid uses
    ``ceil(q * ln 2)`` frequencies per octave. That is the minimum
    density at which neighboring windows, each with bandwidth of
    roughly ``f / q``, overlap.
    """
    if num_freq is not None:
        freqs = torch.logspace(
            math.log10(fmin), math.log10(fmax), num_freq, dtype=torch.float64
        )
    else:
        per_octave = max(1, math.ceil(q * math.log(2)))
        nfreq = max(1, math.ceil(per_octave * math.log2(fmax / fmin)))
        exponents = torch.arange(nfreq + 1, dtype=torch.float64) / per_octave
        freqs = fmin * 2**exponents
        freqs[-1] = fmax
    return torch.unique(freqs)


def _centered_index(n: int, m: int) -> Int[Tensor, " m"]:
    """
    Indices that crop (``m < n``) or zero-pad (``m > n``) a length
    ``n`` FFT about zero frequency to length ``m``, keeping FFT
    ordering. Padded positions are marked with -1.
    """
    shifted = torch.fft.fftshift(torch.arange(n) + 1)
    if m >= n:
        left = (m - n) // 2
        shifted = F.pad(shifted, (left, m - n - left))
    else:
        start = (n - m) // 2
        shifted = shifted[start : start + m]
    return torch.fft.ifftshift(shifted) - 1


class SingleQTAM(torch.nn.Module):
    """
    Compute an invertible Q-transform, using the QTAM approach, for a
    single Q value on a batch of multi-channel time series.

    The output is complex-valued with shape ``(..., num_freq, num_time)``:
    one row per tile center frequency, given by the ``freqs`` attribute.
    Use ``.abs() ** 2`` for the energy spectrogram, or pass the complex
    output to ``inverse`` to recover the time series.

    Args:
        duration:
            Length of the time series data in seconds
        sample_rate:
            Sample rate of the data in Hz
        q:
            The Q value to use for the transform
        frange:
            The lower and upper limits of the analysis band in Hz.
            Every window is restricted to this band, except that the
            lowest window is extended to DC if ``extend_to_dc`` is
            ``True``. A lower limit of 0 and an upper limit of
            ``inf`` (the defaults) cover the full spectrum, with
            tile centers chosen by ``get_center_frange``.
        num_freq:
            Number of geometrically spaced tile frequencies. If
            ``None``, the smallest number which guarantees overlap
            between neighboring windows is used.
        window:
            The window shape used for each tile. See ``make_window``.
        tau:
            Taper fraction for the ``"tukey"`` and ``"planck-taper"``
            windows
        beta:
            Shape parameter for the ``"kaiser"`` window
        max_window_size:
            Optional cap on the number of FFT bins in each window. By
            default each window has ``2 * floor(f * duration / q') + 1``
            bins, where ``q' = q / sqrt(11)``, so capping the size
            limits the required ``num_time`` for lossless output at the
            cost of a non-constant Q at high frequencies. Pass
            ``"auto"`` to use the smallest cap that keeps neighboring
            windows overlapping and lets the highest window reach the
            top of the analysis band.
        extend_to_dc:
            If ``True``, extend the lowest window down to 0 Hz so that
            low frequencies are not lost on inversion
    """

    def __init__(
        self,
        duration: float,
        sample_rate: float,
        q: float = 12,
        frange: list[float] | None = None,
        num_freq: int | None = None,
        window: str | Tensor = "bisquare",
        tau: float = 0.5,
        beta: float = 8.6,
        max_window_size: int | str | None = None,
        extend_to_dc: bool = True,
    ) -> None:
        super().__init__()
        self.q = q
        self.qprime = q / 11**0.5
        self.duration = duration
        self.sample_rate = sample_rate
        self.num_samples = int(duration * sample_rate)
        self.num_fbins = self.num_samples // 2 + 1
        nyquist = sample_rate / 2

        frange = list(frange) if frange is not None else [0, math.inf]
        if len(frange) != 2:
            raise ValueError("frange must contain exactly two values")
        center_frange = get_center_frange(q, duration, sample_rate, frange)
        if math.isinf(frange[1]):
            frange[1] = nyquist
        if not 0 <= frange[0] < frange[1] <= nyquist:
            raise ValueError(
                f"frange must satisfy 0 <= fmin < fmax <= {nyquist}, "
                f"got {frange}"
            )
        if center_frange[1] <= center_frange[0]:
            raise ValueError(
                f"Q value {q} is too large for duration {duration} s and "
                f"sample rate {sample_rate} Hz: the lowest tile frequency "
                f"{center_frange[0]:.3f} Hz exceeds the highest "
                f"{center_frange[1]:.3f} Hz"
            )
        self.frange = frange
        self.extend_to_dc = extend_to_dc

        freqs = get_geometric_freqs(q, *center_frange, num_freq)
        shifts = (freqs * duration).long()
        sizes = 2 * (freqs / self.qprime * duration).long() + 1
        cap = self._get_max_window_size(max_window_size, shifts)
        if cap is not None:
            sizes = sizes.clamp(max=cap)
        self.max_window_size = cap

        self.register_buffer("freqs", freqs)
        self.register_buffer("shifts", shifts)
        windows = self._build_windows(shifts, sizes, window, tau, beta)
        self.register_buffer("windows", windows.to(torch.get_default_dtype()))
        self._check_coverage()

    def _get_max_window_size(self, max_window_size, shifts):
        if max_window_size is None:
            return None
        if isinstance(max_window_size, str):
            if max_window_size.lower() != "auto":
                raise ValueError(
                    "max_window_size must be None, an integer, or 'auto'"
                )
            return self._min_window_size(shifts)

        max_window_size = int(max_window_size)
        minimum = self._min_window_size(shifts)
        if max_window_size < minimum:
            warnings.warn(
                f"max_window_size={max_window_size} is smaller than "
                f"{minimum}, the minimum size which guarantees that "
                "the windows cover the whole analysis band. Some "
                "frequencies may not be recoverable on inversion.",
                stacklevel=3,
            )
        return max_window_size

    def _min_window_size(self, shifts) -> int:
        """
        Smallest odd window size for which neighboring windows share
        at least one bin away from their endpoints, where tapered
        windows are zero, and for which the last window reaches the
        top of the analysis band
        """
        hi_band = min(int(self.frange[1] * self.duration), self.num_fbins - 1)
        minimum = 2 * (hi_band - shifts[-1].item() + 1) + 1
        if len(shifts) > 1:
            minimum = max(minimum, torch.diff(shifts).max().item() + 2)
        return minimum + 1 - minimum % 2

    def _build_windows(self, shifts, sizes, window, tau, beta):
        num_freq, nbins = len(shifts), self.num_fbins
        lo_band = int(self.frange[0] * self.duration)
        hi_band = min(int(self.frange[1] * self.duration), nbins - 1)

        windows = torch.zeros((num_freq, nbins), dtype=torch.float64)
        for k, (shift, size) in enumerate(
            zip(shifts.tolist(), sizes.tolist(), strict=True)
        ):
            w = make_window(window, size, tau, beta)
            start = shift - size // 2
            lo = 0 if (k == 0 and self.extend_to_dc) else lo_band
            dst_start = max(lo, start)
            dst_end = min(hi_band, start + size - 1)
            if dst_start <= dst_end:
                windows[k, dst_start : dst_end + 1] = w[
                    dst_start - start : dst_end - start + 1
                ]

        if self.extend_to_dc:
            # Hold the lowest window at its first nonzero
            # value all the way down to DC
            nonzero = windows[0].nonzero()
            if len(nonzero):
                first = nonzero[0, 0].item()
                windows[0, :first] = windows[0, first]

        # Normalize each window to unit energy per unit time
        energy = windows.square().sum(dim=-1, keepdim=True) / self.duration
        return torch.where(energy > 0, windows / energy.sqrt(), windows)

    def _check_coverage(self) -> None:
        """
        Warn about FFT bins in the analysis band where every window is
        zero. Those frequencies cannot be recovered on inversion.
        """
        lo = (
            0
            if self.extend_to_dc
            else math.ceil(self.frange[0] * self.duration)
        )
        hi = min(
            math.floor(self.frange[1] * self.duration), self.num_fbins - 1
        )
        weight = self.windows.square().sum(dim=0)[lo : hi + 1]
        missing = (weight <= 0).nonzero()[:, 0] + lo
        if len(missing):
            warnings.warn(
                f"{len(missing)} frequency bins in the analysis band are not "
                "covered by any window, the first at "
                f"{missing[0].item() / self.duration:.3f} Hz, and cannot be "
                "recovered on inversion. Increase num_freq or "
                "max_window_size.",
                stacklevel=3,
            )

    def _tile_indices(self, num_time: int):
        """
        For each row, the one-sided FFT bin feeding each of the
        ``num_time`` baseband frequency bins, the corresponding window
        values, and which of those bins are zero padding.
        """
        base = _centered_index(self.num_fbins, num_time).to(self.shifts.device)
        valid = base >= 0
        idx = (base.clamp(min=0) + self.shifts[:, None]) % self.num_fbins
        weights = self.windows.gather(1, idx) * valid
        return idx, valid, weights

    def _weight(self, idx, valid, weights) -> Float[Tensor, " nbins"]:
        """
        Sum of squared window values kept at each one-sided FFT bin
        """
        return weights.new_zeros(self.num_fbins).index_add(
            0, idx[:, valid].flatten(), weights[:, valid].square().flatten()
        )

    def _phasor(self, num_time: int, dtype: torch.dtype) -> Tensor:
        """
        exp(2 pi i * shift * n / num_time) for each row. The phase is
        reduced modulo ``num_time`` in integers for float32 stability.
        """
        n = torch.arange(num_time, device=self.shifts.device)
        m = (self.shifts[:, None] % num_time) * n % num_time
        phase = (2 * math.pi / num_time) * m.to(dtype)
        return torch.polar(torch.ones_like(phase), phase)

    def forward(
        self,
        X: Float[Tensor, "... time"],
        num_time: int | None = None,
        demodulate: bool = True,
    ) -> Complex[Tensor, "... nfreq num_time"]:
        """
        Compute the complex Q-transform coefficients.

        Args:
            X:
                Time series with ``duration * sample_rate`` samples
                along the last dimension. Any leading dimensions, e.g.
                ``(B, C)``, are preserved.
            num_time:
                Number of time bins in each row. Defaults to
                ``duration * sample_rate // 2 + 1``. If it is smaller
                than a window's support, the outer part of that window's
                band is dropped and inversion will be lossy at those
                frequencies.
            demodulate:
                If ``True``, return each row at baseband, i.e. its
                complex envelope. If ``False``, shift each row back to
                its center frequency, which changes only the phase.

        Returns:
            Complex tensor of shape ``(..., num_freq, num_time)``
        """
        if X.shape[-1] != self.num_samples:
            raise ValueError(
                f"Expected {self.num_samples} samples along the last "
                f"dimension, got {X.shape[-1]}"
            )
        num_time = num_time or self.num_fbins
        idx, valid, weights = self._tile_indices(num_time)
        if num_time < self.num_fbins:
            covered = self.windows.square().sum(dim=0) > 0
            kept = self._weight(idx, valid, weights) > 0
            lost = (covered & ~kept).sum().item()
            if lost:
                warnings.warn(
                    f"num_time={num_time} is too small to retain every "
                    f"window's full band: {lost} frequency bins are not "
                    "kept by any row and cannot be recovered on inversion",
                    stacklevel=2,
                )

        fseries = torch.fft.rfft(X, norm="ortho")
        coeffs = fseries[..., idx] * weights
        scale = (num_time / self.num_fbins * self.sample_rate) ** 0.5
        Z = torch.fft.ifft(coeffs, norm="ortho") * scale
        if not demodulate:
            Z = Z * self._phasor(num_time, Z.real.dtype)
        return Z

    def inverse(
        self,
        Z: Complex[Tensor, "... nfreq num_time"],
        demodulated: bool = True,
    ) -> Float[Tensor, "... time"]:
        """
        Reconstruct the time series from complex Q-transform
        coefficients, as returned by ``forward``. The coefficients may
        have been modified, e.g. by masking tiles to denoise the data.
        The spectrum at each frequency is a least-squares combination
        of every row whose window covers that frequency.

        Args:
            Z:
                Complex tensor of shape ``(..., num_freq, num_time)``
            demodulated:
                Whether ``Z`` was computed with ``demodulate=True``

        Returns:
            Time series of shape ``(..., duration * sample_rate)``
        """
        num_freq, num_time = Z.shape[-2:]
        if num_freq != len(self.freqs):
            raise ValueError(
                f"Expected {len(self.freqs)} frequency rows, got {num_freq}"
            )
        if not demodulated:
            Z = Z * self._phasor(num_time, Z.real.dtype).conj()

        idx, valid, weights = self._tile_indices(num_time)
        scale = (self.num_fbins / num_time / self.sample_rate) ** 0.5
        coeffs = torch.fft.fft(Z, norm="ortho") * scale

        denominator = self._weight(idx, valid, weights)
        numerator = (coeffs[..., valid] * weights[:, valid]).flatten(-2)
        out = numerator.new_zeros((*Z.shape[:-2], self.num_fbins))
        numerator = out.index_add(-1, idx[:, valid].flatten(), numerator)
        covered = denominator > 0
        fseries = torch.where(
            covered, numerator / torch.where(covered, denominator, 1), 0
        )
        return torch.fft.irfft(fseries, n=self.num_samples, norm="ortho")

    def get_max_energy(
        self,
        Z: Complex[Tensor, "... nfreq num_time"],
        fsearch_range: list[float] | None = None,
    ) -> Tensor:
        """
        Maximum tile energy in ``Z``, optionally restricted to the rows
        whose frequency lies within ``fsearch_range``
        """
        energy = Z.real**2 + Z.imag**2
        if fsearch_range is not None:
            rows = (self.freqs >= fsearch_range[0]) & (
                self.freqs <= fsearch_range[1]
            )
            if not rows.any():
                raise ValueError(
                    f"No tile frequencies lie within {fsearch_range}"
                )
            energy = energy[..., rows, :]
        return energy.max()


class QTAMScan(torch.nn.Module):
    """
    Compute ``SingleQTAM`` transforms for a range of Q values and
    return the one containing the highest-energy tile.

    Args:
        duration:
            Length of the time series data in seconds
        sample_rate:
            Sample rate of the data in Hz
        qrange:
            The lower and upper values of Q to consider. The values
            actually used are log-spaced according to ``mismatch``,
            as in ``ml4gw.transforms.QScan``.
        frange:
            The analysis band passed to each ``SingleQTAM``
        mismatch:
            The maximum fractional mismatch between neighboring Q planes
        **kwargs:
            Additional arguments passed to each ``SingleQTAM``
    """

    def __init__(
        self,
        duration: float,
        sample_rate: float,
        qrange: list[float] | None = None,
        frange: list[float] | None = None,
        mismatch: float = 0.2,
        **kwargs,
    ) -> None:
        super().__init__()
        frange = list(frange) if frange is not None else [0, math.inf]
        qs = get_qs(qrange or [4, 64], mismatch)
        self.qs = []
        for q in qs:
            fmin, fmax = get_center_frange(q, duration, sample_rate, frange)
            if fmax > fmin:
                self.qs.append(q)
        if len(self.qs) < len(qs):
            warnings.warn(
                f"{len(qs) - len(self.qs)} Q values are too large for "
                f"duration {duration} s and sample rate {sample_rate} Hz "
                "and will be skipped",
                stacklevel=2,
            )
        if not self.qs:
            raise ValueError("No Q values in qrange are usable")

        self.transforms = torch.nn.ModuleList(
            [
                SingleQTAM(duration, sample_rate, q=q, frange=frange, **kwargs)
                for q in self.qs
            ]
        )

    def forward(
        self,
        X: Float[Tensor, "... time"],
        fsearch_range: list[float] | None = None,
        num_time: int | None = None,
        demodulate: bool = True,
    ) -> tuple[Complex[Tensor, "... nfreq num_time"], int]:
        """
        Compute the transform for every Q value and return the one
        with the highest-energy tile, searched across the whole batch.

        Args:
            X:
                Time series with ``duration * sample_rate`` samples
                along the last dimension
            fsearch_range:
                The lower and upper frequency values within which to
                search for the maximum energy
            num_time:
                Number of time bins in each row. See
                ``SingleQTAM.forward``.
            demodulate:
                See ``SingleQTAM.forward``

        Returns:
            The complex coefficients for the selected Q value, and the
            index of that Q value in ``qs`` and ``transforms``. Use
            ``inverse`` with that index to reconstruct the data.
        """
        outputs = [t(X, num_time, demodulate) for t in self.transforms]
        energies = torch.stack(
            [
                t.get_max_energy(Z, fsearch_range)
                for t, Z in zip(self.transforms, outputs, strict=True)
            ]
        )
        idx = int(energies.argmax())
        return outputs[idx], idx

    def inverse(
        self,
        Z: Complex[Tensor, "... nfreq num_time"],
        idx: int,
        demodulated: bool = True,
    ) -> Float[Tensor, "... time"]:
        """
        Invert coefficients produced by the Q plane at index ``idx``
        """
        return self.transforms[idx].inverse(Z, demodulated)
