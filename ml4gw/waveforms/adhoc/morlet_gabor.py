import torch

from ml4gw.types import BatchTensor


class MorletGabor(torch.nn.Module):
    """
    Callable class for generating Morlet-Gabor wavelet waveforms,
    matching the frequency-domain implementation in HyperWave
    (`hyperwave.detectors.waveforms.wavelets.morlet_gabor_fd`).

    The wavelet is evaluated analytically in the frequency domain
    (continuous-FT convention)

        tau    = Q / (2 pi f0)
        Psi(f) = (A tau sqrt(pi) / 2) e^{-2i pi f t0}
                 [ e^{+i phi0} e^{-pi^2 tau^2 (f-f0)^2}
                 + e^{-i phi0} e^{-pi^2 tau^2 (f+f0)^2} ]

    with the elliptical polarisation model

        h_plus  = Psi
        h_cross = epsilon * 1j * Psi

    and transformed to the time domain with HyperWave's `infft`
    normalisation (`irfft(...) * sample_rate`), so that in the time
    domain `h_plus ~ A exp(-(t-t0)^2 / tau^2) cos(2 pi f0 (t-t0) + phi0)`.

    Here `t0` is passed to `forward` as `shifts`. Unlike HyperWave,
    where `t0` is measured from the start of the segment, it is the
    offset from the center of the time window.

    Args:
        sample_rate: Sample rate of waveform
        duration: Duration of waveform
    """

    def __init__(self, sample_rate: float, duration: float):
        super().__init__()
        self.sample_rate = sample_rate
        self.duration = duration
        self.N = int(round(duration * sample_rate))
        frequencies = torch.fft.rfftfreq(
            self.N, 1.0 / sample_rate, dtype=torch.float64
        )
        self.register_buffer("frequencies", frequencies)

    def frequency_domain(
        self,
        quality: BatchTensor,
        frequency: BatchTensor,
        amplitude: BatchTensor,
        phase: BatchTensor,
        shifts: BatchTensor,
        ellipticity: BatchTensor,
    ):
        """
        Frequency-domain plus and cross polarizations on the rfft grid,
        in the continuous-FT convention. See `forward` for arguments.

        Returns:
            Complex tensors of cross and plus polarizations
        """
        # compute in float64 to avoid precision loss in the
        # e^{-2i pi f t0} phase factor
        quality = quality.view(-1, 1).double()
        frequency = frequency.view(-1, 1).double()
        amplitude = amplitude.view(-1, 1).double()
        phase = phase.view(-1, 1).double()
        # convert offset from the window center to time from the start
        shifts = shifts.view(-1, 1).double() + self.duration / 2
        ellipticity = ellipticity.view(-1, 1).double()

        pi = torch.pi
        # frequency grid the spectrum is evaluated on, as opposed to
        # `frequency`, which is the per-waveform central frequency
        f = self.frequencies

        tau = quality / (2.0 * pi * frequency)
        prefactor = amplitude * tau * pi**0.5 / 2.0
        lobe_minus = torch.exp(-(pi**2) * tau**2 * (f - frequency) ** 2)
        lobe_plus = torch.exp(-(pi**2) * tau**2 * (f + frequency) ** 2)
        time_shift = torch.exp(-2j * pi * f * shifts)

        plus = (
            prefactor
            * time_shift
            * (
                torch.exp(1j * phase) * lobe_minus
                + torch.exp(-1j * phase) * lobe_plus
            )
        )
        cross = ellipticity * 1j * plus
        return cross, plus

    def forward(
        self,
        quality: BatchTensor,
        frequency: BatchTensor,
        amplitude: BatchTensor,
        phase: BatchTensor,
        shifts: BatchTensor,
        ellipticity: BatchTensor,
    ):
        """
        Generate time-domain Morlet-Gabor wavelets.

        Args:
            quality:
                Quality factor of the wavelet; sets the envelope
                width `tau = quality / (2 pi frequency)`
            frequency:
                Central frequency of the wavelet in Hz
            amplitude:
                Peak strain amplitude `A` of the plus polarization
            phase:
                Phase `phi0` of the wavelet at its center, in rad
            shifts:
                Central time `t0` of the wavelet in seconds,
                measured from the center of the time window.
                Positive values move the wavelet later in time.
            ellipticity:
                Ellipticity `epsilon` of the signal in [-1, 1].
                Sets `h_cross = epsilon * 1j * h_plus` in the
                frequency domain, i.e. a cross polarization 90
                degrees out of phase with the plus polarization.
                `0` is linearly polarized, `+/-1` circularly
                polarized.
        Returns:
            Tensors of cross and plus polarizations, each of
            shape `(batch, int(round(sample_rate * duration)))`
            and with the dtype of `frequency`
        """
        dtype = frequency.dtype
        cross, plus = self.frequency_domain(
            quality, frequency, amplitude, phase, shifts, ellipticity
        )
        cross = torch.fft.irfft(cross, n=self.N) * self.sample_rate
        plus = torch.fft.irfft(plus, n=self.N) * self.sample_rate
        return cross.to(dtype), plus.to(dtype)


def morlet_gabor_hrss(
    amplitude: BatchTensor,
    quality: BatchTensor,
    frequency: BatchTensor,
    phase: BatchTensor,
    ellipticity: BatchTensor,
) -> BatchTensor:
    """
    Analytic hrss of a `MorletGabor` wavelet, from Parseval's
    theorem applied to its frequency-domain form:

        hrss^2 = (1 + ellipticity^2) amplitude^2 tau sqrt(pi / 2) / 2
                 * (1 + exp(-quality^2 / 2) cos(2 phase))

    with `tau = quality / (2 pi frequency)`. This neglects truncation
    of the wavelet by the finite time window. Unlike sine-Gaussians,
    the wavelet's amplitude is not its hrss, so wavelets with equal
    amplitude can carry very different energy. Inputs broadcast
    against each other. Wavelets with zero quality and frequency,
    e.g. padding, give an hrss of zero rather than nan
    """
    tau = quality / (2 * torch.pi * frequency)
    interference = 1 + torch.exp(-(quality**2) / 2) * torch.cos(2 * phase)
    hrss_sq = (
        (1 + ellipticity**2) * tau * (torch.pi / 2) ** 0.5 / 2 * interference
    )
    hrss = amplitude * hrss_sq.sqrt()
    return torch.nan_to_num(hrss, nan=0.0)
