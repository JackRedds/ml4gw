import math

import torch

from ml4gw.types import BatchTensor

from .waveform_helper import tukey_window


class Gaussian(torch.nn.Module):
    """
    Callable class for generating Gaussian burst waveforms, i.e. a
    Gaussian envelope with no carrier,

    .. math::
        h(t) = h_0 \\exp\\left(-\\frac{t^2}{2\\tau^2}\\right),
        \\qquad h_0 = \\frac{h_{\\rm rss}}{\\sqrt{\\sqrt{\\pi}\\,\\tau}}

    centered on the middle sample of the time window, and split
    between the two polarizations by the angle :math:`\\psi`,

    .. math::
        h_+ = h(t)\\cos\\psi, \\qquad h_\\times = h(t)\\sin\\psi

    so that :math:`\\int (h_+^2 + h_\\times^2)\\,dt = h_{\\rm rss}^2`
    for any :math:`\\psi`. With ``polarization = 0`` (the default)
    this matches ``lalsimulation.SimBurstGaussian``, where all of
    the signal is in the plus polarization.

    Because the waveform has no carrier phase, ``h_plus`` and
    ``h_cross`` are always proportional to each other, so the
    signal is linearly polarized. Rotating between them is
    therefore degenerate with the polarization angle applied when
    projecting onto a detector: :math:`\\psi` here is equivalent
    to shifting the projection angle by :math:`\\psi / 2` (with a
    sign set by the projection convention).

    A final Tukey window (``alpha = 0.5``) is applied over the
    whole time window to taper its edges, so ``duration`` (the
    Gaussian width) should be much shorter than the window.

    Args:
        sample_rate: Sample rate of waveform in Hz
        duration: Duration of the time window in seconds
    """

    def __init__(self, sample_rate: float, duration: float):
        super().__init__()
        self.sample_rate = sample_rate
        self.duration = duration

        num = int(duration * sample_rate)
        self.length = num
        times = torch.arange(num, dtype=torch.float64) / sample_rate
        times -= duration / 2.0
        self.register_buffer("times", times)

    def forward(
        self,
        hrss: BatchTensor,
        duration: BatchTensor,
        polarization: BatchTensor | None = None,
    ):
        """
        Generate Gaussian burst waveforms.

        Args:
            hrss:
                Root-sum-squared strain of the waveform,
                summed over both polarizations
            duration:
                Width :math:`\\tau` of the Gaussian envelope
                in seconds
            polarization:
                Angle :math:`\\psi` in radians splitting ``hrss``
                between the plus (``cos``) and cross (``sin``)
                polarizations. Defaults to ``0``, i.e. all of the
                signal in the plus polarization.

        Returns:
            Tensors of cross and plus polarizations, each of
            shape ``(batch, sample_rate * duration)``
        """
        dtype = hrss.dtype
        device = hrss.device

        hrss = hrss.view(-1, 1)
        duration = duration.view(-1, 1)
        if polarization is None:
            polarization = torch.zeros_like(hrss)
        psi = polarization.view(-1, 1)

        # unit-hrss Gaussian envelope
        norm = torch.sqrt(math.sqrt(math.pi) * duration)
        t = self.times.to(device=device, dtype=dtype)
        envelope = torch.exp(-0.5 * (t / duration) ** 2) / norm

        window = tukey_window(self.length, 0.5, device=device, dtype=dtype)
        envelope = hrss * envelope * window

        plus = envelope * torch.cos(psi)
        cross = envelope * torch.sin(psi)
        return cross, plus
