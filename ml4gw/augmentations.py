"""
This module contains transformations that may be useful
for augmenting timeseries data during training
"""

import torch
from jaxtyping import Float
from torch import Tensor


class SignalInverter(torch.nn.Module):
    """
    Takes a tensor of timeseries of arbitrary dimension
    and randomly inverts i.e. :math:`h(t) \\rightarrow -h(t)`
    each timeseries with probability ``prob``.

    Args:
        prob:
            Probability that a timeseries is inverted
    """

    def __init__(self, prob: float = 0.5):
        super().__init__()
        self.prob = prob

    def forward(
        self, X: Float[Tensor, "*batch time"]
    ) -> Float[Tensor, "*batch time"]:
        mask = torch.rand(size=X.shape[:-1]) < self.prob
        X[mask] *= -1
        return X


class SignalReverser(torch.nn.Module):
    """
    Takes a tensor of timeseries of arbitrary dimension
    and randomly reverses i.e., :math:`h(t) \\rightarrow h(-t)`.
    each timeseries with probability ``prob``.

    Args:
        prob:
            Probability that a kernel is reversed
    """

    def __init__(self, prob: float = 0.5):
        super().__init__()
        self.prob = prob

    def forward(
        self, X: Float[Tensor, "*batch time"]
    ) -> Float[Tensor, "*batch time"]:
        mask = torch.rand(size=X.shape[:-1]) < self.prob
        X[mask] = X[mask].flip(-1)
        return X


class TimeTranslator(torch.nn.Module):
    """
    Randomly shifts each batch element of a set of time-domain
    waveforms by up to ``jitter`` seconds in either direction.
    All channels of a batch element are shifted by the same amount,
    and samples shifted in from outside the window are zero.

    Args:
        jitter:
            The maximum magnitude of the shift in seconds. Each
            batch element is shifted by an amount sampled uniformly
            from ``[-jitter, jitter]``
        sample_rate:
            The rate at which the waveforms are sampled in Hz
    """

    def __init__(self, jitter: float, sample_rate: float):
        super().__init__()
        self.jitter = jitter
        self.sample_rate = sample_rate
        self.pad = int(self.jitter * self.sample_rate)

    def forward(
        self, waveforms: Float[Tensor, "batch channel time"]
    ) -> Float[Tensor, "batch channel time"]:
        shifts = torch.rand(waveforms.size(0), device=waveforms.device)
        shifts = 2 * self.jitter * shifts - self.jitter
        shifts = (shifts * self.sample_rate).long()

        indices = torch.arange(waveforms.size(-1), device=waveforms.device)
        indices = indices.view(1, 1, -1).expand(*waveforms.shape)
        indices = indices + self.pad + shifts.view(-1, 1, 1)

        waveforms = torch.nn.functional.pad(
            waveforms, (self.pad, self.pad), mode="constant", value=0
        )
        return waveforms.gather(2, indices)


class TimeAndPhaseShifter(torch.nn.Module):
    r"""
    Randomly shifts frequency-domain waveforms in time and phase,
    computing

    .. math::
        h(f) \rightarrow \exp(2 \pi i f t_c) \exp(2 i \phi_c) h(f)

    with :math:`t_c` sampled uniformly from ``[0, time_jitter]``
    and :math:`\phi_c` uniformly from ``[0, 2 pi]``.

    Args:
        time_jitter:
            The maximum time shift in seconds
    """

    def __init__(self, time_jitter: float = 1.0):
        super().__init__()
        self.time_jitter = time_jitter

    def forward(
        self,
        waveforms: Float[Tensor, "batch polarization frequency"],
        frequency: Float[Tensor, " frequency"],
    ) -> Float[Tensor, "batch polarization frequency"]:
        """
        Args:
            waveforms:
                Complex frequency-domain waveforms
            frequency:
                The frequencies at which ``waveforms`` are evaluated,
                on the same device as ``waveforms``
        """
        if waveforms.shape[-1] != frequency.shape[-1]:
            raise RuntimeError(
                "The dimension of h(f) array must match number of frequencies"
            )
        batch_size = waveforms.shape[0]
        time_shifts = self.time_jitter * torch.rand(
            batch_size, device=waveforms.device
        )
        phase_angle = (
            2 * torch.pi * torch.rand(batch_size, device=waveforms.device)
        )
        phase_shift = torch.exp(
            1j * 2 * torch.pi * torch.outer(time_shifts, frequency)
            + 1j * 2 * phase_angle[:, None]
        )
        # the same shift is applied to every polarization
        return waveforms * phase_shift[:, None, :]
