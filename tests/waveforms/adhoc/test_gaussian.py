import lalsimulation
import numpy as np
import pytest
import torch

from ml4gw.waveforms import Gaussian


@pytest.fixture(params=[2048, 4096])
def sample_rate(request):
    return request.param


@pytest.fixture(params=[1.0, 2.0, 4.0])
def duration(request):
    return request.param


@pytest.fixture(params=[0.001, 0.004, 0.01, 0.05])
def width(request):
    return request.param


@pytest.fixture(params=[1e-23, 1e-21, 1e-19])
def hrss(request):
    return request.param


def test_gaussian_matches_lal(sample_rate, duration, width, hrss):
    # lal generates 21 widths of data and tapers its edges, while we
    # taper the outer quarter of our window on each side, so only
    # compare when lal's buffer fits inside our untapered middle half
    if 21 * width > duration / 2:
        pytest.skip("lal buffer extends into our Tukey taper")

    # lalsimulation's Gaussian is entirely in the plus polarization,
    # which is our default of polarization = 0
    gaussian = Gaussian(sample_rate, duration)
    cross, plus = gaussian(
        hrss=torch.tensor([hrss], dtype=torch.float64),
        duration=torch.tensor([width], dtype=torch.float64),
    )
    cross, plus = cross[0].numpy(), plus[0].numpy()

    hplus, hcross = lalsimulation.SimBurstGaussian(
        width, hrss, 1 / sample_rate
    )
    hplus = hplus.data.data
    hcross = hcross.data.data

    # lal's (odd-length) series peaks at its middle sample,
    # ours at sample length // 2, i.e. t = 0
    n = len(hplus)
    start = len(plus) // 2 - n // 2
    plus, cross = plus[start : start + n], cross[start : start + n]

    atol = hrss * 1e-6
    assert np.allclose(plus, hplus, rtol=1e-6, atol=atol)
    assert np.allclose(cross, hcross, atol=atol)


@pytest.mark.parametrize(
    "polarization", [0.0, 0.4, np.pi / 4, np.pi / 2, 2.5, -1.0]
)
def test_gaussian_polarizations(polarization):
    sample_rate, duration, width, hrss = 4096, 2.0, 0.01, 1e-21
    gaussian = Gaussian(sample_rate, duration)
    cross, plus = gaussian(
        hrss=torch.tensor([hrss], dtype=torch.float64),
        duration=torch.tensor([width], dtype=torch.float64),
        polarization=torch.tensor([polarization], dtype=torch.float64),
    )
    cross, plus = cross[0].numpy(), plus[0].numpy()

    # total hrss is conserved for any polarization
    total = np.sqrt(np.sum(plus**2 + cross**2) / sample_rate)
    assert np.isclose(total, hrss, rtol=1e-6)

    # each polarization gets the expected share of hrss
    expected_plus = hrss * np.cos(polarization)
    expected_cross = hrss * np.sin(polarization)

    def signed_rss(x):
        peak = x[len(x) // 2]
        return np.sign(peak) * np.sqrt(np.sum(x**2) / sample_rate)

    assert np.isclose(signed_rss(plus), expected_plus, atol=1e-6 * hrss)
    assert np.isclose(signed_rss(cross), expected_cross, atol=1e-6 * hrss)

    # the envelope peaks at the middle sample, t = 0
    assert np.argmax(np.abs(plus) + np.abs(cross)) == len(plus) // 2


def test_gaussian_batch_and_dtype():
    gaussian = Gaussian(2048, 1.0)
    batch = 8
    kwargs = {
        "hrss": torch.full((batch,), 1e-21),
        "duration": torch.full((batch,), 0.01),
        "polarization": torch.rand(batch) * np.pi,
    }
    cross, plus = gaussian(**kwargs)
    assert cross.shape == plus.shape == (batch, 2048)
    assert cross.dtype == plus.dtype == torch.float32
