import numpy as np
import pytest
import torch

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml4gw.plotting import plot_asd, plot_psd  # noqa: E402
from ml4gw.transforms import SpectralDensity  # noqa: E402

SAMPLE_RATE = 256


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def psd():
    """PSD of (2, 3) channels of noise, with a 60 Hz line in channel 1"""
    t = torch.arange(16 * SAMPLE_RATE) / SAMPLE_RATE
    x = torch.randn(2, 3, len(t), dtype=torch.float64)
    x[:, 1] += torch.sin(2 * torch.pi * 60 * t)
    return SpectralDensity(SAMPLE_RATE, fftlength=2)(x)


def test_plot_asd(psd):
    ax = plot_asd(psd, SAMPLE_RATE, index=1, labels=["H1", "L1", "V1"])
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "H1",
        "L1",
        "V1",
    ]
    lines = ax.get_lines()
    assert len(lines) == 3
    f, y = lines[1].get_data()
    assert f[0] > 0  # DC bin is dropped
    assert f[-1] == SAMPLE_RATE / 2
    assert np.isclose(f[np.argmax(y)], 60)
    assert np.allclose(y, np.sqrt(psd[1, 1, 1:].numpy()))


def test_plot_psd(psd):
    _, ax = plt.subplots()
    out = plot_psd(psd[0, 0], SAMPLE_RATE, ax=ax, frange=(10, 100), lw=0.5)
    assert out is ax
    (line,) = ax.get_lines()
    f, y = line.get_data()
    assert f.min() >= 10 and f.max() <= 100
    assert line.get_linewidth() == 0.5
    assert ax.get_legend() is None
    assert np.allclose(y, psd[0, 0].numpy()[(f * 2).astype(int)])


def test_plot_psd_frequencies():
    freqs = np.geomspace(1, 100, 50)
    ax = plot_psd(np.ones(50), frequencies=freqs)
    assert np.allclose(ax.get_lines()[0].get_xdata(), freqs)


def test_plot_psd_errors(psd):
    with pytest.raises(ValueError, match="pass index"):
        plot_psd(psd, SAMPLE_RATE)
    with pytest.raises(ValueError, match="exactly one"):
        plot_psd(psd[0], index=0)
    with pytest.raises(ValueError, match="exactly one"):
        plot_psd(psd[0], SAMPLE_RATE, frequencies=np.ones(psd.shape[-1]))
    with pytest.raises(ValueError, match="frequencies"):
        plot_psd(psd[0], frequencies=np.ones(3))
    with pytest.raises(ValueError, match="labels"):
        plot_psd(psd[0], SAMPLE_RATE, labels=["H1"])
    with pytest.raises(ValueError, match="complex"):
        plot_psd(psd[0].to(torch.complex128), SAMPLE_RATE)
