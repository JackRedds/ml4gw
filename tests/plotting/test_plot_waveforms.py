import numpy as np
import pytest
import torch

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml4gw.plotting import plot_polarizations, plot_timeseries  # noqa: E402
from ml4gw.waveforms.adhoc import SineGaussian  # noqa: E402

SAMPLE_RATE = 512


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_plot_timeseries():
    x = torch.randn(4, 2, 256)
    ax = plot_timeseries(
        x, SAMPLE_RATE, index=3, labels=["H1", "L1"], t0=100, color="k"
    )
    lines = ax.get_lines()
    assert len(lines) == 2
    t, y = lines[1].get_data()
    assert t[0] == 100
    assert np.isclose(t[1] - t[0], 1 / SAMPLE_RATE)
    assert np.allclose(y, x[3, 1].numpy())
    assert lines[0].get_color() == "k"
    assert len(ax.get_legend().get_texts()) == 2


def test_plot_timeseries_overlay():
    times = np.linspace(-1, 1, 64)
    ax = plot_timeseries(np.zeros((1, 1, 64)), times=times)
    out = plot_timeseries(np.ones(64), times=times, ax=ax)
    assert out is ax
    assert len(ax.get_lines()) == 2
    assert ax.get_legend() is None
    assert np.allclose(ax.get_lines()[0].get_xdata(), times)


def test_plot_timeseries_errors():
    x = np.zeros((2, 2, 64))
    with pytest.raises(ValueError, match="pass index"):
        plot_timeseries(x, SAMPLE_RATE)
    with pytest.raises(ValueError, match="exactly one"):
        plot_timeseries(x[0])
    with pytest.raises(ValueError, match="times"):
        plot_timeseries(x[0], times=np.arange(10))
    with pytest.raises(ValueError, match="1D or 2D"):
        plot_timeseries(np.zeros((2, 2, 2, 64)), SAMPLE_RATE, index=0)


def test_plot_polarizations():
    generator = SineGaussian(SAMPLE_RATE, duration=1)
    params = {
        "quality": torch.tensor([9.0, 3.0]),
        "frequency": torch.tensor([100.0, 50.0]),
        "hrss": torch.tensor([1e-22, 1e-22]),
        "phase": torch.zeros(2),
        "eccentricity": torch.tensor([0.3, 0.0]),
        "shifts": torch.zeros(2),
    }
    cross, plus = generator(**params)
    ax = plot_polarizations(
        times=generator.times, index=0, plus=plus, cross=cross
    )
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts == [r"$h_{+}$", r"$h_{\times}$"]
    t, y = ax.get_lines()[0].get_data()
    assert np.allclose(y, plus[0].numpy())
    # adhoc waveforms are centered on t = 0
    assert abs(t[np.argmax(np.abs(y))]) < 0.01


def test_plot_polarizations_errors():
    with pytest.raises(ValueError, match="at least one"):
        plot_polarizations(SAMPLE_RATE)
    with pytest.raises(ValueError, match="1D timeseries"):
        plot_polarizations(SAMPLE_RATE, plus=np.zeros((2, 64)))
