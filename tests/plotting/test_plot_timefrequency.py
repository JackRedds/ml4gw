import numpy as np
import pytest
import torch

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml4gw.plotting import plot_qtransform, plot_spectrogram  # noqa: E402
from ml4gw.transforms import (  # noqa: E402
    QScan,
    QTAMScan,
    SingleQTAM,
    SingleQTransform,
)

DURATION = 2
SAMPLE_RATE = 512


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def chirp():
    """Sine-Gaussian at 64 Hz centered at t = 1 s, batch of 2 x 3 channels"""
    t = torch.arange(DURATION * SAMPLE_RATE) / SAMPLE_RATE
    x = torch.sin(2 * torch.pi * 64 * t) * torch.exp(-((t - 1) ** 2) / 0.01)
    noise = 0.01 * torch.randn(2, 3, len(t))
    return x + noise


def _mesh(ax):
    (mesh,) = ax.collections
    return mesh


def _peak(ax):
    """Time and frequency at the center of the brightest bin"""
    mesh = _mesh(ax)
    coords = mesh.get_coordinates()  # (F + 1, T + 1, 2) edges
    data = mesh.get_array().reshape(coords.shape[0] - 1, -1)
    i, j = np.unravel_index(np.argmax(data), data.shape)
    t = coords[0, j : j + 2, 0].mean()
    f = np.sqrt(coords[i, 0, 1] * coords[i + 1, 0, 1])
    return t, f


def test_plot_spectrogram():
    spec = np.random.rand(2, 3, 16, 32)
    freqs = np.geomspace(10, 200, 16)
    times = np.linspace(0, 1, 32)
    ax = plot_spectrogram(spec, freqs, times, index=(1, 2), t0=100)
    assert ax.get_yscale() == "log"
    assert len(ax.figure.axes) == 2  # plot + colorbar
    coords = _mesh(ax).get_coordinates()
    assert coords.shape == (17, 33, 2)
    # edges are at geometric midpoints, so centers are recovered
    centers = np.sqrt(coords[1:, 0, 1] * coords[:-1, 0, 1])
    assert np.allclose(centers, freqs)
    assert coords[0, 0, 0] < 100 < coords[0, 1, 0]


def test_plot_spectrogram_onto_axis():
    spec = torch.rand(1, 1, 8, 8, dtype=torch.complex64)
    _, ax = plt.subplots()
    out = plot_spectrogram(
        spec,
        np.linspace(0, 100, 8),
        np.arange(8),
        ax=ax,
        log_freq=False,
        colorbar=False,
    )
    assert out is ax
    assert ax.get_yscale() == "linear"
    assert len(ax.figure.axes) == 1
    # complex values are plotted as energy
    data = np.asarray(_mesh(ax).get_array()).ravel()
    assert np.allclose(data, (spec.abs() ** 2).flatten().numpy())


def test_plot_spectrogram_errors():
    spec = np.random.rand(2, 8, 8)
    freqs, times = np.geomspace(10, 100, 8), np.arange(8)
    with pytest.raises(ValueError, match="pass index"):
        plot_spectrogram(spec, freqs, times)
    with pytest.raises(ValueError, match="frequencies"):
        plot_spectrogram(spec[0], freqs[:-1], times)
    with pytest.raises(ValueError, match="times"):
        plot_spectrogram(spec[0], freqs, times[:-1])
    with pytest.raises(ValueError, match="positive"):
        plot_spectrogram(spec[0], np.linspace(0, 100, 8), times)


@pytest.mark.parametrize("method", ["bicubic", "spline"])
def test_plot_single_qtransform(chirp, method):
    transform = SingleQTransform(
        DURATION,
        SAMPLE_RATE,
        (64, 128),
        q=12,
        frange=[16, 200],
        interpolation_method=method,
    )
    spec = transform(chirp)
    ax = plot_qtransform(spec, transform, index=(0, 1))
    t, f = _peak(ax)
    assert abs(t - 1) < 0.05
    assert abs(f - 64) / 64 < 0.1
    assert ax.figure.axes[1].get_ylabel() == "Normalized energy"

    with pytest.raises(ValueError, match="spectrogram_shape"):
        plot_qtransform(spec[..., :-1], transform, index=(0, 1))


def test_plot_qscan(chirp):
    scan = QScan(
        DURATION,
        SAMPLE_RATE,
        (64, 128),
        qrange=[4, 32],
        frange=[16, 128],
        interpolation_method="spline",
    )
    ax = plot_qtransform(scan(chirp), scan, index=(1, 0))
    t, f = _peak(ax)
    assert abs(t - 1) < 0.05
    assert abs(f - 64) / 64 < 0.1

    # with bicubic interpolation, rows depend on each plane's Q-tiles
    scan = QScan(
        DURATION, SAMPLE_RATE, (64, 128), qrange=[4, 32], frange=[16, 128]
    )
    spec = scan(chirp)
    with pytest.raises(ValueError, match="q_index"):
        plot_qtransform(spec, scan, index=(0, 0))
    plot_qtransform(spec, scan, index=(0, 0), q_index=0)


def test_plot_qtam(chirp):
    transform = SingleQTAM(DURATION, SAMPLE_RATE, q=12, frange=[16, 200])
    Z = transform(chirp, num_time=256)
    ax = plot_qtransform(Z, transform, index=(0, 2), log_color=True)
    t, f = _peak(ax)
    assert abs(t - 1) < 0.05
    assert abs(f - 64) / 64 < 0.1
    assert ax.figure.axes[1].get_ylabel() == "Energy"

    with pytest.raises(ValueError, match="q_index"):
        plot_qtransform(Z, transform, index=(0, 2), q_index=0)


def test_plot_qtam_scan(chirp):
    scan = QTAMScan(DURATION, SAMPLE_RATE, qrange=[4, 32], frange=[16, 200])
    Z, idx = scan(chirp, num_time=256)
    ax = plot_qtransform(Z, scan, index=(0, 0), q_index=idx)
    t, f = _peak(ax)
    assert abs(t - 1) < 0.05
    assert abs(f - 64) / 64 < 0.1
    with pytest.raises(ValueError, match="q_index"):
        plot_qtransform(Z, scan, index=(0, 0))


def test_plot_qtransform_bad_transform():
    with pytest.raises(TypeError, match="SingleQTransform"):
        plot_qtransform(np.zeros((4, 4)), torch.nn.Identity())
