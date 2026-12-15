import numpy as np
import pytest
import torch

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml4gw.gw import compute_antenna_responses, get_ifo_geometry  # noqa: E402
from ml4gw.plotting import plot_antenna_pattern  # noqa: E402
from ml4gw.plotting.antenna import _zenith  # noqa: E402
from ml4gw.plotting.skymap import _x_to_ra  # noqa: E402

RESOLUTION = (180, 90)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _response(ax):
    (mesh,) = ax.collections
    return np.asarray(mesh.get_array()).reshape(RESOLUTION[::-1])


@pytest.mark.parametrize("ifo", ["H1", "L1", "V1", "K1"])
def test_zenith(ifo):
    """The response is maximal directly overhead the interferometer"""
    lon, lat = _zenith(ifo)
    tensors, _ = get_ifo_geometry(ifo)
    responses = compute_antenna_responses(
        theta=torch.tensor([np.pi / 2 - lat], dtype=torch.float64),
        psi=torch.zeros(1, dtype=torch.float64),
        phi=torch.tensor([lon], dtype=torch.float64),
        detector_tensors=tensors.double(),
        modes=["plus", "cross"],
    )
    assert np.isclose(responses.square().sum().sqrt().item(), 1, atol=1e-6)


@pytest.mark.parametrize("gmst", [0, 1.5])
def test_plot_antenna_pattern_rms(gmst):
    ax = plot_antenna_pattern("H1", gmst=gmst, resolution=RESOLUTION)
    assert ax.name == "mollweide"
    assert len(ax.figure.axes) == 2  # plot + colorbar
    response = _response(ax)
    assert response.min() >= 0 and response.max() <= 1 + 1e-6

    # the response is maximal at the marked zenith, which is at
    # right ascension lon + gmst. |F| is the same at the antipode,
    # so check the value there rather than the argmax's location
    lon, lat = _zenith("H1")
    x = np.linspace(-np.pi, np.pi, RESOLUTION[0] + 1)
    y = np.linspace(-np.pi / 2, np.pi / 2, RESOLUTION[1] + 1)
    ra = _x_to_ra((x[:-1] + x[1:]) / 2, np.pi, True)
    j = np.argmin(np.abs(np.angle(np.exp(1j * (ra - lon - gmst)))))
    i = np.argmin(np.abs((y[:-1] + y[1:]) / 2 - lat))
    assert response[i, j] > 0.99 * response.max()
    assert response.max() > 0.99

    marker = ax.get_lines()[0]
    assert marker.get_marker() == "o"
    assert ax.texts[0].get_text() == "H1"


def test_plot_antenna_pattern_signed():
    ax = plot_antenna_pattern(
        "L1", quantity="cross", psi=0.3, mark_ifos=False, resolution=RESOLUTION
    )
    response = _response(ax)
    assert response.min() < 0 < response.max()
    vmin, vmax = ax.collections[0].get_clim()
    assert np.isclose(vmin, -vmax)
    assert not ax.get_lines()


def test_plot_antenna_pattern_network():
    fig = plt.figure()
    ax = fig.add_subplot(projection="mollweide")
    out = plot_antenna_pattern(
        ["H1", "L1", "V1"], ax=ax, colorbar=False, resolution=RESOLUTION
    )
    assert out is ax
    assert len(fig.axes) == 1
    response = _response(ax)
    assert response.max() <= np.sqrt(3)
    assert [t.get_text() for t in ax.texts] == ["H1", "L1", "V1"]


def test_plot_antenna_pattern_errors():
    with pytest.raises(ValueError, match="rms"):
        plot_antenna_pattern(["H1", "L1"], quantity="plus")
    with pytest.raises(ValueError, match="quantity"):
        plot_antenna_pattern("H1", quantity="breathing")
    with pytest.raises(ValueError, match="at least one"):
        plot_antenna_pattern([])
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="mollweide"):
        plot_antenna_pattern("H1", ax=ax)
