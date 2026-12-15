import math
import warnings

import pytest
import torch

from ml4gw.transforms import QTAMScan, SingleQTAM
from ml4gw.transforms.qtam import (
    _centered_index,
    get_center_frange,
    get_geometric_freqs,
    make_window,
)


@pytest.fixture(params=[1, 2])
def duration(request):
    return request.param


@pytest.fixture(params=[512, 1024])
def sample_rate(request):
    return request.param


@pytest.fixture(params=[6, 12, 40])
def q(request):
    return request.param


@pytest.fixture(params=["bisquare", "hann", "tukey", "planck-taper", "kaiser"])
def window(request):
    return request.param


def test_make_window(window):
    w = make_window(window, 101, tau=0.3)
    assert w.shape == (101,)
    assert torch.allclose(w, w.flip(0))
    assert w.max() <= 1 + 1e-12

    custom = make_window(torch.ones(7), 31)
    assert custom.shape == (31,)
    assert torch.allclose(custom, torch.ones(31, dtype=torch.float64))

    with pytest.raises(ValueError):
        make_window("boxcar", 11)


@pytest.mark.parametrize("n,m", [(9, 5), (9, 9), (9, 14), (10, 4), (10, 13)])
def test_centered_index(n, m):
    x = torch.arange(n) + 1.0
    idx = _centered_index(n, m)
    out = torch.where(idx >= 0, x[idx.clamp(min=0)], 0)

    # reference: crop or zero-pad the fftshifted array about its center
    xs = torch.fft.fftshift(x)
    if m >= n:
        left = (m - n) // 2
        expected = torch.nn.functional.pad(xs, (left, m - n - left))
    else:
        start = (n - m) // 2
        expected = xs[start : start + m]
    assert torch.equal(out, torch.fft.ifftshift(expected))


def test_geometric_freqs(q):
    fmin, fmax = 10.0, 400.0
    freqs = get_geometric_freqs(q, fmin, fmax)
    assert freqs[0] == fmin and freqs[-1] == fmax
    assert (torch.diff(freqs) > 0).all()

    # neighboring windows, each of bandwidth ~f/q, overlap
    gaps = torch.diff(freqs)
    assert (gaps <= (freqs[:-1] + freqs[1:]) / (2 * q) + 1e-9).all()

    freqs = get_geometric_freqs(q, fmin, fmax, num_freq=17)
    assert len(freqs) == 17
    assert torch.allclose(freqs[[0, -1]], torch.tensor([fmin, fmax]).double())


def test_center_frange():
    q, qprime = 12, 12 / 11**0.5
    fmin, fmax = get_center_frange(q, 2, 1024, [0, math.inf])
    assert fmin == pytest.approx(qprime / 2)
    assert fmax * (1 + 1 / (2 * qprime)) == pytest.approx(512)
    assert get_center_frange(q, 2, 1024, [20, 300]) == (20, 300)


def test_single_qtam_init(duration, sample_rate, q):
    transform = SingleQTAM(duration, sample_rate, q=q)
    num_fbins = int(duration * sample_rate) // 2 + 1
    assert transform.windows.shape == (len(transform.freqs), num_fbins)
    assert torch.equal(transform.shifts, (transform.freqs * duration).long())

    # each window has unit energy per unit time
    energy = transform.windows.square().sum(-1) / duration
    nonzero = energy > 0
    assert torch.allclose(energy[nonzero], torch.ones_like(energy[nonzero]))

    # with default arguments every bin is covered
    assert (transform.windows.square().sum(0) > 0).all()

    with pytest.raises(ValueError):
        SingleQTAM(duration, sample_rate, q=q, frange=[10, sample_rate])
    with pytest.raises(ValueError):
        SingleQTAM(duration, sample_rate, q=10 * duration * sample_rate)


@pytest.mark.parametrize("demodulate", [True, False])
def test_single_qtam_inverse(duration, sample_rate, q, window, demodulate):
    transform = SingleQTAM(
        duration, sample_rate, q=q, window=window, tau=0.3
    ).double()
    X = torch.randn(3, 2, int(duration * sample_rate), dtype=torch.float64)

    Z = transform(X, demodulate=demodulate)
    assert Z.shape == (3, 2, len(transform.freqs), transform.num_fbins)
    assert Z.is_complex()
    X_rec = transform.inverse(Z, demodulated=demodulate)
    assert torch.allclose(X_rec, X, atol=1e-10)


def test_demodulation_only_changes_phase(q):
    transform = SingleQTAM(1, 512, q=q).double()
    X = torch.randn(512, dtype=torch.float64)
    Z = transform(X, demodulate=True)
    Z_mod = transform(X, demodulate=False)
    assert torch.allclose(Z.abs(), Z_mod.abs(), atol=1e-12)

    # without demodulation, the full-resolution output equals the
    # inverse FFT of the windowed spectrum
    fseries = torch.fft.rfft(X, norm="ortho")
    expected = torch.fft.ifft(fseries * transform.windows, norm="ortho")
    expected *= transform.sample_rate**0.5
    assert torch.allclose(Z_mod, expected, atol=1e-12)


@pytest.mark.parametrize("demodulate", [True, False])
def test_downsampled_inverse(q, demodulate):
    duration, sample_rate = 2, 1024
    transform = SingleQTAM(duration, sample_rate, q=q).double()
    X = torch.randn(2, duration * sample_rate, dtype=torch.float64)

    # lossless as long as num_time covers every window's
    # support on both sides of its center frequency
    bins = torch.arange(transform.num_fbins)
    offset = (bins - transform.shifts[:, None]).abs() * (
        transform.windows != 0
    )
    num_time = 2 * int(offset.max()) + 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Z = transform(X, num_time=num_time, demodulate=demodulate)
    assert Z.shape[-1] == num_time
    X_rec = transform.inverse(Z, demodulated=demodulate)
    assert torch.allclose(X_rec, X, atol=1e-10)

    # energy is preserved when changing num_time
    Z_full = transform(X, demodulate=demodulate)
    assert torch.allclose(
        Z.abs().square().mean(-1), Z_full.abs().square().mean(-1), rtol=1e-8
    )

    # too few time bins drops frequencies
    with pytest.warns(UserWarning, match="cannot be recovered"):
        Z = transform(X, num_time=8)
    assert not torch.allclose(transform.inverse(Z), X, atol=1e-3)


def test_band_limited_inverse():
    duration, sample_rate = 2, 1024
    frange = [32, 256]
    transform = SingleQTAM(
        duration, sample_rate, frange=frange, extend_to_dc=False
    ).double()
    X = torch.randn(duration * sample_rate, dtype=torch.float64)
    X_rec = transform.inverse(transform(X))

    # recovers exactly the content inside the analysis band
    fseries = torch.fft.rfft(X)
    freqs = torch.fft.rfftfreq(len(X), 1 / sample_rate)
    in_band = (freqs >= frange[0]) & (freqs <= frange[1])
    expected = torch.fft.irfft(fseries * in_band, n=len(X))
    assert torch.allclose(X_rec, expected, atol=1e-10)


def test_max_window_size():
    transform = SingleQTAM(2, 1024, q=12, max_window_size="auto").double()
    sizes = (transform.windows != 0).sum(-1)
    assert (sizes[1:] <= transform.max_window_size).all()
    X = torch.randn(2048, dtype=torch.float64)
    assert torch.allclose(transform.inverse(transform(X)), X, atol=1e-10)

    with pytest.warns(UserWarning):
        SingleQTAM(2, 1024, q=12, max_window_size=3)


def test_input_shapes():
    transform = SingleQTAM(1, 256)
    nfreq = len(transform.freqs)
    for shape in [(256,), (2, 256), (4, 2, 256)]:
        X = torch.randn(shape)
        Z = transform(X, num_time=64)
        assert Z.shape == (*shape[:-1], nfreq, 64)
        assert transform.inverse(Z).shape == shape
    with pytest.raises(ValueError):
        transform(torch.randn(128))
    with pytest.raises(ValueError):
        transform.inverse(torch.zeros(nfreq + 1, 64, dtype=torch.complex64))


def test_gradients():
    transform = SingleQTAM(1, 256)
    X = torch.randn(2, 256, requires_grad=True)
    # square before summing: a stride-0 gradient from a bare .sum()
    # trips an MKL error in irfft's backward pass on some CPU builds
    transform.inverse(transform(X, num_time=64)).square().sum().backward()
    assert X.grad is not None and torch.isfinite(X.grad).all()


def test_qtam_scan():
    duration, sample_rate = 2, 1024
    scan = QTAMScan(duration, sample_rate, qrange=[4, 64])
    assert len(scan.qs) == len(scan.transforms) > 1

    # a short, broadband burst is best described by a low Q
    t = torch.arange(duration * sample_rate) / sample_rate
    X = torch.exp(-(((t - 1) / 0.002) ** 2)) * torch.sin(2 * math.pi * 200 * t)
    X = X.double()
    scan = scan.double()
    Z, idx = scan(X[None, None])
    assert idx == 0
    assert Z.shape[-2] == len(scan.transforms[idx].freqs)
    assert torch.allclose(scan.inverse(Z, idx)[0, 0], X, atol=1e-10)

    # a long, narrowband signal is best described by a high Q
    X = torch.sin(2 * math.pi * 200 * t).double()
    _, idx = scan(X, fsearch_range=[100, 300])
    assert idx == len(scan.qs) - 1

    with pytest.warns(UserWarning, match="too large"):
        QTAMScan(0.25, 64, qrange=[4, 64])
