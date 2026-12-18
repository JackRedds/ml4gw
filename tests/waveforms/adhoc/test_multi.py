import pytest
import torch

from ml4gw.waveforms import MultiWaveform, SineGaussian


@pytest.fixture
def multi():
    sample_rate, duration = 1024, 1.0
    generator = SineGaussian(sample_rate, duration)
    return MultiWaveform(generator, sample_rate, duration)


def component_params(N, K):
    return {
        "quality": torch.rand(N, K) * 10 + 3,
        "frequency": torch.rand(N, K) * 200 + 50,
        "hrss": torch.rand(N, K) * 1e-22 + 1e-23,
        "phase": torch.rand(N, K) * 2 * torch.pi,
        "eccentricity": torch.rand(N, K),
        "shifts": torch.rand(N, K) * 0.2 - 0.1,
    }


def test_sums_components(multi):
    N, K = 8, 3
    params = component_params(N, K)
    hrss_tot = torch.full((N,), 1e-22)

    multi.norm = False
    cross, plus = multi(hrss_tot, **params)
    flat = {k: v.reshape(-1) for k, v in params.items()}
    expected_cross, expected_plus = multi.generator(**flat)
    expected_cross = expected_cross.reshape(N, K, -1).sum(1)
    expected_plus = expected_plus.reshape(N, K, -1).sum(1)
    torch.testing.assert_close(cross, expected_cross)
    torch.testing.assert_close(plus, expected_plus)

    # rescales to hrss_tot, including for faint components
    # whose squares underflow float32
    multi.norm = True
    cross, plus = multi(hrss_tot, **params)
    hrss = multi.compute_hrss(plus, cross)
    torch.testing.assert_close(hrss, hrss_tot.double(), rtol=1e-5, atol=0)


def test_per_waveform_parameters_and_extra_keys(multi):
    N, K = 8, 4
    params = component_params(N, K)
    hrss_tot = torch.full((N,), 1e-22)
    expected = multi(hrss_tot, **params)

    # a parameter sampled once per waveform is shared by its
    # components, and keys the generator doesn't take are ignored
    params["eccentricity"] = params["eccentricity"][:, 0]
    shared = dict(params)
    shared["eccentricity"] = params["eccentricity"][:, None].expand(-1, K)
    expected = multi(hrss_tot, **shared)
    result = multi(
        hrss_tot, component_mask=torch.ones(N, K, dtype=bool), **params
    )
    for x, y in zip(result, expected, strict=True):
        torch.testing.assert_close(x, y)

    # hrss_tot of shape (batch, n_components) is still accepted
    result = multi(hrss_tot[:, None].expand(-1, K), **shared)
    for x, y in zip(result, expected, strict=True):
        torch.testing.assert_close(x, y)


def test_requires_per_component_parameter(multi):
    params = {k: v[:, 0] for k, v in component_params(4, 2).items()}
    with pytest.raises(ValueError):
        multi(torch.ones(4), **params)
