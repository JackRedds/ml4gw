import numpy as np
import pytest
import torch

from ml4gw.waveforms import (
    CosmicString,
    Gaussian,
    MorletGabor,
    MultiWaveform,
    Ringdown,
    SineGaussian,
    WhiteNoiseBurst,
)

SAMPLE_RATE = 2048
DURATION = 2.0
BATCH = 4

GENERATORS = {
    "SineGaussian": (
        SineGaussian,
        {
            "quality": 9.0,
            "frequency": 100.0,
            "hrss": 1e-21,
            "phase": 0.3,
            "eccentricity": 0.5,
            "shifts": 0.0,
        },
    ),
    "MorletGabor": (
        MorletGabor,
        {
            "quality": 9.0,
            "frequency": 100.0,
            "amplitude": 1e-21,
            "phase": 0.3,
            "shifts": 0.0,
            "ellipticity": 0.5,
        },
    ),
    "Gaussian": (
        Gaussian,
        {"hrss": 1e-21, "duration": 0.01, "polarization": 0.3},
    ),
    "WhiteNoiseBurst": (
        WhiteNoiseBurst,
        {
            "frequency": 200.0,
            "bandwidth": 100.0,
            "eccentricity": 0.5,
            "phase": 0.3,
            "int_hdot_squared": 1e-36,
            "duration": 0.05,
        },
    ),
    "CosmicString": (
        CosmicString,
        {"power": -4.0 / 3.0, "amplitude": 1e-21, "f_high": 500.0},
    ),
    "Ringdown": (
        Ringdown,
        {
            "frequency": 200.0,
            "quality": 10.0,
            "epsilon": 0.01,
            "phase": 0.3,
            "inclination": 0.4,
            "distance": 100.0,
        },
    ),
}


def _params(values, dtype):
    return {k: torch.full((BATCH,), v, dtype=dtype) for k, v in values.items()}


@pytest.mark.parametrize("name", GENERATORS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_output_dtype_matches_input(name, dtype):
    cls, values = GENERATORS[name]
    generator = cls(SAMPLE_RATE, DURATION)
    cross, plus = generator(**_params(values, dtype))
    assert cross.dtype == plus.dtype == dtype
    assert cross.shape == plus.shape
    assert cross.shape[0] == BATCH


@pytest.mark.parametrize(
    "name", [n for n in GENERATORS if n != "WhiteNoiseBurst"]
)
def test_float32_matches_float64(name):
    # WhiteNoiseBurst is random, so it can't be compared across calls
    cls, values = GENERATORS[name]
    generator = cls(SAMPLE_RATE, DURATION)
    c32, p32 = generator(**_params(values, torch.float32))
    c64, p64 = generator(**_params(values, torch.float64))
    for x32, x64 in [(c32, c64), (p32, p64)]:
        scale = x64.abs().max().item()
        assert torch.allclose(
            x32.double(), x64, rtol=0, atol=1e-4 * max(scale, 1e-30)
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("hrss_tot", [1e-23, 1e-21])
def test_multi_waveform_hrss(dtype, hrss_tot):
    # per-sample strains of ~1e-23 square to below float32's normal
    # range, so the normalization has to be computed in float64
    n = 3
    generator = MultiWaveform(
        SineGaussian(SAMPLE_RATE, DURATION), SAMPLE_RATE, DURATION
    )

    def param(values):
        return torch.tensor(values, dtype=dtype).repeat(n, 1)

    cross, plus = generator(
        quality=param([9.0, 20.0]),
        frequency=param([100.0, 300.0]),
        hrss=param([1.0, 1.0]),
        phase=param([0.0, 1.0]),
        eccentricity=param([0.0, 0.5]),
        shifts=param([-0.1, 0.1]),
        hrss_tot=param([hrss_tot, hrss_tot]),
    )
    assert cross.dtype == plus.dtype == dtype

    hrss = np.sqrt(
        np.sum(plus.double().numpy() ** 2 + cross.double().numpy() ** 2, -1)
        / SAMPLE_RATE
    )
    assert np.allclose(hrss, hrss_tot, rtol=1e-4)
