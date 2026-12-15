import pytest
import torch

from ml4gw.waveforms import WhiteNoiseBurst

SAMPLE_RATE = 2048
DURATION = 2.0
BATCH = 16


def _params(int_hdot_squared=1e-36):
    def full(value):
        return torch.full((BATCH,), value, dtype=torch.float64)

    return {
        "frequency": full(200.0),
        "bandwidth": full(100.0),
        "eccentricity": full(0.5),
        "phase": full(0.3),
        "int_hdot_squared": full(int_hdot_squared),
        "duration": full(0.05),
    }


@pytest.mark.parametrize("polarized", [False, True])
def test_seed_reproducible(polarized):
    a = WhiteNoiseBurst(SAMPLE_RATE, DURATION, polarized, seed=42)
    b = WhiteNoiseBurst(SAMPLE_RATE, DURATION, polarized, seed=42)

    # same seed gives the same sequence of bursts across calls
    for _ in range(2):
        cross_a, plus_a = a(**_params())
        cross_b, plus_b = b(**_params())
        assert torch.equal(cross_a, cross_b)
        assert torch.equal(plus_a, plus_b)

    # successive calls draw new noise
    cross_c, _ = a(**_params())
    assert not torch.equal(cross_a, cross_c)


def test_manual_seed_restarts_sequence():
    wnb = WhiteNoiseBurst(SAMPLE_RATE, DURATION, seed=0)
    first = wnb(**_params())
    wnb(**_params())

    wnb.manual_seed()
    assert torch.equal(wnb(**_params())[1], first[1])

    # a new seed gives different noise, then is kept for later resets
    wnb.manual_seed(1)
    other = wnb(**_params())
    assert not torch.equal(other[1], first[1])
    wnb.manual_seed()
    assert torch.equal(wnb(**_params())[1], other[1])


def test_different_seeds_differ():
    a = WhiteNoiseBurst(SAMPLE_RATE, DURATION, seed=0)
    b = WhiteNoiseBurst(SAMPLE_RATE, DURATION, seed=1)
    assert not torch.equal(a(**_params())[1], b(**_params())[1])


def test_generator_argument():
    wnb = WhiteNoiseBurst(SAMPLE_RATE, DURATION, seed=0)
    out_a = wnb(**_params(), generator=torch.Generator().manual_seed(7))
    out_b = wnb(**_params(), generator=torch.Generator().manual_seed(7))
    assert torch.equal(out_a[1], out_b[1])

    # an explicit generator doesn't advance the seeded sequence
    seeded = WhiteNoiseBurst(SAMPLE_RATE, DURATION, seed=0)
    assert torch.equal(wnb(**_params())[1], seeded(**_params())[1])


def test_no_seed_uses_global_state():
    wnb = WhiteNoiseBurst(SAMPLE_RATE, DURATION)
    torch.manual_seed(3)
    first = wnb(**_params())
    torch.manual_seed(3)
    assert torch.equal(wnb(**_params())[1], first[1])


@pytest.mark.parametrize("polarized", [False, True])
@pytest.mark.parametrize("int_hdot_squared", [1e-40, 1e-36])
def test_int_hdot_squared_normalization(polarized, int_hdot_squared):
    wnb = WhiteNoiseBurst(SAMPLE_RATE, DURATION, polarized, seed=0)
    cross, plus = wnb(**_params(int_hdot_squared))

    def hdot(x):
        return torch.diff(x, dim=-1) * SAMPLE_RATE

    measured = torch.sum(hdot(cross) ** 2 + hdot(plus) ** 2, -1)
    measured = measured / SAMPLE_RATE
    # finite differences slightly underestimate the derivative at
    # 200 Hz, so allow a few percent on top of the window taper
    assert torch.allclose(
        measured, torch.full_like(measured, int_hdot_squared), rtol=0.05
    )
