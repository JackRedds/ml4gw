import torch

from ml4gw.waveforms import MorletGabor, morlet_gabor_hrss


def test_morlet_gabor_hrss():
    # low qualities, so the cos(2 phase) interference term matters
    N, sample_rate = 64, 4096
    params = {
        "quality": torch.rand(N, dtype=torch.float64) * 4 + 1,
        "frequency": torch.rand(N, dtype=torch.float64) * 200 + 50,
        "amplitude": torch.ones(N, dtype=torch.float64),
        "phase": torch.rand(N, dtype=torch.float64) * 2 * torch.pi,
        "ellipticity": torch.rand(N, dtype=torch.float64) * 2 - 1,
        "shifts": torch.zeros(N, dtype=torch.float64),
    }
    cross, plus = MorletGabor(sample_rate, 4)(**params)
    numerical = ((plus**2 + cross**2).sum(-1) / sample_rate).sqrt()
    analytic = morlet_gabor_hrss(
        params["amplitude"],
        params["quality"],
        params["frequency"],
        params["phase"],
        params["ellipticity"],
    )
    torch.testing.assert_close(analytic, numerical, rtol=1e-3, atol=0)

    # padded components have zero hrss rather than nan
    zero = torch.zeros(3)
    assert (morlet_gabor_hrss(zero, zero, zero, zero, zero) == 0).all()
