import pytest
import torch

from models.generative import MODELS, build_model
from train import gan_step

# Small meaningful checks of each objective, image geometry and sampler endpoint.
torch.set_num_threads(2)


@pytest.mark.parametrize("channels,size,classes", [(1, 28, 10), (3, 32, 10), (3, 32, 100)])
@pytest.mark.parametrize("method", list(MODELS))
def test_learning_and_sampling(method, channels, size, classes):
    torch.manual_seed(1)
    model = build_model(
        method, dict(channels=channels, size=size, classes=classes, width=8, latent=8, timesteps=10)
    )
    x = torch.rand(2, channels, size, size) * 2 - 1
    y = torch.tensor([0, classes - 1])
    if method == "gan":
        opts = [
            torch.optim.Adam(model.generator.parameters()),
            torch.optim.Adam(
                list(model.encoder.parameters()) + list(model.discriminator.parameters())
            ),
        ]
        old = next(model.generator.parameters()).detach().clone()
        result = gan_step(model, x, y, opts)
        assert all(torch.isfinite(torch.tensor(v)) for v in result.values())
        assert not torch.equal(old, next(model.generator.parameters()))
    else:
        loss, _ = model.objective(x, y)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    model.eval()
    with torch.inference_mode():
        sampled = model.sample(y, steps=3)
    assert sampled.shape == x.shape
    assert torch.isfinite(sampled).all()
    assert sampled.min() >= -1 and sampled.max() <= 1


def test_flow_integrates_constant_velocity_exactly():
    from torch import nn

    from models.generative import FlowMatching

    class Constant(nn.Module):
        def forward(self, x, t, y):
            return torch.full_like(x, 0.1)

    flow = FlowMatching(width=8)
    flow.net = Constant()
    torch.manual_seed(9)
    expected = (torch.randn(2, 1, 28, 28) + 0.1).clamp(-1, 1)
    torch.manual_seed(9)
    assert torch.allclose(flow.sample(torch.tensor([0, 1]), steps=7), expected, atol=1e-6)


def test_vae_kl_is_zero_for_standard_normal():
    from models.generative import VAE

    model = VAE(width=8)
    torch.nn.init.zeros_(model.posterior.weight)
    torch.nn.init.zeros_(model.posterior.bias)
    _, details = model.objective(torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))
    assert details["kl_nats"] == 0


def test_ddim_perfect_noise_predictor_recovers_zero_clean_image():
    from torch import nn

    from models.generative import Diffusion

    model = Diffusion(width=8, timesteps=10)

    class Oracle(nn.Module):
        def forward(self, x, t, y):
            indices = (t * 9).round().long()
            return x / (1 - model.alpha_bar[indices]).sqrt()[:, None, None, None]

    model.net = Oracle()
    with torch.inference_mode():
        samples = model.sample(torch.tensor([0, 1]), steps=4)
    assert samples.abs().max() < 1e-5
