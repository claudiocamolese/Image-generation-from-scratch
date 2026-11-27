import pytest
import torch
from torch.utils.data import TensorDataset

from train import fit, load_checkpoint


@pytest.mark.parametrize("method", ["gan", "vae", "diffusion", "flow"])
def test_resumed_training_equals_continuous_training(tmp_path, method):
    torch.set_num_threads(2)
    data = TensorDataset(torch.linspace(-1, 1, 4 * 28 * 28).reshape(4, 1, 28, 28), torch.arange(4))
    architecture = dict(channels=1, size=28, classes=10, width=4, latent=4, timesteps=10)
    settings = dict(seed=7, lr=0.001, epochs=2, batch_size=2)
    fit(method, architecture, data, data, tmp_path / "continuous", settings)
    fit(method, architecture, data, data, tmp_path / "resumed", {**settings, "epochs": 1})
    fit(method, architecture, data, data, tmp_path / "resumed", settings, resume=True)
    a, b = [
        load_checkpoint(tmp_path / p / "last.pt")["state_dict"] for p in ["continuous", "resumed"]
    ]
    for key in a:
        assert torch.equal(a[key], b[key]), key
