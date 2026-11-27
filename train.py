"""Training loops and epoch-boundary resumable checkpoints."""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dataset import make_loader
from models.generative import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def gan_step(model, x, y, optimizers):
    gen_opt, dis_opt = optimizers
    dis_opt.zero_grad(set_to_none=True)
    fake = model.sample(y).detach()
    dloss = (
        F.softplus(-model.discriminate(x, y)).mean()
        + F.softplus(model.discriminate(fake, y)).mean()
    )
    dloss.backward()
    dis_opt.step()
    for p in list(model.encoder.parameters()) + list(model.discriminator.parameters()):
        p.requires_grad_(False)
    gen_opt.zero_grad(set_to_none=True)
    gloss = F.softplus(-model.discriminate(model.sample(y), y)).mean()
    gloss.backward()
    gen_opt.step()
    for p in list(model.encoder.parameters()) + list(model.discriminator.parameters()):
        p.requires_grad_(True)
    return {"generator_loss": gloss.item(), "discriminator_loss": dloss.item()}


def fit(method, architecture, train_data, val_data, run_dir, settings, device="cpu", resume=False):
    run_dir = Path(run_dir)
    path = run_dir / "last.pt"
    seed_everything(settings["seed"])
    model = build_model(method, architecture).to(device)
    if method == "gan":
        optimizers = [
            torch.optim.Adam(model.generator.parameters(), lr=settings["lr"], betas=(0.5, 0.999)),
            torch.optim.Adam(
                list(model.encoder.parameters()) + list(model.discriminator.parameters()),
                lr=settings["lr"],
                betas=(0.5, 0.999),
            ),
        ]
    else:
        optimizers = [torch.optim.Adam(model.parameters(), lr=settings["lr"])]
    loader = make_loader(train_data, settings["batch_size"], True, settings["seed"])
    val_loader = make_loader(val_data, settings["batch_size"])
    history, start, elapsed = [], 0, 0.0
    if path.exists():
        if not resume:
            raise FileExistsError(f"{path} exists; use --resume or another --output")
        saved = load_checkpoint(path, device)
        if saved["architecture"] != architecture or saved["method"] != method:
            raise ValueError("Checkpoint architecture or method mismatch")
        for key, value in settings.items():
            if key != "epochs" and saved["settings"].get(key) != value:
                raise ValueError(f"Cannot resume with changed {key}")
        model.load_state_dict(saved["state_dict"])
        for opt, state in zip(optimizers, saved["optimizers"]):
            opt.load_state_dict(state)
        history, start, elapsed = saved["history"], saved["epoch"], saved["training_seconds"]
        torch.set_rng_state(saved["rng_cpu"].cpu())
        loader.generator.set_state(saved["rng_loader"].cpu())
        if device.startswith("cuda") and saved["rng_cuda"]:
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["rng_cuda"]])
    elif resume:
        print(f"No checkpoint at {path}; training from scratch.", flush=True)
    for epoch in range(start, settings["epochs"]):
        begin = time.perf_counter()
        model.train()
        totals, count = {}, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if method == "gan":
                metrics = gan_step(model, x, y, optimizers)
            else:
                optimizers[0].zero_grad(set_to_none=True)
                loss, details = model.objective(x, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {method} objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizers[0].step()
                metrics = {"loss": loss.item(), **{k: float(v) for k, v in details.items()}}
            for key, val in metrics.items():
                totals[key] = totals.get(key, 0.0) + val * len(x)
            count += len(x)
        row = {"epoch": epoch + 1, **{k: v / count for k, v in totals.items()}}
        # Fixed validation randomness makes epoch objectives comparable.
        if method != "gan":
            model.eval()
            with torch.random.fork_rng(
                devices=[torch.device(device).index or 0] if device.startswith("cuda") else []
            ):
                torch.manual_seed(1729)
                val_total, val_n = 0.0, 0
                with torch.inference_mode():
                    for x, y in val_loader:
                        loss, _ = model.objective(x.to(device), y.to(device))
                        val_total += float(loss) * len(x)
                        val_n += len(x)
                row["val_loss"] = val_total / val_n
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - begin
        row["training_seconds"] = elapsed
        history.append(row)
        checkpoint = {
            "format_version": 1,
            "method": method,
            "architecture": architecture,
            "settings": settings,
            "epoch": epoch + 1,
            "state_dict": model.state_dict(),
            "optimizers": [o.state_dict() for o in optimizers],
            "history": history,
            "training_seconds": elapsed,
            "rng_cpu": torch.get_rng_state(),
            "rng_loader": loader.generator.get_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.startswith("cuda") else [],
        }
        atomic_save(checkpoint, path)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(f"{method} seed={settings['seed']} " + json.dumps(row), flush=True)
    return model
