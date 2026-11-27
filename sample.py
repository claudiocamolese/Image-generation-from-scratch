"""Generate conditional images from a benchmark checkpoint, without datasets."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torchvision.utils import save_image

from models.generative import build_model
from train import load_checkpoint, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="samples.png")
    parser.add_argument("--class-id", type=int, help="Omit to generate a row for every class")
    parser.add_argument("--count", type=int, default=8, help="Images per class")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, help="DDIM steps or Heun integration steps")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    torch.set_num_threads(args.threads)
    checkpoint = load_checkpoint(args.checkpoint, device)
    method, architecture = checkpoint["method"], checkpoint["architecture"]
    classes = architecture["classes"]
    if args.class_id is not None and not 0 <= args.class_id < classes:
        parser.error(f"class-id must be in [0, {classes - 1}]")
    seed_everything(args.seed)
    model = build_model(method, architecture).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    labels = (
        torch.arange(classes, device=device)
        if args.class_id is None
        else torch.tensor([args.class_id], device=device)
    )
    labels = labels.repeat_interleave(args.count)
    steps = (
        args.steps
        if args.steps is not None
        else 50
        if method == "diffusion"
        else 25
        if method == "flow"
        else 1
    )
    if steps < 1:
        parser.error("steps must be positive")
    # Reset after construction so the seed addresses noise, independently of init.
    seed_everything(args.seed)
    with torch.inference_mode():
        images = torch.cat([model.sample(y, steps).cpu() for y in labels.split(128)])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image((images.clamp(-1, 1) + 1) / 2, path, nrow=args.count)
    metadata = {
        "method": method,
        "seed": args.seed,
        "labels": labels.cpu().tolist(),
        "steps": steps,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
