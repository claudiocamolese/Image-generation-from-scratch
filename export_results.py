"""Export compact, inspectable experiment artifacts, excluding weights/samples."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def export(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.exists():
        raise FileNotFoundError(source)
    # A result may only be advertised as complete if every configured training exists.
    combined = []
    manifest = {}
    for dataset in ['mnist', 'fashion', 'cifar10']:
        root = source / dataset
        if not root.exists():
            continue
        config = json.loads((root / 'config.json').read_text())
        missing = [f'seed_{seed}/{method}' for seed in config['seeds'] for method in ['gan', 'vae', 'diffusion', 'flow']
                   if not (root / f'seed_{seed}' / method / 'metrics.json').exists()]
        if missing:
            raise ValueError(f'Incomplete {dataset}: {missing}')
        for path in root.rglob('*'):
            if path.is_file() and path.suffix in ('.json', '.csv', '.md', '.png'):
                target = destination / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        for path in root.rglob('*.pt'):
            manifest[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in csv.DictReader((root / 'comparison.csv').open()):
            combined.append({'dataset': dataset, **row})
    if not combined:
        raise ValueError('No completed results to export')
    with (destination / 'comparison_all.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    if (source / 'runtime_notes.json').exists():
        shutil.copy2(source / 'runtime_notes.json', destination / 'runtime_notes.json')
    (destination / 'checkpoint_hashes.json').write_text(json.dumps(manifest, indent=2) + '\n')
    lines = ['# Risultati del confronto', '', 'Ogni dataset ha un valutatore diverso: non confrontare le distanze tra dataset.', '',
             '| Dataset | Report | Grafico |', '|---|---|---|']
    for dataset in dict.fromkeys(row['dataset'] for row in combined):
        lines.append(f'| {dataset} | [Report]({dataset}/REPORT.md) | [Grafico]({dataset}/comparison.png) |')
    lines += ['', 'Checkpoint completi e immagini generate: nella directory locale di origine. '
              'Gli hash SHA-256 in checkpoint_hashes.json identificano i pesi usati.', '']
    (destination / 'README.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='runs/cpu')
    p.add_argument('--destination', default='results/cpu')
    args = p.parse_args()
    export(args.source, args.destination)
