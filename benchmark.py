"""Run a shared experiment on MNIST, Fashion-MNIST and CIFAR-10."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Other options are forwarded to main.py; see python main.py --help.')
    parser.add_argument('--jobs', type=int, default=1, help='Simultaneous datasets; default 1 minimizes memory use')
    parser.add_argument('--command', choices=['benchmark', 'train', 'evaluate', 'report'], default='benchmark')
    parser.add_argument('--datasets', nargs='+', choices=['mnist', 'fashion', 'cifar10'], default=['mnist', 'fashion', 'cifar10'])
    args, extra = parser.parse_known_args()
    if args.jobs < 1 or args.jobs > 3:
        parser.error('jobs must be in [1,3]')
    if len(set(args.datasets)) != len(args.datasets):
        parser.error('datasets must be unique')
    def execute(dataset):
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('main.py')), args.command,
                                 '--dataset', dataset, *extra])
        return dataset, result.returncode
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for future in as_completed([pool.submit(execute, name) for name in args.datasets]):
            dataset, code = future.result()
            if code:
                failures.append((dataset, code))
                print(f'{dataset} exited with code {code}; completed epoch checkpoints are retained.', file=sys.stderr, flush=True)
    if failures:
        raise SystemExit(f'Failed datasets: {failures}. Retry with --resume.')


if __name__ == '__main__':
    main()
