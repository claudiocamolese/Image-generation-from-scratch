"""Run the same experiment on MNIST, Fashion-MNIST and CIFAR-10 sequentially."""
import subprocess
import sys
from pathlib import Path

if __name__ == '__main__':
    # Forward every CLI option (including --resume) to the common entry point.
    for dataset in ['mnist', 'fashion', 'cifar10']:
        subprocess.run([sys.executable, str(Path(__file__).with_name('main.py')), 'benchmark',
                        '--dataset', dataset, *sys.argv[1:]], check=True)
