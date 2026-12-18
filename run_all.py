"""Reproduce every number and figure of the paper.

    python run_all.py              full run (about a minute on a laptop)
    python run_all.py --quick      skips the 200-run Monte Carlo check
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from caiair import figures, pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    fig_dir = os.path.join(args.out, 'figures')
    res_dir = os.path.join(args.out, 'results')
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    R = pipeline.compute(monte_carlo_runs=0 if args.quick else 200)
    pipeline.write_summary(R, os.path.join(res_dir, 'summary.json'))
    figures.set_style()
    for name, make in figures.FIGURES:
        fig = make(R)
        fig.savefig(os.path.join(fig_dir, name + '.png'))
        fig.savefig(os.path.join(fig_dir, name + '.pdf'))
        plt.close(fig)
    print('figures written to', fig_dir)


if __name__ == '__main__':
    main()
