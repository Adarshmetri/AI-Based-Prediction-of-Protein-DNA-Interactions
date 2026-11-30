"""Evaluate the validation-selected blend using the saved graph and LightGBM models."""

import argparse

import torch

from ..graph_network.train_dna_binding_graph import evaluate_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=5)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be at least 1')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    evaluate_test(args.threads)


if __name__ == '__main__':
    main()
