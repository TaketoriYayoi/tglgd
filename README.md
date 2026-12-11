# TGLGD: Truncated Grunwald-Letnikov Fractional Gradient Descent

Code for the paper
"Convergence of Truncated Grunwald-Letnikov Fractional Gradient Descent for Non-Convex Optimization: Anti-Momentum, Sign Dichotomy, and the Limits of Gradient Memory"
(Zijun Yin, Tongji University).

## Structure

- `paper/` - LaTeX source (main.tex, sec1-sec6, appendix.tex, refs.bib).
- `experiments/` - self-contained Python scripts reproducing every experiment (Exp A-J, D2 VGG, D10 ResNet, D11 federated, etc.), plus the generated figures and result logs.

## Requirements

Python 3.12, PyTorch 2.2 (CPU), torchvision 0.17, numpy 1.26.

## Reproducing

Each `exp_*.py` is self-contained. Examples:

    python experiments/exp_full_mnist.py      # full-MNIST memory ablation
    python experiments/exp_d3_stat.py         # statistical test
    python experiments/exp_d11_federated.py   # federated non-IID

Results are written to `experiments/*.txt` and figures to `experiments/fig*.png`.
