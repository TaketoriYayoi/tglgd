"""
Exp F: Equal effective step size comparison.

For each (alpha, M), set the nominal learning rate so that the
effective step eta*(2 - S_M) equals the SGD baseline step.
This isolates the effect of GL fractional memory from step-size compression.

Two panels:
  Left : time-averaged squared gradient norm vs step (equal effective step)
  Right: final-iterate values vs S_M^2 (should now show less extreme ordering)
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import product

# ── reproducibility ──────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# ── GL weights ────────────────────────────────────────────────────────────────
def gl_weights(alpha, M):
    w = [1.0]
    for k in range(1, M + 1):
        w.append(w[-1] * (1.0 - (1.0 + alpha) / k))
    return np.array(w)

def SM(alpha, M):
    return float(np.sum(np.abs(gl_weights(alpha, M))))

# ── MLP (same as Exp D) ───────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 64), nn.Tanh(),
            nn.Linear(64, 10)
        )
    def forward(self, x):
        return self.net(x.view(x.size(0), -1))

# ── MNIST loader ──────────────────────────────────────────────────────────────
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([transforms.ToTensor(),
                                 transforms.Normalize((0.1307,),(0.3081,))])
train_data = datasets.MNIST('data', train=True, download=True, transform=transform)
loader     = DataLoader(train_data, batch_size=256, shuffle=True)

# ── TGLGD step ────────────────────────────────────────────────────────────────
def tglgd_step(params, grad_history, w, eta):
    """params: list of tensors; grad_history: list of grad snapshots (len M+1)."""
    with torch.no_grad():
        for i, p in enumerate(params):
            update = sum(w[k] * grad_history[k][i] for k in range(len(w)))
            p -= eta * update

def clone_grads(model):
    return [p.grad.detach().clone() if p.grad is not None
            else torch.zeros_like(p) for p in model.parameters()]

# ── training loop ─────────────────────────────────────────────────────────────
def run(alpha, M, eta_nom, T=2000, seed=0):
    torch.manual_seed(seed)
    model = MLP()
    criterion = nn.CrossEntropyLoss()
    w = gl_weights(alpha, M)
    params = list(model.parameters())

    # initialise history with zero gradients
    grad_history = [[torch.zeros_like(p) for p in params]] * (M + 1)

    grad_norms_sq = []
    data_iter = iter(loader)

    for t in range(T):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)

        model.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        g = clone_grads(model)
        gnorm2 = sum((gg ** 2).sum().item() for gg in g)
        grad_norms_sq.append(gnorm2)

        # rotate history: index 0 = current, 1 = t-1, ...
        grad_history = [g] + grad_history[:M]
        tglgd_step(params, grad_history, w, eta_nom)

    # time-averaged
    cum = np.cumsum(grad_norms_sq)
    tavg = cum / (np.arange(1, T + 1))
    return tavg

def run_sgd(eta, T=2000, seed=0):
    torch.manual_seed(seed)
    model = MLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=eta)
    grad_norms_sq = []
    data_iter = iter(loader)
    for t in range(T):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        gnorm2 = sum((p.grad ** 2).sum().item() for p in model.parameters()
                     if p.grad is not None)
        grad_norms_sq.append(gnorm2)
        optimizer.step()
    cum = np.cumsum(grad_norms_sq)
    return cum / (np.arange(1, T + 1))

# ── experiment config ─────────────────────────────────────────────────────────
ETA_BASE   = 0.05          # SGD nominal step
ALPHAS     = [0.5, 0.7, 0.9]
MS         = [5, 10, 20]
T          = 500

print("Running SGD baseline...")
sgd_curve = run_sgd(ETA_BASE, T=T)
print(f"  SGD final: {sgd_curve[-1]:.4f}")

results_eq   = {}   # equal effective step
sm_vals      = {}

for alpha, M in product(ALPHAS, MS):
    sm = SM(alpha, M)
    eff_factor = 2.0 - sm          # effective step multiplier
    eta_eq  = ETA_BASE / eff_factor   # compensated nominal step

    sm_vals[(alpha, M)] = sm
    key = f'a={alpha},M={M}'
    print(f"Running TGLGD alpha={alpha}, M={M}: SM={sm:.4f}, "
          f"eff_factor={eff_factor:.4f}, eta_eq={eta_eq:.4f}")

    results_eq[key] = run(alpha, M, eta_eq, T=T)
    print(f"  equal-step final: {results_eq[key][-1]:.4f}")

# ── Figure F1: equal-step curves ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax1, ax2 = axes

colors = plt.cm.tab10(np.linspace(0, 0.9, len(ALPHAS) * len(MS)))
steps  = np.arange(1, T + 1)

for idx, (alpha, M) in enumerate(product(ALPHAS, MS)):
    key = f'a={alpha},M={M}'
    sm  = sm_vals[(alpha, M)]
    ax1.semilogy(steps, results_eq[key],
                 color=colors[idx], alpha=0.85,
                 label=f'α={alpha},M={M} SM²={(sm**2):.2f}')

ax1.semilogy(steps, sgd_curve, 'k-', lw=2.5, label='SGD (baseline)')
ax1.set_xlabel('Step $t$')
ax1.set_ylabel(r'$\frac{1}{t}\sum_{s=1}^t\|\nabla L\|^2$')
ax1.set_title('Exp F: Equal effective step size\n(nominal η rescaled by 1/(2−SM))')
ax1.legend(fontsize=7, ncol=2, bbox_to_anchor=(1.01, 1.0), loc='upper left')

# right panel: final value vs SM^2 (equal-step only)
finals_eq = []
sm2_vals  = []
for alpha, M in product(ALPHAS, MS):
    key = f'a={alpha},M={M}'
    sm  = sm_vals[(alpha, M)]
    finals_eq.append(results_eq[key][-1])
    sm2_vals.append(sm ** 2)

ax2.scatter(sm2_vals, finals_eq, marker='o', s=80, label='Equal eff. step', zorder=3)
ax2.axhline(sgd_curve[-1], color='k', ls='--', lw=1.5, label='SGD baseline')
ax2.set_xlabel(r'$S_M^{(\alpha)2}$')
ax2.set_ylabel(r'Final time-avg $\|\nabla L\|^2$')
ax2.set_title('Exp F: Final value vs $S_M^2$ (equal effective step)')
ax2.legend(fontsize=8)

fig.tight_layout(rect=[0, 0, 0.88, 1])
fig.savefig('figF1_equal_step.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("Saved figF1_equal_step.png")

# ── Figure F2: ratio TGLGD/SGD under equal effective step ────────────────────
fig2, ax = plt.subplots(figsize=(8, 5))
labels   = [f'α={a},M={m}' for a, m in product(ALPHAS, MS)]
x        = np.arange(len(labels))
ratio_eq = [f / sgd_curve[-1] for f in finals_eq]

ax.bar(x, ratio_eq, 0.6, label='Equal eff. step')
ax.axhline(1.0, color='k', ls='--', lw=1.2, label='SGD = 1')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
ax.set_ylabel('Final $\\|\\nabla L\\|^2$ / SGD baseline')
ax.set_title('Exp F: TGLGD/SGD ratio (equal effective step)\n'
             '(values > 1 = slower; values ≤ 1 = matched or faster)')
ax.legend()
fig2.tight_layout()
fig2.savefig('figF2_ratio_comparison.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print("Saved figF2_ratio_comparison.png")
