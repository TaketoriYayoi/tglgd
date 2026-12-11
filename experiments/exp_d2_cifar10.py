"""
Exp D2: Ordering consistency on CIFAR-10 with small CNN (no BatchNorm).

Tests whether C(alpha,M) ∝ S_M^(α)² ordering holds on CIFAR-10,
i.e., larger S_M → larger time-averaged squared gradient norm.

Architecture: 2-layer CNN (no BN) + FC head, ~50k params.
  Conv(3->16, 3x3, ReLU) -> MaxPool -> Conv(16->32, 3x3, ReLU) -> MaxPool
  -> Flatten -> FC(32*6*6=1152, 10)

Fast protocol: 5 epochs, batch=256, eta=0.01 (conservative).
Configs: SGD, TGLGD alpha in {0.5, 0.9} x M in {5, 10}.

Output: figD2_cifar10_ordering.png, rank correlation with S_M^2.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from scipy.stats import spearmanr
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# ── GL weights ────────────────────────────────────────────────────────────────

def gl_weights(alpha, M):
    w = np.zeros(M + 1)
    w[0] = 1.0
    for k in range(1, M + 1):
        w[k] = w[k-1] * (k - 1 - alpha) / k
    return w

def SM(alpha, M):
    return float(np.sum(np.abs(gl_weights(alpha, M))))

# ── Small CNN (no BN) ─────────────────────────────────────────────────────────

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 32->16
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 16->8
        )
        self.classifier = nn.Linear(32 * 8 * 8, 10)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.view(x.size(0), -1))

# ── TGLGD optimizer ───────────────────────────────────────────────────────────

class TGLGDOptimizer:
    def __init__(self, params, eta, alpha, M):
        self.params = list(params)
        self.eta = eta
        self.alpha = alpha
        self.M = M
        self.w = gl_weights(alpha, M)
        self.history = []  # list of gradient snapshots (oldest last)

    def step(self, current_grads):
        self.history.insert(0, [g.clone() for g in current_grads])
        if len(self.history) > self.M + 1:
            self.history.pop()

        with torch.no_grad():
            for i, p in enumerate(self.params):
                update = torch.zeros_like(p)
                for k, snap in enumerate(self.history):
                    if k < len(self.w):
                        update += self.w[k] * snap[i]
                p -= self.eta * update

# ── Training loop ─────────────────────────────────────────────────────────────

def get_grads(model):
    return [p.grad.clone() if p.grad is not None else torch.zeros_like(p)
            for p in model.parameters()]

def grad_norm_sq(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.norm().item() ** 2
    return total

def train_config(config_name, alpha, M, eta, loader, n_epochs, device):
    torch.manual_seed(42)
    model = SmallCNN().to(device)
    criterion = nn.CrossEntropyLoss()

    use_tglgd = (alpha is not None)
    if use_tglgd:
        opt_obj = TGLGDOptimizer(model.parameters(), eta, alpha, M)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=eta)

    grad_norms_sq = []
    steps = 0

    for epoch in range(n_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if use_tglgd:
                model.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                grads = get_grads(model)
                gnorm2 = sum(g.norm().item()**2 for g in grads)
                opt_obj.step(grads)
            else:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                gnorm2 = grad_norm_sq(model)
                optimizer.step()
            grad_norms_sq.append(gnorm2)
            steps += 1

    avg_gnorm_sq = float(np.mean(grad_norms_sq))
    print(f"  {config_name:20s}: avg ||grad L||^2={avg_gnorm_sq:.4f}, "
          f"SM={SM(alpha,M) if alpha else 1.0:.4f}")
    return avg_gnorm_sq

# ── Main ──────────────────────────────────────────────────────────────────────

device = torch.device('cpu')

tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
dataset = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=tf)
# Use first 10000 samples for speed
subset = torch.utils.data.Subset(dataset, range(10000))
loader = DataLoader(subset, batch_size=256, shuffle=True)

ETA = 0.01
N_EPOCHS = 5

CONFIGS = [
    ('SGD',                None,  0),
    ('TGLGD α=0.5 M=5',   0.5,   5),
    ('TGLGD α=0.5 M=10',  0.5,  10),
    ('TGLGD α=0.9 M=5',   0.9,   5),
    ('TGLGD α=0.9 M=10',  0.9,  10),
]

print(f"Exp D2: CIFAR-10 ordering, eta={ETA}, epochs={N_EPOCHS}, n=10000 samples")
print(f"{'Config':<22} {'SM':>6} {'SM2':>8}")
for name, alpha, M in CONFIGS:
    sm = SM(alpha, M) if alpha else 1.0
    print(f"  {name:<20} {sm:6.4f} {sm**2:8.4f}")

print()
results = {}
for name, alpha, M in CONFIGS:
    avg = train_config(name, alpha, M, ETA, loader, N_EPOCHS, device)
    results[name] = (alpha, M, avg)

# ── Rank correlation with S_M² ────────────────────────────────────────────────
sm_sq_vals = []
gnorm_vals = []
labels = []
for name, (alpha, M, avg) in results.items():
    sm = SM(alpha, M) if alpha else 1.0
    sm_sq_vals.append(sm**2)
    gnorm_vals.append(avg)
    labels.append(name)

rho, pval = spearmanr(sm_sq_vals, gnorm_vals)
print(f"\nSpearman rank correlation (S_M² vs avg ||grad L||^2): ρ={rho:.3f}, p={pval:.4f}")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
colors = ['black', 'steelblue', 'steelblue', 'darkorange', 'darkorange']
markers = ['o', 's', 'D', 's', 'D']
for i, (name, sm2, gn) in enumerate(zip(labels, sm_sq_vals, gnorm_vals)):
    ax.scatter(sm2, gn, color=colors[i], marker=markers[i], s=80, zorder=3)
    ax.annotate(name, (sm2, gn), textcoords='offset points',
                xytext=(6, 3), fontsize=8)

ax.set_xlabel(r'$S_M^{(\alpha)2}$', fontsize=12)
ax.set_ylabel(r'Average $\|\nabla L\|^2$ over training', fontsize=11)
ax.set_title(f'Exp D2: CIFAR-10 ordering (CNN, no BN)\n'
             f'Spearman ρ={rho:.3f} (p={pval:.4f})', fontsize=11)
ax.grid(True, alpha=0.3)
fig.tight_layout()
outpath = os.path.join(os.path.dirname(__file__), 'figD2_cifar10_ordering.png')
fig.savefig(outpath, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Saved {outpath}")

print("\n=== Summary ===")
print(f"{'Config':<22} {'SM2':>8} {'avg gnorm2':>14}")
for name, (alpha, M, avg) in results.items():
    sm = SM(alpha, M) if alpha else 1.0
    print(f"  {name:<20} {sm**2:8.4f} {avg:14.4f}")
print(f"\nSpearman ρ = {rho:.3f} (p = {pval:.4f})")
print("Prediction: ρ > 0 (larger S_M² → larger avg gradient norm)")
