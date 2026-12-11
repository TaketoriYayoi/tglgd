"""
Exp J (fast version): MNIST MLP -- equal effective step comparison.

Designed to complete in ~2 min on CPU:
  - 10 epochs, 5000-sample subset, batch 256
  - 3 seeds for error bars

Metrics: test accuracy (practitioner) + time-averaged squared gradient norm (theory).

Outputs:
  figJ_mnist_test_acc.png
  expJ_summary.txt   -- copy-paste table for the paper
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_EPOCHS  = 10
N_TRAIN   = 5000   # subset for speed; large enough for meaningful comparison
N_TEST    = 2000
BATCH     = 256
SEEDS     = [42, 7, 123]
ETA_SGD   = 0.01
ALPHA     = 0.9
M_VAL     = 5

# ── GL weights ────────────────────────────────────────────────────────────────

def gl_weights(alpha, M):
    w = np.zeros(M + 1)
    w[0] = 1.0
    for k in range(1, M + 1):
        w[k] = w[k-1] * (k - 1 - alpha) / k
    return w

def partial_sum(alpha, M):
    return float(np.sum(np.abs(gl_weights(alpha, M))))

SM_VAL  = partial_sum(ALPHA, M_VAL)
ETA_EQ  = ETA_SGD / (2.0 - SM_VAL)

# ── MLP ───────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 128), nn.ReLU(),
            nn.Linear(128, 64),  nn.ReLU(),
            nn.Linear(64, 10),
        )
    def forward(self, x):
        return self.net(x.view(x.size(0), -1))

# ── TGLGD ─────────────────────────────────────────────────────────────────────

class TGLGDOptimizer:
    def __init__(self, params, eta, alpha, M):
        self.params = list(params)
        self.eta = eta
        self.w = gl_weights(alpha, M)
        self.M = M
        self.history = []

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        grads = [p.grad.clone() if p.grad is not None else torch.zeros_like(p)
                 for p in self.params]
        self.history.insert(0, grads)
        if len(self.history) > self.M + 1:
            self.history.pop()
        with torch.no_grad():
            for i, p in enumerate(self.params):
                upd = torch.zeros_like(p)
                for k, snap in enumerate(self.history):
                    if k < len(self.w):
                        upd.add_(snap[i], alpha=float(self.w[k]))
                p.sub_(upd, alpha=self.eta)

# ── helpers ───────────────────────────────────────────────────────────────────

def grad_norm_sq(model):
    s = 0.0
    for p in model.parameters():
        if p.grad is not None:
            s += p.grad.detach().norm().item() ** 2
    return s

def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total   += yb.size(0)
    return correct / total

def run_one(make_opt, seed, train_loader, test_loader):
    torch.manual_seed(seed)
    model = MLP().to(DEVICE)
    crit  = nn.CrossEntropyLoss()
    opt   = make_opt(model)
    test_accs = []
    all_gnorms = []
    for ep in range(N_EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            all_gnorms.append(grad_norm_sq(model))
            opt.step()
        test_accs.append(evaluate(model, test_loader))
    return test_accs, float(np.mean(all_gnorms))

# ── data ──────────────────────────────────────────────────────────────────────

tf = transforms.Compose([transforms.ToTensor(),
                          transforms.Normalize((0.1307,), (0.3081,))])
full_train = datasets.MNIST(DATA_DIR, train=True,  download=True, transform=tf)
full_test  = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)

rng = np.random.default_rng(0)
train_idx = rng.choice(len(full_train), N_TRAIN, replace=False)
test_idx  = rng.choice(len(full_test),  N_TEST,  replace=False)

train_loader = DataLoader(Subset(full_train, train_idx), batch_size=BATCH, shuffle=True)
test_loader  = DataLoader(Subset(full_test,  test_idx),  batch_size=512,   shuffle=False)

# ── configs ───────────────────────────────────────────────────────────────────

CONFIGS = [
    ("SGD",             lambda m: torch.optim.SGD(m.parameters(), lr=ETA_SGD)),
    ("TGLGD nominal",   lambda m: TGLGDOptimizer(m.parameters(), ETA_SGD, ALPHA, M_VAL)),
    ("TGLGD equal-eff", lambda m: TGLGDOptimizer(m.parameters(), ETA_EQ,  ALPHA, M_VAL)),
    ("Adam",            lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)),
]

print(f"Exp J  device={DEVICE}  N_train={N_TRAIN}  epochs={N_EPOCHS}")
print(f"  SM={SM_VAL:.4f}  ETA_EQ={ETA_EQ:.4f}")
print()

results = {}
for label, make_opt in CONFIGS:
    accs_runs, gnorm_runs = [], []
    for seed in SEEDS:
        accs, gnorm = run_one(make_opt, seed, train_loader, test_loader)
        accs_runs.append(accs)
        gnorm_runs.append(gnorm)
    acc_arr = np.array(accs_runs)        # (n_seeds, n_epochs)
    results[label] = {
        'acc_mean': acc_arr.mean(0),
        'acc_std':  acc_arr.std(0),
        'final_acc_mean': acc_arr[:, -1].mean(),
        'final_acc_std':  acc_arr[:, -1].std(),
        'peak_acc_mean':  acc_arr.max(1).mean(),
        'gnorm_mean':     np.mean(gnorm_runs),
        'gnorm_std':      np.std(gnorm_runs),
    }
    r = results[label]
    print(f"  {label:<22}  final={r['final_acc_mean']:.4f}±{r['final_acc_std']:.4f}"
          f"  gnorm_sq={r['gnorm_mean']:.2f}±{r['gnorm_std']:.2f}")

# ── summary table ─────────────────────────────────────────────────────────────

lines = [
    f"Exp J summary  (alpha={ALPHA}, M={M_VAL}, SM={SM_VAL:.4f}, "
    f"N_train={N_TRAIN}, epochs={N_EPOCHS}, seeds={SEEDS})\n",
    f"{'Config':<22} {'Final acc':>12} {'Peak acc':>10} {'Avg grad^2':>12}",
    "-" * 60,
]
for label, r in results.items():
    lines.append(
        f"  {label:<20} {r['final_acc_mean']:>8.4f}±{r['final_acc_std']:.4f}"
        f"  {r['peak_acc_mean']:>8.4f}"
        f"  {r['gnorm_mean']:>8.2f}±{r['gnorm_std']:.2f}"
    )
summary = "\n".join(lines)
print("\n" + summary)

out_txt = os.path.join(os.path.dirname(__file__), 'expJ_summary.txt')
with open(out_txt, 'w') as f:
    f.write(summary + "\n")
print(f"Saved {out_txt}")

# ── figure ────────────────────────────────────────────────────────────────────

colors = {'SGD': 'black', 'TGLGD nominal': '#1f77b4',
          'TGLGD equal-eff': '#ff7f0e', 'Adam': '#2ca02c'}
styles = {'SGD': '-', 'TGLGD nominal': '--',
          'TGLGD equal-eff': '-.', 'Adam': ':'}
epochs_x = np.arange(1, N_EPOCHS + 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for label, r in results.items():
    axes[0].plot(epochs_x, r['acc_mean'],
                 color=colors[label], ls=styles[label], lw=1.8, label=label)
    axes[0].fill_between(epochs_x,
                          r['acc_mean'] - r['acc_std'],
                          r['acc_mean'] + r['acc_std'],
                          color=colors[label], alpha=0.12)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Test accuracy')
axes[0].set_title(f'Exp J: MNIST test accuracy  (α={ALPHA}, M={M_VAL})')
axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)

# bar chart of time-averaged squared gradient norm
labels = list(results.keys())
gnorm_means = [results[l]['gnorm_mean'] for l in labels]
gnorm_stds  = [results[l]['gnorm_std']  for l in labels]
bar_colors  = [colors[l] for l in labels]
axes[1].bar(range(len(labels)), gnorm_means, yerr=gnorm_stds,
            color=bar_colors, alpha=0.8, capsize=4)
axes[1].set_xticks(range(len(labels)))
axes[1].set_xticklabels([l.replace(' ', '\n') for l in labels], fontsize=8)
axes[1].set_ylabel('Time-averaged $\\|\\nabla L\\|^2$')
axes[1].set_title('Exp J: Gradient norm² (theory metric)')
axes[1].grid(True, axis='y', alpha=0.3)

fig.tight_layout()
out_fig = os.path.join(os.path.dirname(__file__), 'figJ_mnist_test_acc.png')
fig.savefig(out_fig, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Saved {out_fig}")
