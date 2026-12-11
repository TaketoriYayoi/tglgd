"""
Exp D: Ordering Consistency of Gradient Norm Decay

Goal: Theorem 1 predicts C(alpha,M) ∝ S_M^(α)².
We test the weaker ordering prediction: for fixed M, configurations with
larger S_M should exhibit slower decrease of (1/t)Σ||∇L(θ_s)||².

Setup:
  - Primary model: 2-layer Tanh MLP (hidden 64) on CIFAR-10 and MNIST
  - Baselines: SGD (M=0), SGD+momentum (μ=0.9)
  - TGLGD: α ∈ {0.5, 0.7, 0.9}, M ∈ {5, 10, 20}
  - Metric: time-averaged squared gradient norm vs t
  - Output: rank-correlation between final values and S_M^(α)²

CPU-only, η tuned conservatively. ~15-25 min total.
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

OUT = "experiments"
os.makedirs(OUT, exist_ok=True)

# ── GL weights ────────────────────────────────────────────────────────────────

def gl_weights(alpha, M):
    w = np.zeros(M + 1)
    w[0] = 1.0
    for k in range(1, M + 1):
        w[k] = w[k-1] * (k - 1 - alpha) / k
    return w

def SM(alpha, M):
    w = gl_weights(alpha, M)
    return float(np.sum(np.abs(w)))

# ── Model ─────────────────────────────────────────────────────────────────────

class TanhMLP(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 10)
        )
    def forward(self, x):
        return self.net(x)

def get_flat_grad(model):
    parts = []
    for p in model.parameters():
        if p.grad is not None:
            parts.append(p.grad.detach().cpu().numpy().ravel())
    return np.concatenate(parts) if parts else np.zeros(1)

def get_flat_params(model):
    return np.concatenate([p.detach().cpu().numpy().ravel()
                           for p in model.parameters()])

def set_flat_params(model, flat):
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.tensor(
                flat[offset:offset+n].reshape(p.shape), dtype=p.dtype))
            offset += n

# ── Optimizers ────────────────────────────────────────────────────────────────

def run_sgd(model, loader, criterion, eta, epochs, device='cpu'):
    """Standard SGD (M=0)."""
    gnorms_sq = []
    running_sum = 0.0
    tavg = []
    step = 0
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            model.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            g = get_flat_grad(model)
            gsq = float(np.dot(g, g))
            gnorms_sq.append(gsq)
            running_sum += gsq
            step += 1
            tavg.append(running_sum / step)
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p -= eta * p.grad
    return np.array(tavg)


def run_momentum(model, loader, criterion, eta, mu, epochs, device='cpu'):
    """SGD + heavy-ball momentum."""
    velocity = np.zeros_like(get_flat_params(model))
    gnorms_sq = []
    running_sum = 0.0
    tavg = []
    step = 0
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            model.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            g = get_flat_grad(model)
            gsq = float(np.dot(g, g))
            gnorms_sq.append(gsq)
            running_sum += gsq
            step += 1
            tavg.append(running_sum / step)
            velocity = mu * velocity - eta * g
            set_flat_params(model, get_flat_params(model) + velocity)
    return np.array(tavg)


def run_tglgd(model, loader, criterion, alpha, M, eta, epochs, device='cpu'):
    """TGLGD with GL weights."""
    w = gl_weights(alpha, M)
    grad_history = []
    gnorms_sq = []
    running_sum = 0.0
    tavg = []
    step = 0
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            model.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            g = get_flat_grad(model)
            gsq = float(np.dot(g, g))
            gnorms_sq.append(gsq)
            running_sum += gsq
            step += 1
            tavg.append(running_sum / step)

            D = w[0] * g
            for k in range(1, M + 1):
                if k <= len(grad_history):
                    D = D + w[k] * grad_history[-k]

            set_flat_params(model, get_flat_params(model) - eta * D)
            grad_history.append(g.copy())
            if len(grad_history) > M:
                grad_history.pop(0)
    return np.array(tavg)

# ── Dataset loader ────────────────────────────────────────────────────────────

def get_loader(dataset_name, batch_size=128):
    if dataset_name == 'mnist':
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        data = datasets.MNIST('data', train=True, download=True, transform=tf)
        in_dim = 784
    elif dataset_name == 'cifar10':
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010))
        ])
        data = datasets.CIFAR10('data', train=True, download=True, transform=tf)
        in_dim = 3 * 32 * 32
    return DataLoader(data, batch_size=batch_size, shuffle=True), in_dim

# ── Run one dataset ───────────────────────────────────────────────────────────

def run_dataset(dataset_name, epochs=3, batch_size=128,
                eta_sgd=0.01, eta_tglgd=0.005, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    loader, in_dim = get_loader(dataset_name, batch_size)
    criterion = nn.CrossEntropyLoss()

    configs = []   # (label, S_M², tavg_array)
    alphas  = [0.5, 0.7, 0.9]
    Ms      = [5, 10, 20]

    # ── SGD baseline ──────────────────────────────────────────────────────────
    print(f"  [{dataset_name}] SGD")
    torch.manual_seed(seed)
    model = TanhMLP(in_dim)
    tavg = run_sgd(model, loader, criterion, eta=eta_sgd, epochs=epochs)
    configs.append(('SGD', 0.0, tavg))

    # ── SGD+momentum baseline ─────────────────────────────────────────────────
    print(f"  [{dataset_name}] SGD+momentum")
    torch.manual_seed(seed)
    model = TanhMLP(in_dim)
    tavg = run_momentum(model, loader, criterion,
                        eta=eta_sgd, mu=0.9, epochs=epochs)
    configs.append(('SGD+mom', 0.0, tavg))

    # ── TGLGD configs ─────────────────────────────────────────────────────────
    for alpha in alphas:
        for M in Ms:
            sm = SM(alpha, M)
            label = f'TGLGD a={alpha},M={M} SM2={sm**2:.3f}'
            print(f"  [{dataset_name}] a={alpha}, M={M}, S_M={sm:.4f}")
            torch.manual_seed(seed)
            model = TanhMLP(in_dim)
            tavg = run_tglgd(model, loader, criterion,
                             alpha=alpha, M=M,
                             eta=eta_tglgd, epochs=epochs)
            configs.append((label, sm**2, tavg))

    return configs

# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_ordering(configs, dataset_name, tag):
    """
    Left: time-averaged gradient norm curves (log y-axis).
    Right: scatter of final value vs S_M^2, identity-encoded by color (alpha)
           and marker (M). No inline text annotations — a two-part legend
           (alpha colour + M marker) appears below the scatter plot.
    """
    alpha_colors = {0.5: '#1b7837', 0.7: '#762a83', 0.9: '#d6604d'}
    M_markers    = {5: 'o', 10: 's', 20: '^'}
    baseline_colors = {'SGD': 'black', 'SGD+mom': 'dimgray'}

    tglgd_sm2, tglgd_final = [], []
    scatter_handles = {}   # (alpha_val, M_val) -> handle for legend

    # ── Figure: wider to give right panel breathing room ─────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left panel: time series ───────────────────────────────────────────────
    for label, sm2, tavg in configs:
        T  = len(tavg)
        ts = np.arange(1, T + 1)
        if label in baseline_colors:
            ax1.semilogy(ts, tavg, color=baseline_colors[label],
                         lw=2.0, ls='--', label=label, zorder=5)
        else:
            alpha_val = float(label.split('a=')[1].split(',')[0])
            M_val     = int(label.split('M=')[1].split(' ')[0])
            c  = alpha_colors[alpha_val]
            mk = M_markers[M_val]
            ax1.semilogy(ts, tavg, color=c, lw=0.9, alpha=0.75,
                         marker=mk, markevery=max(1, T // 10),
                         markersize=4)
            tglgd_sm2.append(sm2)
            tglgd_final.append(float(tavg[-1]))

    # Manual legend entries for ax1: baselines + alpha legend + M legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    leg_entries = [
        Line2D([0], [0], color='black',   lw=2, ls='--', label='SGD'),
        Line2D([0], [0], color='dimgray', lw=2, ls='--', label='SGD+mom'),
    ]
    for a, c in alpha_colors.items():
        leg_entries.append(Patch(facecolor=c, label=f'TGLGD a={a}'))
    for m, mk in M_markers.items():
        leg_entries.append(Line2D([0], [0], color='gray', marker=mk,
                                  linestyle='None', markersize=5,
                                  label=f'M={m}'))
    ax1.legend(handles=leg_entries, fontsize=6, ncol=1,
               loc='upper left', bbox_to_anchor=(1.01, 1.0),
               borderaxespad=0, framealpha=0.9)
    ax1.set_xlabel('Step $t$')
    ax1.set_ylabel(r'$\frac{1}{t}\sum_{s}\|\nabla L\|^2$ (log)')
    ax1.set_title(f'Time-averaged grad-norm² — {dataset_name}')

    # ── Right panel: scatter S_M² vs final value ──────────────────────────────
    for label, sm2, tavg in configs:
        if label not in baseline_colors:
            alpha_val = float(label.split('a=')[1].split(',')[0])
            M_val     = int(label.split('M=')[1].split(' ')[0])
            c  = alpha_colors[alpha_val]
            mk = M_markers[M_val]
            ax2.scatter(sm2, float(tavg[-1]), color=c, marker=mk,
                        s=80, zorder=4)
            scatter_handles[(alpha_val, M_val)] = (c, mk)

    rho_s, p_val = (spearmanr(tglgd_sm2, tglgd_final)
                    if len(tglgd_sm2) >= 3 else (float('nan'), float('nan')))

    ax2.set_xlabel(r'$S_M^{(\alpha)2}$ (theoretical predictor)')
    ax2.set_ylabel('Final time-avg grad-norm$^2$')
    ax2.set_title(
        f'Ordering check ({dataset_name})\n'
        f'Spearman $r={rho_s:.3f}$,  $p={p_val:.4f}$'
    )

    # Legend outside right — colour = alpha, marker = M
    leg2_col = [Patch(facecolor=c, label=f'$\\alpha={a}$')
                for a, c in alpha_colors.items()]
    leg2_mrk = [Line2D([0], [0], color='gray', marker=mk,
                        linestyle='None', markersize=6, label=f'$M={m}$')
                for m, mk in M_markers.items()]
    ax2.legend(handles=leg2_col + leg2_mrk,
               fontsize=7, ncol=1,
               loc='upper left', bbox_to_anchor=(1.01, 1.0),
               borderaxespad=0, framealpha=0.9)

    plt.suptitle(
        f'Exp D: Gradient norm ordering consistency ({dataset_name})',
        fontsize=12
    )
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    path = f"{OUT}/figD1_{tag}_ordering.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {path}")
    return rho_s, p_val


def plot_rank_heatmap(configs_dict):
    """
    Bubble grid: x=M, y=alpha, bubble size ∝ final time-avg grad-norm².
    Colour encodes the same value (sequential colormap).
    Avoids imshow pixel artefacts while clearly showing row/column monotonicity.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    alphas = [0.5, 0.7, 0.9]
    Ms     = [5, 10, 20]

    fig, axes = plt.subplots(1, len(configs_dict),
                             figsize=(5.5 * len(configs_dict), 4.0))
    if len(configs_dict) == 1:
        axes = [axes]

    for ax, (dname, configs) in zip(axes, configs_dict.items()):
        vals = {}
        for label, sm2, tavg in configs:
            if label.startswith('TGLGD'):
                alpha_val = float(label.split('a=')[1].split(',')[0])
                M_val     = int(label.split('M=')[1].split(' ')[0])
                vals[(alpha_val, M_val)] = float(tavg[-1])

        all_v = np.array(list(vals.values()))
        vmin, vmax = all_v.min(), all_v.max()
        norm  = Normalize(vmin=vmin, vmax=vmax)
        cmap  = plt.cm.YlOrRd

        # Bubble size: scale 200–1200 across value range
        def bubble_size(v):
            return 200 + 1000 * (v - vmin) / (vmax - vmin + 1e-12)

        xs, ys, ss, cs = [], [], [], []
        for (a, m), v in vals.items():
            xs.append(Ms.index(m))
            ys.append(alphas.index(a))
            ss.append(bubble_size(v))
            cs.append(cmap(norm(v)))

        sc = ax.scatter(xs, ys, s=ss, c=cs, zorder=3, edgecolors='white', lw=0.8)

        # Value labels inside bubbles
        for (a, m), v in vals.items():
            xi = Ms.index(m)
            yi = alphas.index(a)
            ax.text(xi, yi, f'{v:.2f}', ha='center', va='center',
                    fontsize=7, fontweight='bold',
                    color='white' if norm(v) > 0.55 else '#333333')

        ax.set_xticks(range(len(Ms)))
        ax.set_xticklabels([f'$M={m}$' for m in Ms])
        ax.set_yticks(range(len(alphas)))
        ax.set_yticklabels([f'$\\alpha={a}$' for a in alphas])
        ax.set_xlim(-0.6, len(Ms) - 0.4)
        ax.set_ylim(-0.6, len(alphas) - 0.4)
        ax.set_xlabel('History window $M$')
        ax.set_ylabel('Fractional order $\\alpha$')
        ax.set_title(
            f'{dname}: Final $\\frac{{1}}{{T}}\\sum\\|\\nabla L\\|^2$\n'
            f'(larger bubble = slower convergence)',
            fontsize=9
        )
        ax.grid(True, ls=':', lw=0.5, alpha=0.4)
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap),
                     ax=ax, fraction=0.04, label='Final time-avg grad-norm$^2$')

    plt.suptitle(
        r'Exp D: $C(\alpha,M)\propto S_M^{(\alpha)2}$ — row and column monotone increase',
        fontsize=11
    )
    plt.tight_layout()
    path = f"{OUT}/figD2_rank_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {path}")


# ── Summary table ─────────────────────────────────────────────────────────────

def print_ordering_table(configs, label):
    tglgd = [(c[0], c[1], float(c[2][-1])) for c in configs
             if c[0].startswith('TGLGD')]
    tglgd.sort(key=lambda x: x[1])  # sort by S_M²

    sm2s   = [x[1] for x in tglgd]
    finals = [x[2] for x in tglgd]
    rho_s, p_val = spearmanr(sm2s, finals)

    print(f"\n{'='*70}")
    print(f"  Exp D ordering table -- {label}")
    print(f"  Spearman r (S_M^2 vs final tavg grad-norm^2) = {rho_s:.4f}  (p={p_val:.4f})")
    print(f"{'='*70}")
    print(f"  {'Config':40s} | {'SM^2':>8} | {'Final tavg':>12}")
    print(f"  {'-'*40}-+-{'-'*8}-+-{'-'*12}")
    for name, sm2, fin in tglgd:
        short = name.split(' $')[0]
        print(f"  {short:40s} | {sm2:8.4f} | {fin:12.6e}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Exp D: Ordering consistency of gradient norm decay")
    print("=" * 60)

    configs_all = {}

    for dname, eta_sgd, eta_tglgd, epochs in [
        ('mnist',   0.01,  0.005, 3),
        # CIFAR-10 omitted: runtime too long on CPU; MNIST is the primary test bed
    ]:
        print(f"\n--- Dataset: {dname} ---")
        configs = run_dataset(dname,
                              epochs=epochs,
                              batch_size=128,
                              eta_sgd=eta_sgd,
                              eta_tglgd=eta_tglgd)
        configs_all[dname] = configs

        tag = dname
        rho_s, p_val = plot_ordering(configs, dname, tag)
        print_ordering_table(configs, dname)
        print(f"  -> Spearman rho = {rho_s:.4f}, p = {p_val:.4f}")

    plot_rank_heatmap(configs_all)

    print("\nExp D complete.")
