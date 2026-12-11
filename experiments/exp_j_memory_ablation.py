"""
Exp J memory-shape ablation (torch): reproduces Exp J and adds positive-weight
(Uniform / EMA, unit DC gain) baselines to isolate whether the *sign* of GL
weights (negative) rather than "having memory" is what hurts.

Configs:
  SGD               eta=0.01
  TGLGD nominal     eta=0.01,  weights w_k (DC gain 2-S_M ~ 0.024)
  TGLGD equal-eff   eta=0.01/(2-S_M), weights w_k (DC gain 1)
  Uniform (pos,DC=1) eta=0.01, phi_k = 1/(M+1)
  EMA (pos,DC=1)    eta=0.01, phi_k = (1-b) b^k / (1-b^(M+1))
  Adam              lr=1e-3

Note: TGLGD "normalized" (eta=0.01, w_k/(2-S_M)) is algebraically identical to
TGLGD equal-eff (eta/(2-S_M), w_k); it is therefore omitted here.
"""
import numpy as np, os
import torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_EPOCHS, N_TRAIN, N_TEST, BATCH = 10, 5000, 2000, 256
SEEDS = [42, 7, 123]
ETA_SGD, ALPHA, M_VAL = 0.01, 0.9, 5
BETA = 0.9

def gl_weights(alpha, M):
    w = np.zeros(M+1); w[0] = 1.0
    for k in range(1, M+1): w[k] = w[k-1] * (k-1-alpha)/k
    return w
W_GL = gl_weights(ALPHA, M_VAL)
SM = float(np.abs(W_GL).sum())
ETA_EQ = ETA_SGD / (2.0 - SM)
EMA_DEN = 1 - BETA**(M_VAL+1)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784,128), nn.ReLU(), nn.Linear(128,64), nn.ReLU(), nn.Linear(64,10))
    def forward(self, x): return self.net(x.view(x.size(0), -1))

class FilterOpt:
    """theta -= eta * sum_k phi[k] * grad_{t-k}   (phi may be signed)"""
    def __init__(self, params, eta, phi):
        self.params = list(params); self.eta = eta
        self.phi = np.asarray(phi, dtype=np.float64); self.history = []
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
    def step(self):
        grads = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]
        self.history.insert(0, grads)
        if len(self.history) > len(self.phi): self.history.pop()
        with torch.no_grad():
            for i, p in enumerate(self.params):
                upd = torch.zeros_like(p)
                for k, snap in enumerate(self.history):
                    if k < len(self.phi): upd.add_(snap[i], alpha=float(self.phi[k]))
                p.sub_(upd, alpha=self.eta)

def grad_norm_sq(model):
    s = 0.0
    for p in model.parameters():
        if p.grad is not None: s += p.grad.detach().norm().item()**2
    return s

def evaluate(model, loader):
    model.eval(); c = t = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            c += (model(xb).argmax(1) == yb).sum().item(); t += yb.size(0)
    return c/t

def run_one(make_opt, seed, tr_ld, te_ld):
    torch.manual_seed(seed); model = MLP().to(DEVICE); crit = nn.CrossEntropyLoss(); opt = make_opt(model)
    accs, gns = [], []
    for ep in range(N_EPOCHS):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); gns.append(grad_norm_sq(model)); opt.step()
        accs.append(evaluate(model, te_ld))
    return accs, float(np.mean(gns))

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
ftr = datasets.MNIST(DATA_DIR, train=True,  download=True, transform=tf)
fte = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
rng = np.random.default_rng(0)
tri = rng.choice(len(ftr), N_TRAIN, replace=False); tei = rng.choice(len(fte), N_TEST, replace=False)
tr_ld = DataLoader(Subset(ftr, tri), batch_size=BATCH, shuffle=True)
te_ld = DataLoader(Subset(fte, tei), batch_size=512, shuffle=False)

CONFIGS = [
    ("SGD",               lambda m: torch.optim.SGD(m.parameters(), lr=ETA_SGD)),
    ("TGLGD nominal",     lambda m: FilterOpt(m.parameters(), ETA_SGD, W_GL)),
    ("TGLGD equal-eff",   lambda m: FilterOpt(m.parameters(), ETA_EQ,  W_GL)),
    ("Uniform (pos,DC=1)",lambda m: FilterOpt(m.parameters(), ETA_SGD, np.ones(M_VAL+1)/(M_VAL+1))),
    ("EMA (pos,DC=1)",    lambda m: FilterOpt(m.parameters(), ETA_SGD, (1-BETA)*BETA**np.arange(M_VAL+1)/EMA_DEN)),
    ("Adam",              lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)),
]

print(f"device={DEVICE} SM={SM:.4f} ETA_EQ={ETA_EQ:.4f}")
res = {}
for label, make_opt in CONFIGS:
    runs = [run_one(make_opt, s, tr_ld, te_ld) for s in SEEDS]
    fa = np.array([r[0][-1] for r in runs]); pk = np.array([max(r[0]) for r in runs]); gn = np.array([r[1] for r in runs])
    res[label] = (fa.mean(), fa.std(), pk.mean(), gn.mean(), gn.std())
    print(f"  {label:<22} final={fa.mean():.4f}+-{fa.std():.4f} peak={pk.mean():.4f} gnorm2={gn.mean():.2f}+-{gn.std():.2f}")

lines = ["Exp J memory ablation (torch)  alpha=%.1f M=%d SM=%.4f seeds=%s"%(ALPHA,M_VAL,SM,SEEDS),
         "%-22s %14s %10s %14s" % ("Config","Final acc","Peak acc","Avg grad^2")]
for label, _ in CONFIGS:
    fa, fas, pk, gn, gns = res[label]
    lines.append("  %-20s %8.4f+-%.4f %8.4f %8.2f+-%.2f" % (label, fa, fas, pk, gn, gns))
out = "\n".join(lines)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'expJ_memory_ablation.txt'), 'w') as f:
    f.write(out + "\n")
print("\n" + out)
