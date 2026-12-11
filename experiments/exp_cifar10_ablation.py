import numpy as np, os
import torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_EPOCHS, N_TRAIN, N_TEST, BATCH = 10, 5000, 2000, 256
SEEDS = [42, 7, 123]
ETA, ALPHA, M_VAL = 0.01, 0.9, 5
BETA = 0.9
IN_DIM = 3*32*32

def gl_weights(alpha, M):
    w = np.zeros(M+1); w[0] = 1.0
    for k in range(1, M+1): w[k] = w[k-1]*(k-1-alpha)/k
    return w
W_GL = gl_weights(ALPHA, M_VAL); SM = float(np.abs(W_GL).sum()); ETA_EQ = ETA/(2.0-SM)
EMA_DEN = 1 - BETA**(M_VAL+1)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(IN_DIM,256), nn.ReLU(), nn.Linear(256,128), nn.ReLU(), nn.Linear(128,10))
    def forward(self, x): return self.net(x.view(x.size(0), -1))

class FilterOpt:
    def __init__(self, params, eta, phi):
        self.params = list(params); self.eta = eta; self.phi = np.asarray(phi, dtype=np.float64); self.history = []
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

def evaluate(model, loader):
    model.eval(); c = t = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            c += (model(xb).argmax(1) == yb).sum().item(); t += yb.size(0)
    return c/t

def run_one(make_opt, seed, tr_ld, te_ld):
    torch.manual_seed(seed); model = MLP().to(DEVICE); crit = nn.CrossEntropyLoss(); opt = make_opt(model)
    accs = []
    for ep in range(N_EPOCHS):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
        accs.append(evaluate(model, te_ld))
    return accs

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616))])
ftr = datasets.CIFAR10(DATA_DIR, train=True,  download=False, transform=tf)
fte = datasets.CIFAR10(DATA_DIR, train=False, download=False, transform=tf)
rng = np.random.default_rng(0)
tri = rng.choice(len(ftr), N_TRAIN, replace=False); tei = rng.choice(len(fte), N_TEST, replace=False)
tr_ld = DataLoader(Subset(ftr, tri), batch_size=BATCH, shuffle=True)
te_ld = DataLoader(Subset(fte, tei), batch_size=512, shuffle=False)

CONFIGS = [
    ("SGD",               lambda m: torch.optim.SGD(m.parameters(), lr=ETA)),
    ("TGLGD nominal",     lambda m: FilterOpt(m.parameters(), ETA, W_GL)),
    ("TGLGD equal-eff",   lambda m: FilterOpt(m.parameters(), ETA_EQ, W_GL)),
    ("Uniform (pos,DC=1)",lambda m: FilterOpt(m.parameters(), ETA, np.ones(M_VAL+1)/(M_VAL+1))),
    ("EMA (pos,DC=1)",    lambda m: FilterOpt(m.parameters(), ETA, (1-BETA)*BETA**np.arange(M_VAL+1)/EMA_DEN)),
    ("Adam",              lambda m: torch.optim.Adam(m.parameters(), lr=1e-3)),
]

print(f"device={DEVICE} SM={SM:.4f} ETA_EQ={ETA_EQ:.4f}")
res = {}
for label, make_opt in CONFIGS:
    runs = [run_one(make_opt, s, tr_ld, te_ld) for s in SEEDS]
    fa = np.array([r[-1] for r in runs]); pk = np.array([max(r) for r in runs])
    res[label] = (fa.mean(), fa.std(), pk.mean())
    print(f"  {label:<22} final={fa.mean():.4f}+-{fa.std():.4f} peak={pk.mean():.4f}")

lines = ["CIFAR-10 memory ablation  alpha=%.1f M=%d SM=%.4f seeds=%s  (MLP %d-256-128-10, %d train)"%(ALPHA,M_VAL,SM,SEEDS,IN_DIM,N_TRAIN),
         "%-22s %14s %10s" % ("Config","Final acc","Peak acc")]
for label, _ in CONFIGS:
    fa, fas, pk = res[label]
    lines.append("  %-20s %8.4f+-%.4f %8.4f" % (label, fa, fas, pk))
out = "\n".join(lines)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_cifar10_ablation.txt'), 'w') as f:
    f.write(out + "\n")
print("\n" + out)
