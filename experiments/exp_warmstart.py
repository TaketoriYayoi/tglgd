import numpy as np, os
import torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
N_EPOCHS, N_TRAIN, N_TEST, BATCH = 10, 5000, 2000, 256
SEEDS = [42, 7, 123]
ETA, ALPHA, M_VAL = 0.01, 0.9, 5

def gl_weights(alpha, M):
    w = np.zeros(M+1); w[0] = 1.0
    for k in range(1, M+1): w[k] = w[k-1]*(k-1-alpha)/k
    return w
W = gl_weights(ALPHA, M_VAL)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(784,128), nn.ReLU(), nn.Linear(128,64), nn.ReLU(), nn.Linear(64,10))
    def forward(self, x): return self.net(x.view(x.size(0), -1))

class FilterOpt:
    def __init__(self, params, eta, phi, zero_pad):
        self.params = list(params); self.eta = eta; self.phi = np.asarray(phi, dtype=np.float64)
        self.zero_pad = zero_pad; self.history = []
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
    def step(self):
        grads = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]
        if self.zero_pad and not self.history:
            self.history = [[g.clone() for g in grads] for _ in range(M_VAL+1)]   # M+1 snapshots of first gradient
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
            xb, yb = xb.to('cpu'), yb.to('cpu'); c += (model(xb).argmax(1)==yb).sum().item(); t += yb.size(0)
    return c/t

def run_one(zero_pad, seed, tr_ld, te_ld):
    torch.manual_seed(seed); model = MLP(); crit = nn.CrossEntropyLoss(); opt = FilterOpt(model.parameters(), ETA, W, zero_pad)
    accs = []
    for ep in range(N_EPOCHS):
        model.train()
        for xb, yb in tr_ld:
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
        accs.append(evaluate(model, te_ld))
    return accs

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
ftr = datasets.MNIST(DATA_DIR, train=True, download=False, transform=tf)
fte = datasets.MNIST(DATA_DIR, train=False, download=False, transform=tf)
rng = np.random.default_rng(0); tri = rng.choice(len(ftr), N_TRAIN, replace=False); tei = rng.choice(len(fte), N_TEST, replace=False)
tr_ld = DataLoader(Subset(ftr, tri), batch_size=BATCH, shuffle=True)
te_ld = DataLoader(Subset(fte, tei), batch_size=512, shuffle=False)

for name, zp in [("partial-window (code)", False), ("zero-padding (Alg.1)", True)]:
    fa = np.array([run_one(zp, s, tr_ld, te_ld)[-1] for s in SEEDS])
    print(f"{name:<26} final={fa.mean():.4f}+-{fa.std():.4f}  ({fa[0]:.4f},{fa[1]:.4f},{fa[2]:.4f})")
