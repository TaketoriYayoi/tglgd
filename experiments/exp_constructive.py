import numpy as np, os, torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
E, NT, NTE, B = 10, 5000, 2000, 256
SEEDS=[42,7,123]; ETA=0.01; ALPHA=0.9; M=5; BETA=0.9
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
W=glw(ALPHA,M); SM=float(np.abs(W).sum()); ABSW=np.abs(W); ABSWn=ABSW/SM
class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x): return self.net(x.view(x.size(0),-1))
class FilterMomentum:
    def __init__(self,params,eta,phi,beta):
        self.params=list(params); self.eta=eta; self.phi=np.asarray(phi,float); self.beta=beta
        self.h=[]; self.v=[torch.zeros_like(p) for p in self.params]
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
    def step(self):
        gs=[p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]
        self.h.insert(0,gs)
        if len(self.h)>len(self.phi): self.h.pop()
        with torch.no_grad():
            for i,p in enumerate(self.params):
                d=torch.zeros_like(p)
                for k,sn in enumerate(self.h):
                    if k<len(self.phi): d.add_(sn[i],alpha=float(self.phi[k]))
                self.v[i]=self.beta*self.v[i]-self.eta*d; p.add_(self.v[i])
class HeavyBall:
    def __init__(self,params,lr,beta):
        self.params=list(params); self.lr=lr; self.beta=beta; self.v=[torch.zeros_like(p) for p in self.params]
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
    def step(self):
        with torch.no_grad():
            for i,p in enumerate(self.params):
                if p.grad is not None:
                    self.v[i]=self.beta*self.v[i]-self.lr*p.grad; p.add_(self.v[i])
def ev(m,ld):
    m.eval(); c=t=0
    with torch.no_grad():
        for xb,yb in ld: c+=(m(xb).argmax(1)==yb).sum().item(); t+=yb.size(0)
    return c/t
def run1(mk,seed,trl,tel):
    torch.manual_seed(seed); m=MLP(); crit=nn.CrossEntropyLoss(); o=mk(m); accs=[]
    for ep in range(E):
        m.train()
        for xb,yb in trl:
            o.zero_grad(); crit(m(xb),yb).backward(); o.step()
        accs.append(ev(m,tel))
    return accs[-1]
tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.1307,),(0.3081,))])
ftr=datasets.MNIST(DATA_DIR,train=True,download=True,transform=tf); fte=datasets.MNIST(DATA_DIR,train=False,download=True,transform=tf)
rng=np.random.default_rng(0); tri=rng.choice(len(ftr),NT,replace=False); tei=rng.choice(len(fte),NTE,replace=False)
trl=DataLoader(Subset(ftr,tri),batch_size=B,shuffle=True); tel=DataLoader(Subset(fte,tei),batch_size=512,shuffle=False)
CFG=[
 ("SGD",                 lambda m: torch.optim.SGD(m.parameters(),lr=ETA)),
 ("Momentum b=0.9",      lambda m: HeavyBall(m.parameters(),ETA,BETA)),
 ("R-L norm + momentum", lambda m: FilterMomentum(m.parameters(),ETA,ABSWn,BETA)),
 ("R-L raw + momentum",  lambda m: FilterMomentum(m.parameters(),ETA,ABSW,BETA)),
]
for lbl,mk in CFG:
    a=[run1(mk,s,trl,tel) for s in SEEDS]
    print('%-20s %.4f+-%.4f'%(lbl,float(np.mean(a)),float(np.std(a))))
