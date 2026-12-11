import numpy as np, os, torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
E,B=10,256; SEEDS=[42,7,123,0,1]; ADAM_LR=1e-3; MOM_ETA=0.01; ALPHA=0.9; M=5; BETA=0.9
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
W=glw(ALPHA,M); ABSW=np.abs(W)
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
trl=DataLoader(ftr,batch_size=B,shuffle=True); tel=DataLoader(fte,batch_size=512,shuffle=False)
CFG=[("Adam", lambda m: torch.optim.Adam(m.parameters(),lr=ADAM_LR)),
     ("R-L raw + momentum", lambda m: FilterMomentum(m.parameters(),MOM_ETA,ABSW,BETA))]
print('D3 statistical (5 seeds, per-seed)', flush=True)
allv={}
for lbl,mk in CFG:
    vals=[run1(mk,s,trl,tel) for s in SEEDS]
    allv[lbl]=vals
    print('%-20s per-seed: %s  mean=%.4f std=%.4f'%(lbl, ' '.join('%.4f'%v for v in vals), float(np.mean(vals)), float(np.std(vals))), flush=True)
# paired test
a=np.array(allv['Adam']); b=np.array(allv['R-L raw + momentum']); d=b-a
from math import sqrt
t=d.mean()/(d.std(ddof=1)/sqrt(len(d)))
print('paired diff per-seed:', ' '.join('%.4f'%x for x in d))
print('paired t=%.3f (n=%d)'%(t,len(d)), flush=True)
# bootstrap CI
rng=np.random.default_rng(0); bs=[]
for _ in range(100000):
    idx=rng.integers(0,len(d),len(d)); bs.append(d[idx].mean())
bs=np.array(bs); lo,hi=np.percentile(bs,[2.5,97.5])
print('bootstrap 95%% CI of diff: [%.4f, %.4f]'%(lo,hi), flush=True)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'exp_d3_stat.txt'),'w').write('D3 statistical\nAdam per-seed: %s\nR-L+mom per-seed: %s\npaired t=%.3f\nbootstrap CI [%.4f, %.4f]\n'%(' '.join('%.4f'%v for v in a),' '.join('%.4f'%v for v in b),t,lo,hi))
print('SAVED', flush=True)
