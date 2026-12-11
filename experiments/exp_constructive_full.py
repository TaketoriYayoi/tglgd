import numpy as np, os, torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
E, B = 10, 256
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
def ev(m,ld):
    m.eval(); c=t=0
    with torch.no_grad():
        for xb,yb in ld: c+=(m(xb).argmax(1)==yb).sum().item(); t+=yb.size(0)
    return c/t
def run1(mk,seed,trl,tel):
    torch.manual_seed(seed); m=MLP(); crit=nn.CrossEntropyLoss(); o=mk(m); accs=[]; diverged=False
    for ep in range(E):
        m.train()
        for xb,yb in trl:
            o.zero_grad(); loss=crit(m(xb),yb); loss.backward(); o.step()
            if torch.isnan(loss) or not torch.isfinite(loss): diverged=True; break
        if diverged: break
        accs.append(ev(m,tel))
    if diverged: return float('nan')
    return accs[-1]
tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.1307,),(0.3081,))])
ftr=datasets.MNIST(DATA_DIR,train=True,download=True,transform=tf)
fte=datasets.MNIST(DATA_DIR,train=False,download=True,transform=tf)
trl=DataLoader(ftr,batch_size=B,shuffle=True); tel=DataLoader(fte,batch_size=512,shuffle=False)
CFG=[("R-L norm + momentum", lambda m: FilterMomentum(m.parameters(),ETA,ABSWn,BETA)),
     ("R-L raw + momentum",  lambda m: FilterMomentum(m.parameters(),ETA,ABSW,BETA))]
res={}
print('FULL MNIST constructive (3 seeds) SM=%.4f'%SM, flush=True)
for lbl,mk in CFG:
    a=[run1(mk,s,trl,tel) for s in SEEDS]
    if any(np.isnan(x) for x in a):
        print('%-22s DIVERGED (NaN)'%lbl, flush=True); res[lbl]=('diverged',)
    else:
        print('%-22s %.4f+-%.4f'%(lbl,float(np.mean(a)),float(np.std(a))), flush=True); res[lbl]=(float(np.mean(a)),float(np.std(a)))
lines=['FULL MNIST constructive (3 seeds, 10ep, batch256) SM=%.4f'%SM]
for lbl,_ in CFG:
    lines.append('%-22s %s'%(lbl, ('DIVERGED' if len(res[lbl])==1 else '%.4f+-%.4f'%res[lbl])))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'exp_constructive_full.txt'),'w').write('\n'.join(lines)+'\n')
print('SAVED', flush=True)
