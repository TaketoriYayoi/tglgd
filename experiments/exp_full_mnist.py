import numpy as np, os, torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
E, B = 10, 256
SEEDS = [42, 7, 123, 0, 1]
ETA, ALPHA, M = 0.01, 0.9, 5
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
W=glw(ALPHA,M); SM=float(np.abs(W).sum()); ABSW=np.abs(W); ABSWn=ABSW/SM; ETA_EQ=ETA/(2-SM)
BETA=0.9; EMA_DEN=1-BETA**(M+1)
class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x): return self.net(x.view(x.size(0),-1))
class FilterOpt:
    def __init__(self,params,eta,phi):
        self.params=list(params); self.eta=eta; self.phi=np.asarray(phi,float); self.h=[]
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
    def step(self):
        gs=[p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]
        self.h.insert(0,gs)
        if len(self.h)>len(self.phi): self.h.pop()
        with torch.no_grad():
            for i,p in enumerate(self.params):
                u=torch.zeros_like(p)
                for k,sn in enumerate(self.h):
                    if k<len(self.phi): u.add_(sn[i],alpha=float(self.phi[k]))
                p.sub_(u,alpha=self.eta)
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
ftr=datasets.MNIST(DATA_DIR,train=True,download=True,transform=tf)   # full 60000
fte=datasets.MNIST(DATA_DIR,train=False,download=True,transform=tf)  # full 10000
trl=DataLoader(ftr,batch_size=B,shuffle=True); tel=DataLoader(fte,batch_size=512,shuffle=False)
CFG=[
 ("SGD eta=0.01",        lambda m: torch.optim.SGD(m.parameters(),lr=ETA)),
 ("SGD eta=0.02",        lambda m: torch.optim.SGD(m.parameters(),lr=0.02)),
 ("GL nominal",          lambda m: FilterOpt(m.parameters(),ETA,W)),
 ("GL equal-eff",        lambda m: FilterOpt(m.parameters(),ETA_EQ,W)),
 ("R-L raw",             lambda m: FilterOpt(m.parameters(),ETA,ABSW)),
 ("R-L norm",            lambda m: FilterOpt(m.parameters(),ETA,ABSWn)),
 ("Uniform",             lambda m: FilterOpt(m.parameters(),ETA,np.ones(M+1)/(M+1))),
 ("EMA",                 lambda m: FilterOpt(m.parameters(),ETA,(1-BETA)*BETA**np.arange(M+1)/EMA_DEN)),
 ("Momentum b=0.9",      lambda m: HeavyBall(m.parameters(),ETA,0.9)),
 ("Adam",                lambda m: torch.optim.Adam(m.parameters(),lr=1e-3)),
]
print('FULL MNIST 60000  SM=%.4f ETA_EQ=%.4f seeds=%s'%(SM,ETA_EQ,SEEDS), flush=True)
res={}
for lbl,mk in CFG:
    a=[run1(mk,s,trl,tel) for s in SEEDS]
    res[lbl]=(float(np.mean(a)),float(np.std(a)))
    print('  %-18s %.4f+-%.4f'%(lbl,res[lbl][0],res[lbl][1]), flush=True)
out='\n'.join(['%-18s %.4f+-%.4f'%(l,*res[l]) for l,_ in CFG])
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'exp_full_mnist.txt'),'w').write('FULL MNIST 60000, 10 ep, batch 256, 5 seeds  SM=%.4f\n'%SM+out+'\n')
print('SAVED exp_full_mnist.txt')
