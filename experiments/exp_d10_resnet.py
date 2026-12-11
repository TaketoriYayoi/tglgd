import numpy as np, os, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
E,B,N=8,128,5000; SEEDS=[42,7]; ETA=0.01; ALPHA=0.9; M=5
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
W=glw(ALPHA,M); ABSW=np.abs(W)
class ResBlock(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c1=nn.Conv2d(c,c,3,padding=1); self.g1=nn.GroupNorm(4,c)
        self.c2=nn.Conv2d(c,c,3,padding=1); self.g2=nn.GroupNorm(4,c)
    def forward(self,x):
        r=F.relu(self.g1(self.c1(x))); r=self.g2(self.c2(r)); return F.relu(x+r)
class ResNet(nn.Module):
    def __init__(self):
        super().__init__(); self.stem=nn.Conv2d(3,32,3,padding=1)
        self.b1=ResBlock(32); self.b2=ResBlock(32)
        self.pool=nn.AdaptiveAvgPool2d(1); self.head=nn.Linear(32,10)
    def forward(self,x):
        x=F.relu(self.stem(x)); x=self.b1(x); x=self.b2(x)
        return self.head(self.pool(x).flatten(1))
class Filter:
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
                d=torch.zeros_like(p)
                for k,sn in enumerate(self.h):
                    if k<len(self.phi): d.add_(sn[i],alpha=float(self.phi[k]))
                p.add_(-self.eta*d)
def ev(m,ld):
    m.eval(); c=t=0
    with torch.no_grad():
        for xb,yb in ld: c+=(m(xb).argmax(1)==yb).sum().item(); t+=yb.size(0)
    return c/t
def run1(mk,seed,trl,tel):
    torch.manual_seed(seed); m=ResNet(); crit=nn.CrossEntropyLoss(); o=mk(m); accs=[]
    for ep in range(E):
        m.train()
        for xb,yb in trl:
            o.zero_grad(); crit(m(xb),yb).backward(); o.step()
        accs.append(ev(m,tel))
    return accs[-1]
tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.243,0.261))])
ftr=datasets.CIFAR10(DATA_DIR,train=True,download=True,transform=tf); fte=datasets.CIFAR10(DATA_DIR,train=False,download=True,transform=tf)
rng=np.random.default_rng(0); idx=rng.choice(len(ftr),N,replace=False)
trl=DataLoader(Subset(ftr,idx),batch_size=B,shuffle=True); tel=DataLoader(fte,batch_size=256,shuffle=False)
CFG=[("SGD", lambda m: torch.optim.SGD(m.parameters(),lr=ETA)),
     ("GL nominal", lambda m: Filter(m.parameters(),ETA,W)),
     ("R-L raw", lambda m: Filter(m.parameters(),ETA,ABSW))]
print('D10 ResNet(GroupNorm) CIFAR-10 5k', flush=True)
res={}
for lbl,mk in CFG:
    a=[run1(mk,s,trl,tel) for s in SEEDS]; res[lbl]=(float(np.mean(a)),float(np.std(a)))
    print('%-12s %.4f+-%.4f'%(lbl,*res[lbl]), flush=True)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'exp_d10_resnet.txt'),'w').write('D10 ResNet CIFAR-10 5k\n'+'\n'.join('%-12s %.4f+-%.4f'%(l,*res[l]) for l,_ in CFG)+'\n')
print('SAVED', flush=True)
