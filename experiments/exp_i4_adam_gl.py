import numpy as np, os, torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
E,B=10,256; SEEDS=[42,7,123]; ETA=1e-3; ALPHA=0.9; M=5; BETA=0.9
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
W=glw(ALPHA,M)
class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x): return self.net(x.view(x.size(0),-1))
class FilterAdam:
    def __init__(self,params,phi,lr=ETA,betas=(0.9,0.999),eps=1e-8):
        self.params=list(params); self.phi=np.asarray(phi,float); self.lr=lr; self.b1,self.b2=betas; self.eps=eps
        self.h=[]; self.m=[torch.zeros_like(p) for p in self.params]; self.v=[torch.zeros_like(p) for p in self.params]; self.t=0
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
    def step(self):
        gs=[p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]
        self.h.insert(0,gs)
        if len(self.h)>len(self.phi): self.h.pop()
        self.t+=1
        with torch.no_grad():
            for i,p in enumerate(self.params):
                d=torch.zeros_like(p)
                for k,sn in enumerate(self.h):
                    if k<len(self.phi): d.add_(sn[i],alpha=float(self.phi[k]))
                self.m[i]=self.b1*self.m[i]+(1-self.b1)*d
                self.v[i]=self.b2*self.v[i]+(1-self.b2)*(d*d)
                mh=self.m[i]/(1-self.b1**self.t); vh=self.v[i]/(1-self.b2**self.t)
                p.add_(-self.lr*mh/(vh.sqrt()+self.eps))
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
CFG=[("Adam", lambda m: torch.optim.Adam(m.parameters(),lr=ETA)),
     ("Adam + R-L history", lambda m: FilterAdam(m.parameters(),np.abs(W)/np.abs(W).sum())),
     ("Adam + GL history", lambda m: FilterAdam(m.parameters(),W))]
print('I4 Adam+GL (3 seeds)', flush=True)
res={}
for lbl,mk in CFG:
    a=[run1(mk,s,trl,tel) for s in SEEDS]; res[lbl]=(float(np.mean(a)),float(np.std(a)))
    print('%-20s %.4f+-%.4f'%(lbl,*res[lbl]), flush=True)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'exp_i4_adam_gl.txt'),'w').write('I4 Adam+GL\n'+'\n'.join('%-20s %.4f+-%.4f'%(l,*res[l]) for l,_ in CFG)+'\n')
print('SAVED', flush=True)
