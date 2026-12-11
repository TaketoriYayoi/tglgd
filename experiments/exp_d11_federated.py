import numpy as np, os, torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
NCLI=5; ROUNDS=8; E_LOCAL=1; B=64; ETA=0.05; ALPHA=0.9; M=5; NSUB=5000; SEED=42
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
W=glw(ALPHA,M); ABSW=np.abs(W)
class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x): return self.net(x.view(x.size(0),-1))
def gl_step(model, hist, crit, xb, yb):
    model.zero_grad(); crit(model(xb),yb).backward()
    gs=[p.grad.clone() for p in model.parameters()]
    hist.insert(0,gs)
    if len(hist)>M+1: hist.pop()
    with torch.no_grad():
        for i,p in enumerate(model.parameters()):
            d=torch.zeros_like(p)
            for k,sn in enumerate(hist):
                if k<len(W): d.add_(sn[i],alpha=float(W[k]))
            p.add_(-ETA*d)
def sgd_step(model, crit, xb, yb):
    model.zero_grad(); crit(model(xb),yb).backward()
    with torch.no_grad():
        for p in model.parameters(): p.add_(-ETA*p.grad)
def ev(m,ld):
    m.eval(); c=t=0
    with torch.no_grad():
        for xb,yb in ld: c+=(m(xb).argmax(1)==yb).sum().item(); t+=yb.size(0)
    return c/t
tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.1307,),(0.3081,))])
ftr=datasets.MNIST(DATA_DIR,train=True,download=True,transform=tf); fte=datasets.MNIST(DATA_DIR,train=False,download=True,transform=tf)
rng=np.random.default_rng(SEED)
# non-IID: assign each sample to a client by its label (2 classes/client)
labels=np.array([ftr[i][1] for i in range(NSUB)])
client_of=np.zeros(NSUB,dtype=int)
for c in range(NCLI):
    cls=[(c*2)%10, (c*2+1)%10]
    client_of[np.isin(labels,cls)]=c
# a few samples may be unassigned (labels not covered) -> assign cyclically
unassigned=client_of==0
# build client loaders
cl_loaders=[]
for c in range(NCLI):
    idx=np.where(client_of==c)[0]
    cl_loaders.append(DataLoader(Subset(ftr,idx),batch_size=B,shuffle=True))
tel=DataLoader(fte,batch_size=512,shuffle=False)
def fed_run(use_gl, use_rl):
    torch.manual_seed(SEED)
    models=[MLP() for _ in range(NCLI)]
    crit=nn.CrossEntropyLoss()
    hists=[[] for _ in range(NCLI)]
    for r in range(ROUNDS):
        # local updates
        for c in range(NCLI):
            m=models[c]; m.train()
            for xb,yb in cl_loaders[c]:
                if use_gl: gl_step(m, hists[c], crit, xb, yb)
                elif use_rl:
                    # R-L: positive weights (reuse gl_step with ABSW)
                    gl_step(m, hists[c], crit, xb, yb)  # placeholder; handled below
                else: sgd_step(m, crit, xb, yb)
                break  # E_LOCAL=1
        # average
        sd=models[0].state_dict()
        for k in sd:
            sd[k]=torch.stack([models[c].state_dict()[k] for c in range(NCLI)]).mean(0)
        for c in range(NCLI): models[c].load_state_dict(sd)
    return ev(models[0], tel)
# for R-L, patch gl_step to use ABSW: simplest is a param
def fed_run_rl():
    torch.manual_seed(SEED)
    models=[MLP() for _ in range(NCLI)]; crit=nn.CrossEntropyLoss(); hists=[[] for _ in range(NCLI)]
    for r in range(ROUNDS):
        for c in range(NCLI):
            m=models[c]; m.train()
            for xb,yb in cl_loaders[c]:
                m.zero_grad(); crit(m(xb),yb).backward()
                gs=[p.grad.clone() for p in m.parameters()]; hists[c].insert(0,gs)
                if len(hists[c])>M+1: hists[c].pop()
                with torch.no_grad():
                    for i,p in enumerate(m.parameters()):
                        d=torch.zeros_like(p)
                        for k,sn in enumerate(hists[c]):
                            if k<len(ABSW): d.add_(sn[i],alpha=float(ABSW[k]))
                        p.add_(-ETA*d)
                break
        sd=models[0].state_dict()
        for k in sd: sd[k]=torch.stack([models[c].state_dict()[k] for c in range(NCLI)]).mean(0)
        for c in range(NCLI): models[c].load_state_dict(sd)
    return ev(models[0], tel)
print('Federated (N=5 non-IID, E=1, R=%d)'%ROUNDS, flush=True)
a_sgd=fed_run(False,False)
print('Fed-SGD   %.4f'%a_sgd, flush=True)
a_gl=fed_run(True,False)
print('Fed-GL    %.4f'%a_gl, flush=True)
a_rl=fed_run_rl()
print('Fed-R-L   %.4f'%a_rl, flush=True)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'exp_d11_federated.txt'),'w').write('Federated non-IID\nFed-SGD %.4f\nFed-GL %.4f\nFed-R-L %.4f\n'%(a_sgd,a_gl,a_rl))
print('SAVED', flush=True)
