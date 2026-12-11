import numpy as np, os, torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
E, NT, NTE, B = 10, 5000, 2000, 256
SEEDS=[42,7,123]
class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x): return self.net(x.view(x.size(0),-1))
def ev(m,ld):
    m.eval(); c=t=0
    with torch.no_grad():
        for xb,yb in ld: c+=(m(xb).argmax(1)==yb).sum().item(); t+=yb.size(0)
    return c/t
def run(lr,seed,trl,tel):
    torch.manual_seed(seed); m=MLP(); crit=nn.CrossEntropyLoss(); o=torch.optim.SGD(m.parameters(),lr=lr); accs=[]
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
for lr in [0.01,0.015,0.02,0.025,0.03,0.04]:
    a=[run(lr,s,trl,tel) for s in SEEDS]
    print('SGD lr=%.3f  %.4f+-%.4f'%(lr,float(np.mean(a)),float(np.std(a))))
