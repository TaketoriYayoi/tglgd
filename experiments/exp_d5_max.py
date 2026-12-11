import numpy as np, os, torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
# --- quadratic (pure numpy) ---
def run_quad(alpha,M,eta=0.01,d=50,T=2000,seed=42):
    rng=np.random.default_rng(seed)
    eig=np.concatenate([np.array([1.0,10.0]),rng.uniform(1.0,10.0,d-2)])
    Q,_=np.linalg.qr(rng.standard_normal((d,d))); H=Q@np.diag(eig)@Q.T
    w=glw(alpha,M); th=rng.standard_normal(d)*0.1; hist=[]; rh=[]; kh=[]; rmax=0.0
    for t in range(T):
        g=H@th; gsq=float(g@g); rmax=max(rmax,gsq)
        kh.append(rmax/gsq if gsq>1e-30 else 1.0)
        rho=sum(abs(w[k])*float(hist[-k]@g) for k in range(1,M+1) if k<=len(hist))
        rh.append(rho/gsq if gsq>1e-30 else 0.0)
        D=w[0]*g+sum(w[k]*hist[-k] for k in range(1,M+1) if k<=len(hist))
        th=th-eta*D; hist.append(g.copy())
    return np.array(rh),np.array(kh)
print('Quadratic:', flush=True)
for a,M in [(0.9,5),(0.5,5)]:
    r,k=run_quad(a,M)
    print('  a=%.1f M=%d: rho 95p=%.3f max=%.3f | kappa 95p=%.1f max=%.1f'%(a,M,np.percentile(r,95),np.max(r),np.percentile(k,95),np.max(k)), flush=True)
# --- MNIST MLP (torch) ---
class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(784,128),nn.Tanh(),nn.Linear(128,10))
    def forward(self,x): return self.net(x.view(x.size(0),-1))
def run_mnist(alpha,M,eta=0.01,N=5000,E=10,B=256,seed=42):
    torch.manual_seed(seed)
    tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.1307,),(0.3081,))])
    ftr=datasets.MNIST(DATA_DIR,train=True,download=True,transform=tf)
    rng=np.random.default_rng(seed); idx=rng.choice(len(ftr),N,replace=False)
    trl=DataLoader(Subset(ftr,idx),batch_size=B,shuffle=True)
    w=glw(alpha,M); model=MLP(); crit=nn.CrossEntropyLoss()
    hist=[]; rh=[]; kh=[]; rmax=0.0
    for ep in range(E):
        for xb,yb in trl:
            model.zero_grad(); crit(model(xb),yb).backward()
            gflat=torch.cat([p.grad.flatten() for p in model.parameters()])
            gn=gflat.detach().numpy(); gsq=float(gn@gn); rmax=max(rmax,gsq)
            kh.append(rmax/gsq if gsq>1e-30 else 1.0)
            rho=sum(abs(w[k])*float(hist[-k]@gn) for k in range(1,M+1) if k<=len(hist))
            rh.append(rho/gsq if gsq>1e-30 else 0.0)
            D=w[0]*gflat
            for k in range(1,M+1):
                if k<=len(hist): D=D+w[k]*torch.from_numpy(hist[-k]).float()
            with torch.no_grad():
                off=0
                for p in model.parameters():
                    n=p.numel(); p.add_(-eta*D[off:off+n].view_as(p)); off+=n
            hist.append(gn.copy())
    return np.array(rh),np.array(kh)
print('MNIST MLP (Tanh):', flush=True)
r,k=run_mnist(0.9,5)
print('  a=0.9 M=5: rho 95p=%.3f max=%.3f | kappa 95p=%.1f max=%.1f'%(np.percentile(r,95),np.max(r),np.percentile(k,95),np.max(k)), flush=True)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'exp_d5_max.txt'),'w').write('D5 max values\n'+'rho 95p=%.3f max=%.3f kappa 95p=%.1f max=%.1f'%(np.percentile(r,95),np.max(r),np.percentile(k,95),np.max(k))+'\n')
print('SAVED', flush=True)
