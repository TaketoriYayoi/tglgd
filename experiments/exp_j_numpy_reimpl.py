import numpy as np, os
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; HAS_PLT=True
except Exception: HAS_PLT=False

DATA_DIR = r'C:/Users/Lenovo/Desktop/学术/n/data/MNIST/raw'
def load_img(p):
    with open(p,'rb') as f:
        n=np.frombuffer(f.read(16),dtype='>i4'); d=np.frombuffer(f.read(int(n[1])*784),dtype=np.uint8)
    return d.reshape(int(n[1]),784).astype(np.float32)
def load_lbl(p):
    with open(p,'rb') as f:
        n=np.frombuffer(f.read(8),dtype='>i4'); return np.frombuffer(f.read(int(n[1])),dtype=np.uint8).astype(np.int64)
Xtr=load_img(DATA_DIR+'/train-images-idx3-ubyte'); ytr=load_lbl(DATA_DIR+'/train-labels-idx1-ubyte')
Xte=load_img(DATA_DIR+'/t10k-images-idx3-ubyte'); yte=load_lbl(DATA_DIR+'/t10k-labels-idx1-ubyte')
Xtr=(Xtr/255-0.1307)/0.3081; Xte=(Xte/255-0.1307)/0.3081
rng0=np.random.default_rng(0); tri=rng0.choice(len(Xtr),5000,replace=False); tei=rng0.choice(len(Xte),2000,replace=False)
Xtr,ytr=Xtr[tri],ytr[tri]; Xte,yte=Xte[tei],yte[tei]
ALPHA,M,ETA=0.9,5,0.01; BATCH,EPOCHS=256,10
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
W=glw(ALPHA,M); SM=float(np.abs(W).sum()); ETA_EQ=ETA/(2-SM)
BETA=0.9; EMA_DEN=1-BETA**(M+1)
def init(seed):
    r=np.random.default_rng(seed)
    def lin(fin,fout):
        b=1/np.sqrt(fin); return r.uniform(-b,b,(fout,fin)).astype(np.float32), r.uniform(-b,b,(fout,)).astype(np.float32)
    W1,b1=lin(784,128); W2,b2=lin(128,64); W3,b3=lin(64,10); return [W1,b1,W2,b2,W3,b3]
def fwd(P,x):
    W1,b1,W2,b2,W3,b3=P; z1=x@W1.T+b1; a1=np.maximum(0,z1); z2=a1@W2.T+b2; a2=np.maximum(0,z2); return a2@W3.T+b3,(z1,a1,z2,a2)
def bwd(P,x,y,c):
    W1,b1,W2,b2,W3,b3=P; z1,a1,z2,a2=c
    lg=a2@W3.T+b3; lg=lg-lg.max(1,keepdims=True); p=np.exp(lg); p/=p.sum(1,keepdims=True)
    n=x.shape[0]; d=p.copy(); d[np.arange(n),y]-=1; d/=n
    dW3=d.T@a2; db3=d.sum(0); da2=d@W3; dz2=da2*(z2>0); dW2=dz2.T@a1; db2=dz2.sum(0); da1=dz2@W2; dz1=da1*(z1>0); dW1=dz1.T@x; db1=dz1.sum(0)
    return [dW1,db1,dW2,db2,dW3,db3]
def acc(P,x,y): return float((fwd(P,x)[0].argmax(1)==y).mean())
def gnorm2(g): return float(sum(float((t**2).sum()) for t in g))

def run(seed, kind):
    P=init(seed); rng=np.random.default_rng(seed); hist=[]; m=[np.zeros_like(t) for t in P]; v=[np.zeros_like(t) for t in P]; tt=0
    accs=[]; gns=[]
    for ep in range(EPOCHS):
        perm=rng.permutation(len(Xtr))
        for i in range(0,len(Xtr),BATCH):
            idx=perm[i:i+BATCH]; xb=Xtr[idx]; yb=ytr[idx]
            lg,c=fwd(P,xb); g=bwd(P,xb,yb,c); gns.append(gnorm2(g))
            hist.insert(0,g)
            if len(hist)>M+1: hist.pop()
            K=min(len(hist),M+1)
            if kind=='sgd':
                for j in range(len(P)): P[j]-=ETA*g[j]
            elif kind=='nom':
                for j in range(len(P)):
                    u=sum(W[k]*hist[k][j] for k in range(K)); P[j]-=ETA*u
            elif kind=='eq':
                for j in range(len(P)):
                    u=sum(W[k]*hist[k][j] for k in range(K)); P[j]-=ETA_EQ*u
            elif kind=='uniform':
                for j in range(len(P)):
                    u=sum((1.0/(M+1))*hist[k][j] for k in range(K)); P[j]-=ETA*u
            elif kind=='ema':
                for j in range(len(P)):
                    u=sum(((1-BETA)*BETA**k/EMA_DEN)*hist[k][j] for k in range(K)); P[j]-=ETA*u
            elif kind=='adam':
                tt+=1
                for j in range(len(P)):
                    m[j]=0.9*m[j]+0.1*g[j]; v[j]=0.999*v[j]+0.001*(g[j]**2)
                    mh=m[j]/(1-0.9**tt); vh=v[j]/(1-0.999**tt); P[j]-=1e-3*mh/(np.sqrt(vh)+1e-8)
        accs.append(acc(P,Xte,yte))
    return accs, float(np.mean(gns))

NAMES={'sgd':'SGD','nom':'TGLGD nominal','eq':'TGLGD equal-eff','uniform':'Uniform (pos, DC=1)','ema':'EMA (pos, DC=1)','adam':'Adam'}
SEEDS=[42,7,123]
print('SM=%.4f ETA_EQ=%.4f'%(SM,ETA_EQ))
res={}
for k in ['sgd','nom','eq','uniform','ema','adam']:
    runs=[run(s,k) for s in SEEDS]
    fa=[r[0][-1] for r in runs]; pk=[max(r[0]) for r in runs]; gn=[r[1] for r in runs]
    res[k]={'fa':float(np.mean(fa)),'fas':float(np.std(fa)),'pk':float(np.mean(pk)),'gn':float(np.mean(gn)),'gns':float(np.std(gn))}
    print('%-20s final=%.4f+-%.4f peak=%.4f gnorm2=%.2f+-%.2f'%(NAMES[k],res[k]['fa'],res[k]['fas'],res[k]['pk'],res[k]['gn'],res[k]['gns']))

# instability: equal-eff over 12 seeds
eqs=[run(s,'eq')[0][-1] for s in [42,7,123,0,1,2,3,4,5,6,8,9]]
print('\nequal-eff over 12 seeds: mean=%.4f std=%.4f min=%.4f max=%.4f'%(np.mean(eqs),np.std(eqs),min(eqs),max(eqs)))

out = 'Exp J numpy reimplementation summary (alpha=%.1f, M=%d, SM=%.4f, N_train=5000, 10 epochs, batch 256, seeds %s)\n'%(ALPHA,M,SM,SEEDS)
out += '%-22s %12s %10s %12s\n'%('Config','Final acc','Peak acc','Avg grad^2')
for k in ['sgd','nom','eq','uniform','ema','adam']:
    out += '  %-18s %8.4f+-%.4f %8.4f %8.2f+-%.2f\n'%(NAMES[k],res[k]['fa'],res[k]['fas'],res[k]['pk'],res[k]['gn'],res[k]['gns'])
out += '\nequal-eff over 12 seeds: mean=%.4f std=%.4f min=%.4f max=%.4f\n'%(np.mean(eqs),np.std(eqs),min(eqs),max(eqs))
with open(r'C:/Users/Lenovo/Desktop/学术/n/experiments/expJ_numpy_summary.txt','w') as f: f.write(out)
print('\n'+out)
print('matplotlib available:', HAS_PLT)
