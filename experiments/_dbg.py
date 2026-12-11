import numpy as np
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
ALPHA,M,ETA=0.9,5,0.01
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
W=glw(ALPHA,M); SM=float(np.abs(W).sum()); ETA_EQ=ETA/(2-SM); wn=W/(2-SM)
def init(seed):
    r=np.random.default_rng(seed)
    def lin(fin,fout):
        b=1/np.sqrt(fin); return r.uniform(-b,b,(fout,fin)).astype(np.float32), r.uniform(-b,b,(fout,)).astype(np.float32)
    W1,b1=lin(784,128); W2,b2=lin(128,64); W3,b3=lin(64,10); return [W1,b1,W2,b2,W3,b3]
def fwd(P,x):
    W1,b1,W2,b2,W3,b3=P; z1=x@W1.T+b1; a1=np.maximum(0,z1); z2=a1@W2.T+b2; a2=np.maximum(0,z2); z3=a2@W3.T+b3
    return z3,(z1,a1,z2,a2)
def bwd(P,x,y,c):
    W1,b1,W2,b2,W3,b3=P; z1,a1,z2,a2=c
    lg=a2@W3.T+b3; lg=lg-lg.max(1,keepdims=True); p=np.exp(lg); p/=p.sum(1,keepdims=True)
    n=x.shape[0]; d=p.copy(); d[np.arange(n),y]-=1; d/=n
    dW3=d.T@a2; db3=d.sum(0); da2=d@W3; dz2=da2*(z2>0); dW2=dz2.T@a1; db2=dz2.sum(0); da1=dz2@W2; dz1=da1*(z1>0); dW1=dz1.T@x; db1=dz1.sum(0)
    return [dW1,db1,dW2,db2,dW3,db3]
def acc(P,x,y): return float((fwd(P,x)[0].argmax(1)==y).mean())

def run(seed, use_norm):
    P=init(seed); rng=np.random.default_rng(seed); hist=[]
    for ep in range(10):
        perm=rng.permutation(len(Xtr))
        for i in range(0,len(Xtr),256):
            idx=perm[i:i+256]; xb=Xtr[idx]; yb=ytr[idx]
            g=bwd(P,xb,yb,fwd(P,xb)[1])
            hist.insert(0,g)
            if len(hist)>M+1: hist.pop()
            for j in range(len(P)):
                u=np.zeros_like(P[j])
                for k in range(min(len(hist),M+1)):
                    u += (wn[k] if use_norm else W[k])*hist[k][j]
                P[j] -= (ETA if use_norm else ETA_EQ)*u
        print(('norm' if use_norm else 'eq  '), 'ep%d acc=%.4f'%(ep+1, acc(P,Xte,yte)))
    return P

P1=run(42, False); P2=run(42, True)
diff=max(float(np.abs(a-b).max()) for a,b in zip(P1,P2))
print('final param max diff =', diff)
