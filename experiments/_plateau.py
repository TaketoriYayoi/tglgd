import numpy as np
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
SIGMA=0.1; ETA=0.05; N=500; TMAX=4000; RESC=0.05
def esc_sgd(seed):
    rng=np.random.default_rng(seed); ts=[]
    for _ in range(N):
        t=np.zeros(2); s=0
        while s<TMAX and np.linalg.norm(t)<=RESC:
            t-=ETA*SIGMA*rng.normal(0,1,2); s+=1
        ts.append(s)
    return np.median(ts)
def esc_gl(a,M,seed):
    rng=np.random.default_rng(seed); w=glw(a,M); ts=[]
    buf=np.zeros((M+1,2))
    for _ in range(N):
        t=np.zeros(2); buf[:]=0; s=0; filled=0
        while s<TMAX and np.linalg.norm(t)<=RESC:
            xi=rng.normal(0,1,2); buf[1:]=buf[:-1]; buf[0]=xi; filled=min(filled+1,M+1)
            d=sum(w[k]*buf[k] for k in range(filled))
            t-=ETA*SIGMA*d; s+=1
        ts.append(s)
    return np.median(ts)
sgd=esc_sgd(0)
for a,M in [(0.9,5),(0.9,20),(0.5,5)]:
    m=esc_gl(a,M,0); R=float(np.sum(glw(a,M)**2))
    print('SGD median %d | TGLGD a=%.1f M=%d median %d  speedup x%.2f (R=%.3f)'%(sgd,a,M,m,sgd/m,R))
