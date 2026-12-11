import numpy as np
# 2D saddle L = 0.5*(x^2 - y^2), grad = (x, -y); noise sigma=0.1; escape ||theta||>1
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
SIGMA=0.1; N=500; TMAX=5000; R=1.0
def grad(t): return np.array([t[0], -t[1]])
def esc(eta, alpha=None, M=None, seed=0):
    rng=np.random.default_rng(seed); times=[]
    w = glw(alpha,M) if alpha is not None else None
    for _ in range(N):
        t=rng.uniform(-1e-3,1e-3,2); hist=[]
        for step in range(TMAX):
            g=grad(t); xi=rng.normal(0,1,2)
            if alpha is None:
                t = t - eta*(g + SIGMA*xi)
            else:
                hist.insert(0, g+SIGMA*xi)
                if len(hist)>M+1: hist.pop()
                d=np.zeros(2)
                for k,sn in enumerate(hist):
                    if k<len(w): d += w[k]*sn
                t = t - eta*d
            if np.linalg.norm(t)>R: break
        times.append(step)
    return np.median(times)
print('SGD eta=0.05 : median %.1f'%esc(0.05, seed=0))
print('SGD eta=0.5  : median %.1f'%esc(0.5, seed=0))
print('SGD eta=1.0  : median %.1f'%esc(1.0, seed=0))
print('SGD eta=2.04 : median %.1f'%esc(2.04, seed=0))
print('TGLGD eq (eta=2.04, a=0.9,M=5): median %.1f'%esc(2.04, alpha=0.9, M=5, seed=0))
