import numpy as np
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
MU=0.05; ETA=0.05; SIGMA=0.2; R=3.0; N=800; TMAX=3000; M=5; A=0.9
w=glw(A,M); rng=np.random.default_rng(0)
def esc(use_gl):
    z=rng.normal(0,1,(N,TMAX))
    if use_gl:
        eps=np.zeros_like(z)
        for k in range(M+1):
            eps[:, k:] += w[k]*z[:, :TMAX-k]
    else:
        eps=z
    xi=np.zeros((N,TMAX)); times=np.full(N,-1)
    # vectorized recurrence over t
    for t in range(TMAX-1):
        det=(1+MU)*xi[:,t]
        for k in range(1,M+1):
            det -= MU*abs(w[k])*np.where(t>=k, xi[:,t-k], 0.0)
        xi[:,t+1]=det + ETA*SIGMA*eps[:,t]
        # record first escape
        newly=(times<0)&(np.abs(xi[:,t+1])>R)
        times[newly]=t+1
    return float(np.median(times[times>0]))
print('SGD saddle+noise median escape:  %.1f steps'%esc(False))
print('TGLGD saddle+noise median escape: %.1f steps'%esc(True))
