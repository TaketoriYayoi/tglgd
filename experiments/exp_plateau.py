import numpy as np
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
SIGMA=0.1; ETA=0.05; N=4000; TMAX=4000; RESC=0.1
rng=np.random.default_rng(0)
noise=rng.normal(0,1,(N,TMAX))
def escape(filtered):
    walk=np.cumsum(filtered*ETA*SIGMA, axis=1)
    hit=(np.abs(walk)>RESC)
    t=np.argmax(hit, axis=1)
    return np.median(t[t>0])
t_sgd=escape(noise)
print('SGD (1D plateau) median escape: %.1f steps'%t_sgd)
for a,M in [(0.9,5),(0.9,20),(0.5,5),(0.3,5)]:
    w=glw(a,M); Rw=float(np.sum(w**2))
    flt=np.zeros_like(noise)
    for k in range(M+1):
        if k==0: flt += w[k]*noise
        else: flt[:, k:] += w[k]*noise[:, :TMAX-k]
    t_gl=escape(flt)
    print('TGLGD a=%.1f M=%d median %.1f  speedup x%.2f (predicted R=%.3f)'%(a,M,t_gl,t_sgd/t_gl,Rw))
