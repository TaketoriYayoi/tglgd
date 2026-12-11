import numpy as np
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
def companion(a,M,mu):
    w=glw(a,M); n=M+1
    A=np.zeros((n,n))
    A[0,0]=1+mu
    for k in range(1,M+1): A[0,k]=-mu*abs(w[k])
    for i in range(1,n): A[i,i-1]=1.0
    return A
for a,M in [(0.5,5),(0.9,5),(0.9,10)]:
    for mu in [0.1,0.5]:
        A=companion(a,M,mu); rho=max(abs(np.linalg.eigvals(A)))
        # transient: max_t ||A^t||_2 / rho^t, and ratio to SGD (1+mu)^t
        T=200; X=np.eye(M+1); worst=0.0; worst_t=0; exceeds_sgd=0.0
        for t in range(1,T+1):
            X=X@A
            nrm=np.linalg.norm(X,2)
            worst=max(worst, nrm/rho**t)
            ratio_sgd=nrm/((1+mu)**t)
            exceeds_sgd=max(exceeds_sgd, ratio_sgd)
            if t==200: worst_t=t
        print('alpha=%.1f M=%d mu=%.1f  rho=%.4f (SGD rho=%.4f, g=%.4f)  transient(=max||A^t||/rho^t)=%.3f  max_ratio_vs_SGD=%.4f'%(a,M,mu,rho,1+mu,rho/(1+mu),worst,exceeds_sgd))
