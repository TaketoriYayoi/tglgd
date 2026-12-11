import numpy as np
def glw(a,M):
    w=np.zeros(M+1); w[0]=1.0
    for k in range(1,M+1): w[k]=w[k-1]*(k-1-a)/k
    return w
a=0.9
for M in [1,5]:
    w=glw(a,M); SM=np.abs(w).sum()
    for mu in [0.01,0.05,0.10]:
        # char poly ascending: coeff[j] = z^j
        coeff=np.zeros(M+2); coeff[M+1]=1.0; coeff[M]=-(1-mu)
        for k in range(1,M+1): coeff[M-k]-=mu*abs(w[k])
        rho=np.abs(np.roots(coeff[::-1])).max()
        print('M=%d mu=%.2f GL-rho=%.5f pred=%.5f GD=%.5f momentum=%.5f'%(M,mu,rho,1-mu*(2-SM),1-mu,1-np.sqrt(mu)))
