import numpy as np
mu=0.01; beta=0.9; SM=1.9755; alpha=0.9
rho_gd=abs(1-mu)
rho_gl=abs(1-mu*(2-SM))
A_hb=np.array([[1+beta-mu,-beta],[1,0]])
rho_hb=max(abs(np.linalg.eigvals(A_hb)))
A_nag=np.array([[1-mu,beta*(1-mu)],[-mu,beta*(1-mu)]])
rho_nag=max(abs(np.linalg.eigvals(A_nag)))
print('1D quadratic contraction rate (smaller=faster), mu=%.3f beta=%.2f'%(mu,beta))
print('  GD             %.4f'%rho_gd)
print('  GL (anti-mom)  %.4f'%rho_gl)
print('  Heavy-ball     %.4f'%rho_hb)
print('  NAG            %.4f'%rho_nag)
print('  (theory: HB/NAG ~ 1-sqrt(mu) = %.4f)'%(1-np.sqrt(mu)))
