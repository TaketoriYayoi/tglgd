import math, numpy as np
def gamma(z): return math.gamma(z)
def binom(a,k): return math.comb(a,k) if k==int(k) and a==int(a) and 0<=k<=a else (gamma(a+1)/(gamma(k+1)*gamma(a-k+1)))
def glw(alpha, M):
    w=[1.0]
    for k in range(1,M+1):
        w.append(w[-1]*(k-1-alpha)/k)
    return w
print('=== 1. GL weight bound |w_k|<=alpha k^{-a-1}, tight k=1 ===')
for a in [0.1,0.3,0.5,0.7,0.9]:
    bad=[]
    for k in range(1,30):
        w=abs(glw(a,k)[k])  # |w_k^(a)|
        bound=a*k**(-a-1)
        if w>bound+1e-12: bad.append((k,w,bound))
    w1=abs(glw(a,1)[1]); print(f'alpha={a}: tight@k=1? {abs(w1-a)<1e-12} (|w1|={w1:.6f}, a={a}) ; violations k>=2: {len(bad)}')
print()
print('=== 2. Gamma(1-a)>=1 for a in (0,1) ===')
mins=min(gamma(1-a) for a in np.linspace(0.0001,0.9999,10000))
print('min Gamma(1-a) over (0,1):', mins, '(>=1?', mins>=1,')')
print()
print('=== 3. harmonic sum_{j=1}^{k-1} 1/j >= log k ===')
bad=[k for k in range(2,1000) if sum(1/j for j in range(1,k)) < math.log(k)-1e-12]
print('violations:', len(bad), bad[:5])
print()
print('=== 4. S_M -> 2, 2-S_M <= M^{-a} for all M>=1 ===')
for a in [0.1,0.3,0.5,0.7,0.9]:
    S=lambda M: sum(abs(w) for w in glw(a,M))
    bad=[M for M in range(1,2000) if (2-S(M)) > M**(-a)+1e-9]
    print(f'alpha={a}: S_2000={S(2000):.6f} (limit 2); violations of 2-S_M<=M^-a for M<2000: {len(bad)}')
print()
print('=== 6. R = sum w_k^2 = Gamma(1+2a)/Gamma(1+a)^2 ===')
for a in [0.1,0.3,0.5,0.7,0.9]:
    R=sum(w**2 for w in glw(a,200))
    cf=gamma(1+2*a)/gamma(1+a)**2
    print(f'alpha={a}: R_M200={R:.6f} closedform={cf:.6f} diff={abs(R-cf):.2e}')
print('endpoints: alpha->0: ', gamma(1)/gamma(1)**2, ' alpha->1: ', gamma(3)/gamma(2)**2)
print()
print('=== 7. |w_k|=Gamma(k-a)/(Gamma(k+1)|Gamma(-a)|) ===')
for a in [0.3,0.5,0.9]:
    bad=0
    for k in range(1,20):
        lhs=abs(glw(a,k)[k]); rhs=gamma(k-a)/(gamma(k+1)*abs(gamma(-a)))
        if abs(lhs-rhs)>1e-9: bad+=1
    print(f'alpha={a}: identity violations: {bad}')
print()
print('=== 8. tail 2-S_M ~ M^{-a}/(a|Gamma(-a)|) ===')
for a in [0.3,0.5,0.9]:
    M=2000; S=sum(abs(w) for w in glw(a,M)); tail=2-S
    pred=M**(-a)/(a*abs(gamma(-a)))
    print(f'alpha={a}: tail={tail:.6e} pred={pred:.6e} ratio={tail/pred:.6f}')
    print(f'  relaxation factor a|Gamma(-a)| = {a*abs(gamma(-a)):.6f}')
print()
print('=== 9. (2-S_M)/S_M^2 < 1 iff S_M>1 (all M>=1) ===')
for a in [0.9]:
    S=lambda M: sum(abs(w) for w in glw(a,M))
    for M in [1,2,3,5,10]:
        Sm=S(M); ratio=(2-Sm)/Sm**2
        print(f'  a={a} M={M}: S_M={Sm:.4f} ratio={ratio:.6f} <1? {ratio<1}')
