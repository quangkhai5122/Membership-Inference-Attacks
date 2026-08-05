import numpy as np
rng = np.random.default_rng(1)

def run(n=4000, D=40, lam=0.4, d=6, snr=1.0, m_frac=0.5, eta=1e-6, reps=4, verbose=True):
    sigma=1.0; mu=np.zeros(d); mu[0]=snr*sigma
    S1=[];S2=[]
    for rep in range(reps):
        y=rng.choice([-1,1],size=n)
        p=D/n*(1+lam); q=D/n*(1-lam)
        same=(y[:,None]==y[None,:]); Pm=np.where(same,p,q); np.fill_diagonal(Pm,0)
        A=(rng.random((n,n))<Pm); A=np.triu(A,1); A=A+A.T
        deg=A.sum(1); keep=deg>0
        P=np.zeros((n,n)); P[keep]=A[keep]/deg[keep][:,None]
        X=y[:,None]*mu[None,:]+sigma*rng.standard_normal((n,d))
        Xt=P@X
        idx=np.where(keep)[0]; rng.shuffle(idx); m=int(len(idx)*m_frac); T=idx[:m]
        M=np.linalg.inv(Xt[T].T@Xt[T]+eta*np.eye(d))
        h=np.einsum('ij,jk,ik->i',Xt[T],M,Xt[T])
        S=(P@y)[T]; V=np.einsum('ij,ij->i',P[T],P[T]); Psi=S*y[T]*snr/np.sqrt(V)
        g2=lam**2*D*snr**2+(1-lam**2)*snr**2
        S1.append(m*h-d); S2.append((Psi**2-Psi.mean()**2-Psi.var())/(1+g2))
    a=np.concatenate(S1); b=np.concatenate(S2)
    sl=np.polyfit(b,a,1); r=np.corrcoef(a,b)[0,1]
    if verbose: print(f"lam={lam:+.1f} snr={snr:.1f} D={D:3d} | slope={sl[0]:6.3f} intercept={sl[1]:+.4f} corr={r:.3f} sd(m*h-d)={a.std():.3f} sd(pred)={b.std():.3f}")

print("target: slope=1, intercept=0")
for lam in [0.0,0.4,0.8]:
    for snr in [1.0,2.0]:
        run(lam=lam,snr=snr)
print()
for D in [10,20,80]: run(lam=0.4,snr=1.0,D=D)
