import numpy as np
rng = np.random.default_rng(0)

def run(n=4000, D=40, lam=0.4, d=6, snr=1.0, m_frac=0.5, eta=1e-6, reps=6):
    sigma=1.0; mu = np.zeros(d); mu[0]=snr*sigma
    out=[]
    for rep in range(reps):
        y = rng.choice([-1,1], size=n)
        p = D/n*(1+lam); q = D/n*(1-lam)
        same = (y[:,None]==y[None,:])
        Pm = np.where(same,p,q); np.fill_diagonal(Pm,0)
        A = (rng.random((n,n))<Pm); A=np.triu(A,1); A=A+A.T
        deg=A.sum(1); keep=deg>0
        P = np.zeros((n,n)); P[keep]=A[keep]/deg[keep][:,None]
        X = y[:,None]*mu[None,:] + sigma*rng.standard_normal((n,d))
        Xt = P@X
        idx=np.where(keep)[0]; rng.shuffle(idx)
        m=int(len(idx)*m_frac); T=idx[:m]
        Mmat=np.linalg.inv(Xt[T].T@Xt[T]+eta*np.eye(d))
        h=np.einsum('ij,jk,ik->i',Xt[T],Mmat,Xt[T])
        S=(P@y)[T]; V=np.einsum('ij,ij->i',P[T],P[T])
        Psi=S*y[T]*snr/np.sqrt(V)
        gam2=lam**2*D*snr**2
        gam2t=gam2+(1-lam**2)*snr**2      # refined
        pred_v3   = (d/m) + Psi**2/(m*(1+gam2))                        # v3 T7(iii)
        pred_new  = (d - gam2/(1+gam2) + Psi**2/(1+gam2))/m            # corrected, plain gamma
        pred_new2 = (d - gam2t/(1+gam2t) + Psi**2/(1+gam2t))/m         # corrected, refined gamma
        out.append((h.mean()*m, pred_v3.mean()*m, pred_new.mean()*m, pred_new2.mean()*m))
    a=np.array(out).mean(0)
    print(f"lam={lam:+.1f} D={D:3d} d={d} snr={snr:.1f} | m*h emp={a[0]:.4f}  v3={a[1]:.4f}  corrected={a[2]:.4f}  refined={a[3]:.4f}")

for lam in [0.0,0.4,0.8]:
    for snr in [0.5,1.0,2.0]:
        run(lam=lam,snr=snr)
