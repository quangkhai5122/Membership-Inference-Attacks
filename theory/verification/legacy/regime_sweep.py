import numpy as np
rng=np.random.default_rng(7)
def auc(s1,s0):
    s=np.concatenate([s1,s0]); l=np.concatenate([np.ones(len(s1)),np.zeros(len(s0))])
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    n1,n0=len(s1),len(s0); return (r[l==1].sum()-n1*(n1+1)/2)/(n1*n0)

def run(n=3000,D=32,lam=0.4,d=6,snr=1.0,eta=1e-3,reps=8):
    sigma=1.0
    res={}
    for rep in range(reps):
        y=rng.choice([-1,1],size=n)
        p=D/n*(1+lam); q=D/n*(1-lam)
        same=(y[:,None]==y[None,:]); Pm=np.where(same,p,q); np.fill_diagonal(Pm,0)
        A=(rng.random((n,n))<Pm); A=np.triu(A,1); A=A+A.T
        deg=A.sum(1); keep=deg>0
        P=np.zeros((n,n)); P[keep]=A[keep]/deg[keep][:,None]
        mu=np.zeros(d); mu[0]=snr*sigma
        X=y[:,None]*mu[None,:]+sigma*rng.standard_normal((n,d))
        Xt=(P@X)[keep]; yy=y[keep]; N=len(yy)
        idx=rng.permutation(N)
        for mm in [d*2,d*4,d*8,d*20,d*50,d*150]:
            if mm*2>N: continue
            T=idx[:mm]; Q=idx[mm:mm+mm]
            M=np.linalg.inv(Xt[T].T@Xt[T]+eta*np.eye(d))
            w=M@Xt[T].T@yy[T]
            lin=(yy[T]-Xt[T]@w)**2; lout=(yy[Q]-Xt[Q]@w)**2
            res.setdefault(d/mm,[]).append(auc(-lin,-lout))
    for k in sorted(res): print(f"  d/m={k:6.4f}  m={int(d/k):5d}  loss-MIA AUC={np.mean(res[k]):.4f} +-{np.std(res[k])/np.sqrt(len(res[k])):.4f}")

for lam in [0.0,0.4]:
    print(f"lambda={lam}, D=32, d=6, SNR=1, uniform sampling, linear ridge on PX")
    run(lam=lam); print()
