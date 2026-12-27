# Exact diagonalization on small tori: check of all the inequalities used in the proofs.
import numpy as np, itertools
from oneatom import chi1,cc,spins
def torus(dims):
    X=list(itertools.product(*[range(n) for n in dims])); N=len(X); J=np.zeros((N,N))
    for i,x in enumerate(X):
        for k,n in enumerate(dims):
            for e in (1,-1):
                y=list(x); y[k]=(y[k]+e)%n; J[i,X.index(tuple(y))]+=1
    return X,J
def run(dims,R,a,I,T,G=1.):
    X,J=torus(dims); N=len(X); d=len(dims); J=J*R*G/(2*d); J0=R*G; b=1/T
    z=np.array(list(itertools.product((1,-1),repeat=N))); D=2**N
    H0=np.diag(-.5*np.einsum('ki,ij,kj->k',z,J,z))
    for i in range(N):
        f=np.arange(D)^(1<<(N-1-i)); H0[np.arange(D),f]-=G
    Z=0; C=np.zeros(N); S0=np.zeros(N); O=[]
    for s in itertools.product(spins(I),repeat=N):
        w,v=np.linalg.eigh(H0-a*np.diag(z@np.array(s))); O.append((s,w,v))
    e0=min(w[0] for _,w,_ in O)
    for s,w,v in O:
        p=np.exp(-b*(w-e0)); Z+=p.sum(); dE=w[:,None]-w[None,:]
        K=np.where(abs(dE)<1e-10,b*p[:,None],(p[None,:]-p[:,None])/np.where(abs(dE)<1e-10,1,dE))
        A=[v.T@(z[:,[i]]*v) for i in range(N)]
        for i in range(N): C[i]+=(K*A[0]*A[i]).sum(); S0[i]+=s[i]*(p*np.diag(A[0])).sum()
    C/=Z; S0/=Z                      # C[y]=int_0^b <s0(0) sy(v)> dv, S0[y]=<sigma_0 s_y>
    chi=C.sum(); zeta=S0.sum()
    hat=[]
    for p in itertools.product(*[range(n) for n in dims]):
        g=np.mean([np.cos(2*np.pi*q/n) for q,n in zip(p,dims)])
        if any(p): hat.append((sum(C[i]*np.cos(2*np.pi*sum(q*y/n for q,y,n in zip(p,x,dims))) for i,x in enumerate(X)),1/(J0*(1-g))))
    return chi,zeta,C[0],hat
if __name__=="__main__":
    n=bad=0; tight=[9]*5
    for dims,I in (((4,),2.5),((6,),.5),((4,),1.5),((2,2),2.5),((2,2,2),.5)):
        for R in (.3,.9,1.2):
            for a in (.05,.4,1.5):
                for T in (.1,.5,2.):
                    if dims==(2,2,2) and (T==.5 or R==.3): continue
                    x,ze,loc,hat=run(dims,R,a,I,T); x0=run(dims,R,0.,.5,T)[0]; c1=chi1(T,1.,a,I)
                    t=[x-1/(1/c1-R) if False else 1/x-(1/c1-R), 1/x-(1/x0-cc(I)*a*a/T), loc-c1, min(q-h for h,q in hat), a*cc(I)*x-ze]
                    n+=1; bad+=any(u<-1e-9 for u in t); tight=[min(u,v) for u,v in zip(tight,t)]
    print("%d runs, %d violations"%(n,bad)); print("smallest margins (upper bound, electronic bound, local, infrared, nuclear):"); print(tight)
