# 2 singlets with exchange of arbitrary signs, on complete graphs with N atoms: with J=J_xy any symmetric matrix, zero on the
# diagonal, eigenvalues between m and M, the susceptibility matrix satisfies chi <= chi_1*(1-chi_1*(J-m))^(-1), if chi_1*(M-m)<1
import numpy as np, itertools
from functools import reduce
from oneatom import chi1
def chi(J,G,a,I,T,h):
    N=len(J); sx=np.array([[0,1],[1,0.]]); sz=np.diag([1.,-1]); op=lambda A,i:reduce(np.kron,[A if j==i else np.eye(2) for j in range(N)])
    Z=[op(sz,i) for i in range(N)]; H0=-G*sum(op(sx,i) for i in range(N))-sum(J[i,j]*Z[i]@Z[j] for i in range(N) for j in range(i))
    n=int(2*I+1); tot=0; A=np.zeros((N,N)); m=np.zeros(N); C=[]
    for s in itertools.product(I-np.arange(n),repeat=N):
        w,v=np.linalg.eigh(H0-sum((a*s[i]+h[i])*Z[i] for i in range(N))); C.append((w,[v.T@z@v for z in Z]))
    w0=min(w[0] for w,_ in C)
    for w,M in C:
        r=np.exp(-(w-w0)/T); tot+=r.sum(); dw=w[:,None]-w[None]
        with np.errstate(all='ignore'): L=np.where(abs(dw)<1e-9,r[:,None]/T,(r[None]-r[:,None])/dw)
        for i in range(N):
            m[i]+=np.sum(r*np.diag(M[i]))
            for j in range(N): A[i,j]+=np.sum(L*M[i]*M[j])
    m/=tot; return A/tot-np.outer(m,m)/T
if __name__=="__main__":
    rng=np.random.default_rng(3); bad=cnt=0; mar=9
    for _ in range(400):
        N=rng.integers(2,5); I=rng.choice([.5,1.]) if N==4 else rng.choice([.5,1.,1.5]); a=rng.choice([.1,.5,2.]); T=rng.choice([.1,.4,1.5]); c=chi1(T,1.,a,I)
        J=rng.normal(size=(N,N)); J=J+J.T; np.fill_diagonal(J,0); w=np.linalg.eigvalsh(J); J*=rng.uniform(.3,.99)/(c*(w[-1]-w[0])); m=np.linalg.eigvalsh(J)[0]
        h=rng.normal(size=N)*rng.choice([0,.5,2.]); B=c*np.linalg.inv(np.eye(N)-c*(J-m*np.eye(N)))
        g=np.linalg.eigvalsh(B-chi(J,1.,a,I,T,h))[0]; cnt+=1; bad+=g<-1e-9; mar=min(mar,g)
    print("%d random cases, violations %d, smallest margin %.1e"%(cnt,bad,mar))
    # mixed version: J=J1+J2, with J1>=0 having row sums at most r, and J2 with eigenvalues between m and M: chi <= (1/chi_1-r+m-J2)^(-1)
    bad=0; mar=9
    for _ in range(400):
        N=rng.integers(2,5); I=.5 if N==4 else rng.choice([.5,1.]); a=rng.choice([.1,.5,2.]); T=rng.choice([.1,.4,1.5]); c=chi1(T,1.,a,I)
        J1=abs(rng.normal(size=(N,N))); J1=J1+J1.T; np.fill_diagonal(J1,0); J2=rng.normal(size=(N,N)); J2=J2+J2.T; np.fill_diagonal(J2,0); J2*=rng.choice([.1,.5,2.])
        w=np.linalg.eigvalsh(J2); q=rng.uniform(.3,.99)/(c*(J1.sum(0).max()+w[-1]-w[0])); J1*=q; J2*=q; h=rng.normal(size=N)*rng.choice([0,.5,2.])
        B=np.linalg.inv((1/c-J1.sum(0).max()+np.linalg.eigvalsh(J2)[0])*np.eye(N)-J2); g=np.linalg.eigvalsh(B-chi(J1+J2,1.,a,I,T,h))[0]; bad+=g<-1e-9; mar=min(mar,g)
    print("mixed version: 400 random cases, violations %d, smallest margin %.1e"%(bad,mar))
    # singlet and doublet with quantum nuclei, exchange J of any signs for S1, and J'>=0 for S2: comparison with |J|, |h|
    from small import S,Ne,kr,spin
    bad=0; mar=9
    for _ in range(150):
        N=int(rng.integers(2,4)); I=.5; i=spin(I)[:2]; a,T=rng.choice([.1,.6,2.]),rng.choice([.1,.5,2.]); d=6
        at=lambda A,x:kr(np.eye(d**x),A,np.eye(d**(N-1-x))); s=[kr(A,np.eye(2)) for A in S]; Q=[at(s[0],x) for x in range(N)]
        h1=2*kr(Ne,np.eye(2))-a*sum(kr(S[j],i[j]) for j in (0,1)); J=rng.normal(size=(N,N)); Jp=abs(rng.normal(size=(N,N))); h=rng.normal(size=N)*rng.choice([0,1.]); out=[]
        for A,f in ((J,h),(abs(J),abs(h))):
            H=sum(at(h1,x)-f[x]*Q[x] for x in range(N))-sum(A[x,y]*Q[x]@Q[y]+Jp[x,y]*at(s[1],x)@at(s[1],y) for x in range(N) for y in range(x))
            w,v=np.linalg.eigh(H); r=np.exp(-(w-w[0])/T); r/=r.sum(); M=[v.conj().T@q@v for q in Q]; dw=w[:,None]-w[None]
            with np.errstate(all='ignore'): L=np.where(abs(dw)<1e-9,r[:,None]/T,(r[None]-r[:,None])/dw)
            out.append([np.real(np.sum(r*np.diag(m))) for m in M]+[np.real(np.sum(L*M[0]*M[y].T)) for y in range(N)])
        g=min(np.array(out[1])-abs(np.array(out[0]))); bad+=g<-1e-9; mar=min(mar,g)
    print("doublets with exchange of any signs: 150 random cases, violations %d, smallest margin %.1e"%(bad,mar))
    # J_- cannot be removed: 3 atoms with bonds -c, then N/3 such triangles with an extra l/N between all atoms, at T=a=1, I=1/2
    c,l,G=.99,2.95,.01; J=-c*(np.ones((3,3))-np.eye(3)); q=np.exp(-4*c)
    ch=chi(J,G,1.,.5,1.,np.zeros(3)).sum()/3; print("triangle: response %.6f > %.6f > 1/l=%.6f, chi_1=%.6f, J_+=%.2f"%(ch,(1+3*q)/(3+q)/np.cosh(G)**3,1/l,chi1(1.,G,1.,.5),max(c,l-2*c)))
    z=lambda h:np.trace(__import__("scipy.linalg",fromlist=["expm"]).expm(-TH(h))); X2=np.array([[0,1],[1,0.]]); Z2=np.diag([1.,-1]); o=lambda A,i:reduce(np.kron,[A if j==i else np.eye(2) for j in range(3)])
    def TH(h): return -G*sum(o(X2,i) for i in range(3))+c*sum(o(Z2,i)@o(Z2,j) for i in range(3) for j in range(i))-sum(h[i]*o(Z2,i) for i in range(3))
    pr=lambda h:np.log(sum(z([h+s/2 for s in e]) for e in itertools.product((1,-1),repeat=3)))/3
    print("gain of pressure in a field: %.2e"%max(pr(h)-pr(0)-h*h/2/l for h in np.arange(.02,1.5,.02)))
