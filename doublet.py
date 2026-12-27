# Singlet-doublet atoms with quantum nuclei: H = D n - J1 SxSx - J2 SySy - a(Sx Ix + Sy Iy) - b Sz Iz.
# (1) sign rule for traces of words, (2) one atom, (3) small tori: comparison with the 2-singlet model.
import numpy as np, itertools
from functools import reduce
from scipy.optimize import brentq
from oneatom import chi1,Tlam,GW
def spin(I):                      # Ix, Iy, Iz
    m=np.arange(I,-I-1,-1); p=np.diag(np.sqrt(I*(I+1)-m[1:]*(m[1:]+1)),1)
    return (p+p.T)/2+0j,(p-p.T)/2j,np.diag(m)+0j
def el():                         # basis 0,x,y
    X=np.zeros((3,3),complex);Y=X.copy();X[0,1]=X[1,0]=1;Y[0,2]=Y[2,0]=1
    return X,Y,-1j*(X@Y-Y@X),np.diag([0.,1,1])
def words(X,Y,n=None,L=8,trials=20000,seed=1):
    # minimum over words of the trace of products of X+, X-, Y+, -Y-, with factors exp(-t(n+n')) in between
    d=len(X);e=np.eye(d);P=lambda A,s:np.kron(A,e)+s*np.kron(e,A)
    O=[P(X,1),P(X,-1),P(Y,1),-P(Y,-1)]; rng=np.random.default_rng(seed); lo=0; big=0
    N=None if n is None else np.diag(P(n,1)).real
    def tr(w,ts):
        M=np.eye(d*d,dtype=complex)
        for o,t in zip(w,ts): M=M@O[o]@(np.diag(np.exp(-t*N)) if n is not None else np.eye(d*d))
        return np.trace(M)
    for l in range(1,6):
        for w in itertools.product(range(4),repeat=l):
            t=tr(w,rng.exponential(1,l)); assert abs(t.imag)<1e-9*(1+abs(t)); lo=min(lo,t.real); big=max(big,t.real)
    for _ in range(trials//10):
        l=rng.integers(6,L+7); t=tr(rng.integers(0,4,l),rng.exponential(.7,l)); lo=min(lo,t.real/(1+abs(t))); big=max(big,t.real)
    return lo,big
def duh(w,v,A,B,b):               # int_0^b <A(u)B> du
    p=np.exp(-b*(w-w[0]));Z=p.sum();dE=w[:,None]-w[None,:]
    K=np.where(abs(dE)<1e-9,b*p[:,None],(p[None,:]-p[:,None])/np.where(abs(dE)<1e-9,1,dE))
    return ((K*(v.conj().T@A@v)*(v.conj().T@B@v).T).sum()/Z).real
def atom(I,D,a,ay=None,b=0.):
    X,Y,Z,n=el(); Ix,Iy,Iz=spin(I); e=np.eye(len(Ix)); ay=a if ay is None else ay
    return D*np.kron(n,e)-a*np.kron(X,Ix)-ay*np.kron(Y,Iy)-b*np.kron(Z,Iz),np.kron(X,e),np.kron(Y,e)
def chi_atom(T,I,D,a,b=0.):
    H,X,Y=atom(I,D,a,b=b); w,v=np.linalg.eigh(H); return duh(w,v,X,X,1/T)
def cluster(N,J1,J2,I,D,a,T,ay=None,ring=True):   # returns chi(p) for all p, local chi, for the component x
    H1,X,Y=atom(I,D,a,ay); d=len(H1); op=lambda A,i:reduce(np.kron,[A if j==i else np.eye(d) for j in range(N)])
    H=sum(op(H1,i) for i in range(N)); Xs=[op(X,i) for i in range(N)];Ys=[op(Y,i) for i in range(N)]
    for i in range(N): H=H-J1*Xs[i]@Xs[(i+1)%N]-J2*Ys[i]@Ys[(i+1)%N]
    w,v=np.linalg.eigh(H); C=[duh(w,v,Xs[0],Xs[i],1/T) for i in range(N)]
    return [sum(C[i]*np.cos(2*np.pi*q*i/N) for i in range(N)) for q in range(N)],C[0]
if __name__=="__main__":
    X,Y,Z,n=el(); print("words, electrons: min %.2e, max %.1e"%words(X,Y,n))
    for I in (.5,1,1.5,2,2.5): print("words, nuclei I=%.1f: min %.2e, max %.1e"%((I,)+words(*spin(I)[:2],trials=4000)))
    mu=np.sqrt(10.);A=.0525;D=3.52*11.6045;G=D/2;a=mu*A;I=2.5
    print("one atom of praseodymium, T in mK, b=0 and b=A:")
    def root(l,R,b): return brentq(lambda x:R*G*chi_atom(np.exp(x),I,D,a,b)-l,np.log(1e-5),np.log(300.))
    print("  R    T_G(2 singlets) T_G(doublet)  same,b=A   MF(doublet)  T_1(2 singlets)")
    for R in (.1,.3,.5,.7,.8,.9,.92,.95,1.):
        print("%5.2f %12.3f %12.3f %12.3f %12.3f %12.3f"%(R,1e3*Tlam(GW,R,G,a,I),*[1e3*np.exp(root(l,R,b)) for l,b in ((GW,0),(GW,A),(1,0))],1e3*Tlam(1,R,G,a,I)))
    print("small rings, D=2, G=1:"); cnt=[0]*5; bad=[0]*5; iso=9
    for N,I in ((2,.5),(2,1.),(2,1.5),(2,2.5),(3,.5),(4,.5)):
        for R in (.4,1.,1.4):
            for a in (.1,.6,1.5):
                for T in (.05,.3,1.):
                    if N==4 and (T==.05 or a==.6): continue
                    c1=chi_atom(T,I,2.,a); J=R/2
                    s0,_=cluster(N,J,0,I,2.,a,T,ay=0.)       # classical nuclei, inert level y
                    one,l1=cluster(N,J,0,I,2.,a,T); two,l2=cluster(N,J,J,I,2.,a,T)
                    c2=chi1(T,1.,a,I); t=[s0[0]-one[0],one[0]-two[0],l1-c1,1/s0[0]-(1/c2-R)]
                    if N!=3: t.append(min(1/(R*(1-np.cos(2*np.pi*q/N)))-one[q] for q in range(1,N)))
                    for i,x in enumerate(t): cnt[i]+=1; bad[i]+=x<-1e-9
                    iso=min(iso,(l2-c1)/c1)
    print("cases",cnt,"violations",bad); print("isotropic exchange: min of (chi_loc-chi_1)/chi_1 = %.4f"%iso)
