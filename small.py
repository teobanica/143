# Both components coupled, J'=J, at small R: the operator B=U t1 U*, with U the rotation of the atom, on rings of N atoms (d=1).
# With al=a/G, g=(2I+1)/2, q=I(I+1)-1/4, la=g*al/sqrt(1+q*al^2), and t=(t1,t2) the spin 1/2 on the nuclear states |I3|=1/2:
#   e=<S1 B+B S1>/2 is compared with la/4, and c=<[B,[H,B]]> with J*la^2*sum_y <t2_x t2_y>, in the rotated frame.
# We verify as well that X >= e^2/(T<B^2>+c/4), that |<PQ>| <= <P><Q> for words P in S1,I1 and Q in S2,I2 of even length (the others vanish by symmetry), and the formulas for U.
import numpy as np
from functools import reduce
def spin(I):
    n=int(2*I+1); m=I-np.arange(n); p=np.diag(np.sqrt(I*(I+1)-m[1:]*(m[1:]+1)),1); return (p+p.T)/2,(p-p.T)/2j,m
E=lambda i,j:np.eye(3)[:,[i]]@np.eye(3)[[j]]
S=[E(0,1)+E(1,0),E(0,2)+E(2,0)]; K=[E(1,0)-E(0,1),E(2,0)-E(0,2)]; Ne=np.diag([0,1,1])
kr=lambda *A:reduce(np.kron,A); com=lambda A,B:A@B-B@A
def test(N,I,G,a,R,T,rng=None):
    I1,I2,m=spin(I); n=len(m); e3,en=np.eye(3),np.eye(n); D=2*G; J=R*G/2
    P=np.diag((abs(m)==.5)*1.); t=[P@A@P/((2*I+1)/2) for A in (I1,I2)]
    s=[kr(A,en) for A in S]; k=[kr(A,en) for A in K]; i=[kr(e3,A) for A in (I1,I2)]
    al=a/G; g=I+.5; la=g*al/np.sqrt(1+(I*(I+1)-.25)*al**2); V=sum(kr(S[j],(I1,I2)[j]) for j in (0,1)); U=np.eye(3*n,dtype=complex)
    for r in range(n):
        f=np.eye(3*n)[:,r]; u=V@f; z=np.linalg.norm(u); u=u/z; th=np.arctan(al*z)/2
        U+=(np.cos(th)-1)*(np.outer(f,f)+np.outer(u,u.conj()))+np.sin(th)*(np.outer(u,f)-np.outer(f,u.conj()))
    rot=lambda A:U@A@U.conj().T; B=rot(kr(e3,t[0])); P1=kr(np.diag([1,0,0]),P)
    h1=rot(P1)@(D*kr(Ne,en)-a*V)-G*(1-np.sqrt(1+(I*(I+1)-.25)*al**2))*rot(P1); assert abs(h1).max()<1e-10*max(1,a)   # ground space
    assert max(abs(P1@U.conj().T@s[j]@U@P1-la*P1@kr(e3,t[j])@P1).max() for j in (0,1))<1e-12                        # S^i becomes la*t^i
    d=3*n; at=lambda A,x:kr(np.eye(d**x),A,np.eye(d**(N-1-x)))
    h=D*kr(Ne,en)-a*sum(s[j]@i[j] for j in (0,1))
    H=sum(at(h,x) for x in range(N))-J*sum(at(s[j],x)@at(s[j],(x+1)%N) for x in range(N) for j in (0,1))
    w,v=np.linalg.eigh(H); rho=np.exp(-(w-w[0])/T); rho/=rho.sum(); av=lambda A:np.real(np.sum(rho*np.einsum('ij,ij->j',v.conj(),A@v)))
    b=at(B,0); s0=at(s[0],0); M=v.conj().T@s0@v; dw=w[:,None]-w[None]; dr=rho[None]-rho[:,None]
    with np.errstate(all='ignore'):
      X=np.sum(abs(M)**2*np.where(abs(dw)<1e-12*G,rho[:,None]/T,dr/dw))
    c=av(com(b,com(H,b))); e=av(s0@b+b@s0)/2
    tt=sum(av(at(rot(P1@kr(e3,t[1])),0)@at(rot(P1@kr(e3,t[1])),y%N)) for y in (1,-1)); p=av(at(rot(P1),0))
    bad=None
    if rng is not None:
        L=[[at(s[j],x) for x in range(N)]+[at(i[j],x) for x in range(N)] for j in (0,1)]
        for _ in range(200):
            q=2*rng.integers(1,3,2); W=[(j,rng.integers(2*N)) for j in (0,1) for _ in range(q[j])]; rng.shuffle(W)
            word=lambda js:reduce(np.matmul,[L[j][x] for j,x in W if j in js],np.eye(d**N))
            z=np.sum(rho*np.einsum('ij,ij->j',v.conj(),word((0,1))@v)); bad=max(-9. if bad is None else bad,abs(z)-av(word((0,)))*av(word((1,))))
    return p,av(at(kr(Ne,en),0)),e/(la/4),(c/(J*la**2*tt) if abs(tt)>1e-12 else 0),(X*(T*av(b@b)+c/4)/e**2 if abs(e)>1e-12 else 0),bad
if __name__=="__main__":
    rng=np.random.default_rng(1); print(" N   I    R     a/G    prob   <N>    e-ratio c-ratio  X-test  max of |<PQ>|-<P><Q>")
    for N,I in ((2,.5),(2,1.5),(2,2.5),(3,.5)):
        for R,a in ((.1,.1),(.03,.03),(.01,.01),(.01,1.),(.01,10.)):
            la=(I+.5)*a/np.sqrt(1+(I*(I+1)-.25)*a*a); T=R*la**2/50; o=test(N,I,1.,a,R,T,rng if N*I<4 else None)
            print("%2d %.1f %.2f %.5f  %.4f %.5f %.4f %.4f %.4f"%((N,I,R,a)+o[:-1]),"not tested" if o[-1] is None else "%.1e"%o[-1])
    print("the same maximum at larger couplings: %.1e"%max(test(2,I,1.,a,R,T,rng)[-1] for I in (.5,1.,1.5) for a in (.5,2.) for R in (.5,2.) for T in (.1,1.)))
