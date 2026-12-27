# Numbers for praseodymium metal.
# Mean field theory of the singlet-doublet atom with its nucleus: moments, and the squeezed metal.
import numpy as np
from scipy.optimize import brentq
from doublet import el,spin
from oneatom import Tlam,GW
D=3.52*11.6045;G=D/2;A=.0525;a=np.sqrt(10.)*A;I=2.5
def mf(T,R,D1,D2,a,I=2.5,J0=None): # mean field solution, returns <S1>, <I1>
    X,Y,Z,n=el();Ix,Iy,Iz=spin(I);e=np.eye(len(Ix));H0=D1*np.kron(np.diag([0,1,0]),e)+D2*np.kron(np.diag([0,0,1]),e)-a*np.kron(X,Ix)-a*np.kron(Y,Iy)
    XX=np.kron(X,e);NN=np.kron(np.eye(3),Ix)
    def av(m):
        w,v=np.linalg.eigh(H0-J0*m*XX);p=np.exp(-(w-w[0])/T);p/=p.sum()
        return [float((p*np.einsum('ij,ij->j',v.conj(),A@v)).sum().real) for A in (XX,NN)]
    if av(1e-6)[0]<1e-6: return 0.,0.
    m=brentq(lambda m:av(m)[0]-m,1e-6,1.); return av(m)
if __name__=="__main__":
    print("mean field, metal: R, T(mK), electronic moment (0.8*sqrt(10)*m, Bohr magnetons), nuclear polarization")
    for R in (.92,.93,.94):
        print(R," ".join("%g:%.3f,%.2f"%(t,.8*np.sqrt(10)*u,v/2.5) for t in (.01,8,20,30,40,45,50) for u,v in [mf(t/1e3,R,D,D,a,J0=R*G)]))
    from doublet import chi_atom
    for b in (0,A,-A): print("third hyperfine component b=%+.4f: T_1'=%.3f mK, T_G'=%.3f mK"%(b,*[1e3*brentq(lambda t:.92*G*chi_atom(t,I,D,a,b)-l,1e-3,.2) for l in (1.,GW)]))
    print("squeezed metal: P/Pc, R, T_G'(mK), mean field(mK), T_1(mK), electrons only (mK)")
    def chi(T,D1,D2,a):
        from doublet import duh
        X,Y,Z,n=el();Ix,Iy,Iz=spin(I);e=np.eye(6);H=D1*np.kron(np.diag([0,1,0]),e)+D2*np.kron(np.diag([0,0,1]),e)-a*np.kron(X,Ix)-a*np.kron(Y,Iy)
        w,v=np.linalg.eigh(H);return duh(w,v,np.kron(X,e),np.kron(X,e),1/T)
    def root(l,J0,D1,D2,a):
        f=lambda y:J0*chi(np.exp(y),D1,D2,a)-l
        return 1e3*np.exp(brentq(f,np.log(1e-4),np.log(200.))) if f(np.log(1e-4))>0 else 0
    J0=.92*G
    for x in (0,.25,.5,.75,.9,.95,1,8/7,1.1605):
        D1,D2=D*(1-.08*x),D*(1+.08*x); R=2*J0/D1
        print("%.2f %.4f %8.2f %9.2f %9.2f %9.1f"%(x,R,root(GW,J0,D1,D2,a),root(1,J0,D1,D2,a),1e3*Tlam(1,R,D1/2,a,I),root(1,J0,D1,D2,0.)))
    n=0
    for x in (0,.25,.5,.75,.9,.95,1,8/7):
        c=[chi(t,D*(1-.08*x),D*(1+.08*x),a) for t in np.exp(np.linspace(np.log(1e-3),np.log(50),400))]; n+=sum(u<=v for u,v in zip(c,c[1:]))
    print("split doublets: chi_1' is decreasing on a grid of 400 temperatures between 1 mK and 50 K, for the above pressures, violations %d"%n)
