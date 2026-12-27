# One atom: 2 singlets, splitting 2*G, coupled to a nucleus of spin I by a*s*sigma^z.
# chi1(T) = susceptibility of one atom, R = J0/G, and T(lam) = the solution of J0*chi1(T) = lam.
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.special import ive
def spins(I): return np.arange(-I,I+1)
def cc(I): return I*(I+1)/3
def chi1(T,G,a,I):
    s=spins(I); E=np.sqrt(G*G+a*a*s*s); y=E/T
    w=y+np.log1p(np.exp(-2*y)); w=np.exp(w-w.max()); w/=w.sum()
    return (w*(a*a*s*s/(T*E*E)+np.tanh(y)*G*G/E**3)).sum()
def Tlam(lam,R,G,a,I):
    f=lambda x: R*G*chi1(np.exp(x),G,a,I)-lam
    lo,hi=np.log(1e-9*G),np.log(1e3*G*max(R,1))
    return np.exp(brentq(f,lo,hi)) if f(lo)>0 else 0.
def Ck(k,I):
    s=spins(I); w=np.exp((s*s-I*I)/(2*k)); return (w*s*s).sum()/w.sum()
def klam(lam,R,I): return brentq(lambda k: R*(1+Ck(k,I)/k)-lam,1e-9,1e9)
def watson(d=3): # average of 1/(1-(cos p1+...+cos pd)/d), = int_0^infty (exp(-t/d) I_0(t/d))^d dt
    f=lambda t: ive(0,t/d)**d
    return quad(f,0,50,limit=500)[0]+quad(lambda u: f(1/u**2)*2/u**3,1e-9,1/np.sqrt(50),limit=500)[0]
GW=watson()
if __name__=="__main__":
    print("G_3 = %.6f"%GW)
    I=2.5; D=3.52*11.6045; G=D/2; c=20/D; m=np.sqrt(c*D/2); a=m*.0525
    print("Pr-like: Delta=%.3f K, m^2=%.3f, a=%.4f K, C a^2/G=%.4f mK"%(D,m*m,a,1e3*cc(I)*a*a/G))
    print("  R     T_-(mK)    T_+(mK)   k_- a^2/G  k_+ a^2/G  C-formula(T_+)")
    for R in (.1,.3,.5,.7,.8,.9,.92,.95,.98,.99,1.,1.05,1.1,1.163):
        l,u=Tlam(GW,R,G,a,I),Tlam(1,R,G,a,I); e=1e3*a*a/G
        print("%5.3f %9.3f %11.3f %9.3f %s"%(R,1e3*l,1e3*u,e*klam(GW,R,I),"%9.3f %9.3f"%(e*klam(1,R,I),e*cc(I)*R/(1-R)) if R<1 else ""))
    I=3.5; D=.69*11.6045; G=D/2; a=6.551*3.36e-3*11.6045
    print("HoF3 numbers, R=0.86: T_+=%.3f K, T_-=%.3f K, C a^2/G=%.4f K"%(Tlam(1,.86,G,a,I),Tlam(GW,.86,G,a,I),cc(I)*a*a/G))
    for x in (1e-2,1e-3,1e-4,1e-5): # at R=1: T_+ against 2G/log(...)
        T=Tlam(1,1.,1.,x,2.5); print("R=1, a/G=%.0e: T_+/G=%.4f, 1/log(G/a)=%.4f"%(x,T,1/np.log(1/x)))
