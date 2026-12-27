# Spherical version of the model with 2 singlets, on Z^3: at the order threshold z-J_0=mu=C*a^2/T, and
#   integral over p of sqrt(G/(mu+e))*coth(sqrt(G*(mu+e))/T)+T/e-T/(mu+e) = 1,  e=J_0*(1-gamma_p)
# The cube is cut into 3 pyramids, p=(r,rs,rt), with r=pi*exp(-v), so that small momenta are well resolved.
import numpy as np
from scipy.optimize import brentq
def points(n,m,V=90.):
    x,w=np.polynomial.legendre.leggauss(n); x=(x+1)/2; w=w/2; g,h=np.polynomial.legendre.leggauss(20)
    v=np.concatenate([(k+(g+1)/2)*V/m for k in range(m)]); hv=np.tile(h/2*V/m,m); r=np.pi*np.exp(-v)
    f=lambda p:2*np.sin(p/2)**2; R,S,U=r[:,None,None],x[None,:,None],x[None,None]
    return ((f(R)+f(R*S)+f(R*U))/3).ravel(),(3*(R**3*hv[:,None,None])*w[None,:,None]*w[None,None]/np.pi**3).ravel()
E,W=points(16,45)
Gh=np.sum(W/np.sqrt(E)); Rc=Gh**2
def F(T,R,a,C):          # G=1, the difference 1/sqrt(mu+e)-1/sqrt(e) being computed without cancellations
    e=R*E; mu=C*a*a/T; r=np.sqrt(mu+e); q=np.sqrt(e); x=np.minimum(2*r/T,700.)
    return np.sum(W*(2/r/np.expm1(x)+T*mu/(e*(e+mu))-mu/(r*q*(r+q))))+(np.sqrt(Rc/R)-1)
def Tc(R,a,C): return np.exp(brentq(lambda x:F(np.exp(x),R,a,C),np.log(1e-22),np.log(5.),xtol=1e-12))
if __name__=="__main__":
    print("Watson integral %.6f, integral of (1-gamma)^(-1/2) %.6f, spherical threshold R_c %.6f"%(np.sum(W/E),Gh,Rc)); C=35/12
    print("threshold: a/G, T/G, T^3/(C a^2) , ratio with ((4C/pi^2)(a/G)^2 log(G/a))^(1/3), pi^2 T^3/2b-(L-log L)")
    for a in 10.**-np.array([1,2,4,8,16,24]): T=Tc(Rc,a,C); b=C*a*a; L=np.log(1/b); print("%.0e %.4e %.4f %.4f %.4f"%(a,T,T**3/b,T/((4*C/np.pi**2)*a*a*np.log(1/a))**(1/3),np.pi**2*T**3/2/b-(L-np.log(L))))
    a=np.sqrt(10)*.0525/20.42392; print("praseodymium numbers at the threshold: T=%.3f K"%(20.42392*Tc(Rc,a,C)))
    for r in (.5,.8,.92/1.,.99): print("R/R_c=%.2f: T/(a^2/G)"%r,[round(Tc(r*Rc,a,C)/a**2,3) for a in (1e-2,1e-3,1e-4)])
