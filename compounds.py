# Nuclear ferromagnetism in PrNi5, and the true exchange in praseodymium metal.
#   input for PrNi5: enhancement factor 1+K, and nuclear exchange JN (mK), both measured. With e=a^2/Gamma we have
#   K=nu*Ac/(1-R), JN=e*R/(1-R), e=A^2*c, where nu=(g_J mu_B)/(g_N mu_N), with A=52.5 mK and nuclear moment 4.2754 mu_N
#   output: T_G' (cubic lattice, J'=0), T_1', T_1, in mK, and T_G' on the simple hexagonal lattice, with 6+2 equal neighbors
import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e
from scipy.integrate import quad
from oneatom import chi1
from doublet import chi_atom
A,I,Gam=.0525,2.5,19.; nu=.8*1836.15267/(4.2754/2.5)
def W(Ja,Jc):                      # average of 1/(2Ja(2-cos p1-cos p2)+2Jc(1-cos p3))
    return quad(lambda t:i0e(2*Ja*t)**2*i0e(2*Jc*t),0,np.inf,epsabs=1e-11,limit=400)[0]
def T(l,R,e,f):
    a=np.sqrt(e*Gam); return 1e3*np.exp(brentq(lambda y:R*Gam*f(np.exp(y),a)-l,np.log(1e-6),np.log(1.)))
G=6*W(1,1)
two=lambda t,a:chi1(t,Gam,a,I); dou=lambda t,a:chi_atom(t,I,2*Gam,a)
def row(K,JN):
    E=A*K/nu*1e3; R=JN/E; e=E*(1-R)*1e-3        # E=e/(1-R), so that JN=E*R
    return R,1e3*e,T(G,R,e,dou),T(8*W(1,1),R,e,dou),T(1,R,e,dou),T(1,R,e,two)
if __name__=="__main__":
    print("W for the cubic lattice, times 6: %.6f; electronic over nuclear moment %.1f"%(G,nu))
    print("1+K  JN(mK)   R    a^2/Gamma  T_G'(cubic) T_G'(hexagonal) T_1'  T_1   (mK)")
    for K in (11.2,13.5):
        for JN in (.16,.20,.24): print("%.1f %.2f  "%(1+K,JN)+"  ".join("%.3f"%x for x in row(K,JN)))
    print("hexagonal lattice, W*(6Ja+2Jc) for Jc/Ja=",[(r,round((6+2*r)*W(1,r),3)) for r in (.5,1,1.84,2,4)])
    D,lo,hi=3.52,1.0,4.1; w=(hi**2-lo**2)/D**2; g=D*11.6045/2; a=np.sqrt(10)*A
    print("metal: J_+/G=%.3f, J_-/G=%.3f, difference %.3f, no order above %.1f K"%(1-lo**2/D**2,1-hi**2/D**2,w,brentq(lambda t:w*g*chi1(t,g,a,I)-1,1,100)))
    print("picture, 1+K=12.2: lower bound (hexagonal), mean field, upper bound, as functions of JN"); X=np.arange(.10,.301,.02); Y=[row(11.2,x) for x in X]
    for k in (3,4,5): print(" ".join("(%.2f,%.3f)"%(x,y[k]) for x,y in zip(X,Y)))
