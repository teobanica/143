# Coordinates for the pictures: electronic moment against temperature, and ordering temperature against pressure.
import numpy as np
from scipy.optimize import brentq
from metal import mf,D,G,a
from doublet import el,spin,duh
from oneatom import Tlam,GW
for R in (.92,.94):
    print(R," ".join("(%.1f,%.3f)"%(t,.8*np.sqrt(10)*mf(t/1e3,R,D,D,a,J0=R*G)[0]) for t in list(range(1,46,2))+[45.5,45.7,50,55,58,59.5,61,62.5,62.8]))
X,Y,Z,n=el();Ix,Iy,Iz=spin(2.5);e=np.eye(6)
def root(l,D1,D2):
    H=D1*np.kron(np.diag([0,1,0]),e)+D2*np.kron(np.diag([0,0,1]),e)-a*np.kron(X,Ix)-a*np.kron(Y,Iy);w,v=np.linalg.eigh(H);S=np.kron(X,e)
    return np.log10(1e3*np.exp(brentq(lambda y:.92*G*duh(w,v,S,S,np.exp(-y))-l,np.log(1e-4),np.log(200.))))
P=(0,.1,.2,.3,.4,.5,.6,.7,.75,.8,.85,.9,.93,.96,.98,.99,1,1.01,1.02,1.04,1.07,8/7,1.25,1.4,1.5)
print("lower"," ".join("(%.2f,%.3f)"%(x,root(GW,D*(1-.08*x),D*(1+.08*x))) for x in P))
print("upper"," ".join("(%.2f,%.3f)"%(x,np.log10(1e3*Tlam(1,.92/(1-.08*x),D*(1-.08*x)/2,a,2.5))) for x in P))
