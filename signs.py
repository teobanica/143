# Checks for the algebraic lemmas on doubled spins, and the numbers used for praseodymium.
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import expm
from doublet import el,spin,chi_atom
from oneatom import Tlam,GW
# identity ((S^i)^2)^+ = ((S^(i+))^2+(S^(i-))^2)/2, and P_1=1-(S^2)^2, P_2=1-(S^1)^2
X,Y,Z,n=el(); e=np.eye(3); P=lambda A,s:np.kron(A,e)+s*np.kron(e,A)
print("squares:",[np.allclose(P(A@A,1),(P(A,1)@P(A,1)+P(A,-1)@P(A,-1))/2) for A in (X,Y)],np.allclose(e-Y@Y,np.diag([0,1,0])),np.allclose(e-X@X,np.diag([0,0,1])))
# generators on spinors: u=(A-B,A+B,C+D,C-D)/sqrt(2), with A=z+w+, B=z-w-, C=z+w-, D=z-w+, I1=sigma_z/2, I2=sigma_x/2
sz,sx,one=np.diag([.5,-.5]),np.array([[0,.5],[.5,0]]),np.eye(2); K=np.kron
U=np.array([[1,0,0,-1],[1,0,0,1],[0,1,1,0],[0,1,-1,0]])/np.sqrt(2)   # rows u_i in the basis ++,+-,-+,--
E=lambda i,j:np.array([[float((p,q) in ((i,j),(j,i))) for q in range(1,5)] for p in range(1,5)])
G4=[K(sz,one)+K(one,sz),K(sz,one)-K(one,sz),K(sx,one)+K(one,sx),-(K(sx,one)-K(one,sx))]
print("generators P12,P34,P23,P41:",[np.allclose(U@g@U.T,E(*p)) for g,p in zip(G4,((1,2),(3,4),(2,3),(4,1)))])
def Cperp(kk,I):
    A=spin(I)[0]; m=np.diag(spin(I)[2]).real; E=m*m/2/kk; E=E-E.min(); p=np.exp(-E); d=E[:,None]-E[None,:]
    K=np.where(abs(d)<1e-12,p[:,None],(p[None,:]-p[:,None])/np.where(abs(d)<1e-12,1,d)); return (K*abs(A)**2).sum()/p.sum()
for I in (.5,1.5,2.5): print("I=%.1f: C_perp(0)=%.4f=(2I+1)^2/16=%.4f, C_perp(inf)=%.4f"%(I,Cperp(1e-3,I),(2*I+1)**2/16,Cperp(1e6,I)))
for I in (1,2): print("I=%d: C_perp(k)/k -> %.4f = 2I(I+1)"%(I,Cperp(1e-3,I)/1e-3))
D=3.52*11.6045;G=D/2;a=np.sqrt(10.)*.0525;I=2.5
for t in (50,60): print("T_1=%d mK at R=%.4f"%(t,brentq(lambda R:1e3*Tlam(1,R,G,a,I)-t,.5,.99)))
q=brentq(lambda kk:.92*(1+Cperp(kk,I)/kk)-GW,.1,50); print("R=.92: limit formula T_G=%.3f mK"%(1e3*q*a*a/G))
print("T_G doublet:"," ".join("(%.3f,%.3f)"%(R,np.log10(1e3*np.exp(brentq(lambda x:R*G*chi_atom(np.exp(x),I,D,a)-GW,np.log(1e-7),3)))) for R in (.03,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1,1.1,1.163)))
