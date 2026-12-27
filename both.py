# Exchange on both components, 0<=J2<=J1: check of the inequalities used for proving order, on small rings.
# X=(S1,S1)=int_0^b<S1(u)S1>du, e_i=<S_i I_i>, q=<I1^2>.
#  (1) X >= e1^2/(Tq+a e2/4)   (2) e1>=e2   (3) infrared bound, components 1 and 2
#  (4) a(e1+e2) >= f(0)-f(a)                    (5) f(0)-f(a) >= f_el(0)-f_el(aI)-T log(2I+1)
import numpy as np
from functools import reduce
from doublet import el,spin,duh
def parts(N,J1,J2,I,D,a,h=0.,nuc=True):
    X,Y,Z,n=el()
    if nuc: Ix,Iy,Iz=spin(I)
    else: Ix=Iy=np.zeros((1,1),complex)
    e=np.eye(len(Ix)); g=np.eye(3)
    H1=D*np.kron(n,e)-a*np.kron(X,Ix)-a*np.kron(Y,Iy)-h*np.kron(X,e); d=len(H1)
    op=lambda A,i:reduce(np.kron,[A if j==i else np.eye(d) for j in range(N)])
    S1=[op(np.kron(X,e),i) for i in range(N)]; S2=[op(np.kron(Y,e),i) for i in range(N)]
    H=sum(op(H1,i) for i in range(N))
    for i in range(N): H=H-J1*S1[i]@S1[(i+1)%N]-J2*S2[i]@S2[(i+1)%N]
    return H,S1,S2,op(np.kron(X,Ix),0),op(np.kron(Y,Iy),0),op(np.kron(g,Ix@Ix),0)
def free(w,T,N): return (w[0]-T*np.log(np.exp(-(w-w[0])/T).sum()))/N
if __name__=="__main__":
    bad=[0]*5; low=[9.]*5; cnt=0
    for N,I in ((2,.5),(2,1.),(2,1.5),(2,2.5),(4,.5)):
        for R in ((.3,.9,1.3) if N==2 else (.9,)):
            for q in (0,.5,1.):
                for a in ((.1,.5) if N==2 else (.5,)):
                    J=R/2; H,S1,S2,SI1,SI2,Q=parts(N,J,q*J,I,2.,a); w,v=np.linalg.eigh(H)
                    w0=np.linalg.eigvalsh(parts(N,J,q*J,I,2.,0.,0.,False)[0]); wh=np.linalg.eigvalsh(parts(N,J,q*J,I,2.,0.,a*I,False)[0])
                    for T in ((.003,.03,.3) if N==2 else (.03,)):
                        b=1/T; p=np.exp(-b*(w-w[0]));p/=p.sum(); av=lambda A:(p*np.einsum('ij,ij->j',v.conj(),A@v)).sum().real
                        e1,e2,qq=av(SI1),av(SI2),av(Q); C=[duh(w,v,S1[0],S1[i],b) for i in range(N)]; C2=[duh(w,v,S2[0],S2[i],b) for i in range(N)]
                        ir=min(1/(k*R*(1-np.cos(2*np.pi*m/N)))-sum(c[i]*np.cos(2*np.pi*m*i/N) for i in range(N)) for c,k in ((C,1),(C2,q)) if k for m in range(1,N))
                        g=free(w0,T,N)-T*np.log(2*I+1)-free(w,T,N)
                        t=[C[0]-e1**2/(T*qq+a*e2/4),e1-e2,ir,a*(e1+e2)-g,g-(free(w0,T,N)-free(wh,T,N)-T*np.log(2*I+1))]
                        cnt+=1
                        for i,x in enumerate(t): bad[i]+=x<-1e-9; low[i]=min(low[i],x)
    print(cnt,"cases, violations",[int(x) for x in bad],"smallest margins",["%.1e"%x for x in low])
