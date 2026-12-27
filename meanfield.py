# 2 singlets, 3 cells with exchange -c between them (triangle, J_+=c, J_-=-2c), each cell having n atoms, exchange -c/n between atoms
#   mean field transition at c*chi_1(T)=1, although the signs cannot be satisfied. O(p)=<|(1/3)sum_x exp(ipx) m_x|^2>, p=2pi/3, m_x = average in a cell
#   part 1: a=0, collective spins, n up to 10. part 2: with nuclei, I=1/2, n up to 3, and the 2 bounds coming from the proof
import numpy as np, itertools
from math import comb
from functools import reduce
from scipy.optimize import brentq,minimize_scalar
from oneatom import chi1
def spin(j):
    m=j-np.arange(int(2*j+1)); p=np.diag(np.sqrt(j*(j+1)-m[1:]*(m[1:]+1)),1); return np.diag(2*m),p+p.T        # sums of sigma^z, sigma^x
def cells(n,a):                   # one cell: list of (weight, M, H_0), M=sum of sigma^z, over the nuclear states (I=1/2) and the collective spins
    L=[]
    for k in (range(n+1) if a else [0]):
        for i in range(k//2+1):
            for l in range((n-k)//2+1):
                (z1,x1),(z2,x2)=spin(k/2-i),spin((n-k)/2-l); e1,e2=np.eye(len(z1)),np.eye(len(z2)); mu=lambda N,i:comb(N,i)-(comb(N,i-1) if i else 0)
                L.append((comb(n,k)*mu(k,i)*mu(n-k,l),np.kron(z1,e2)+np.kron(e1,z2),-np.kron(x1,e2)-np.kron(e1,x2)-a/2*(np.kron(z1,e2)-np.kron(e1,z2))))
    return L
def run(n,c,a,T):                 # returns <m_x^2>, <m_x m_y>, log Z, Gamma=1
    L=cells(n,a); Z=A=B=0; E0=None; out=[]
    for t in itertools.combinations_with_replacement(range(len(L)),3):
        w=np.prod([L[i][0] for i in t],dtype=float)*len(set(itertools.permutations(t))); d=[len(L[i][1]) for i in t]
        op=lambda X,i:reduce(np.kron,[X if j==i else np.eye(d[j]) for j in range(3)]); M=[op(L[t[i]][1],i) for i in range(3)]
        H=sum(op(L[t[i]][2],i) for i in range(3))+c/n*(M[0]@M[1]+M[1]@M[2]+M[0]@M[2]); e,v=np.linalg.eigh(H); z=np.stack([(v*v).T@np.diag(m) for m in M])
        q=[(v*v).T@np.diag(M[i]*M[i])/n**2 for i in range(3)]; r=[(v*v).T@(np.diag(M[i])*np.diag(M[j]))/n**2 for i,j in ((0,1),(1,2),(0,2))]
        out.append((w,e,sum(q)/3,sum(r)/3))
    e0=min(e[0] for _,e,_,_ in out)
    for w,e,q,r in out: p=w*np.exp(-(e-e0)/T); Z+=p.sum(); A+=p@q; B+=p@r
    return A/Z,B/Z,np.log(Z)-e0/T
def logz(h,a,T): return np.log(sum(2*np.cosh(np.hypot(1,h+a*s)/T) for s in ((-.5,.5) if a else (0,))))
def eta(c,a,T):                   # gain of the product states with magnetizations m*cos(2 pi x/3+t), per atom, energy units
    P=lambda h:T*logz(h,a,T); mu=lambda h:(P(h+1e-5)-P(h-1e-5))/2e-5; F=lambda m:0 if m<1e-9 else (lambda h:h*m-P(h)+P(0))(brentq(lambda h:mu(h)-m,0,200))
    return max(sum(c/2*(m*np.cos(2*np.pi*x/3+t))**2-F(abs(m*np.cos(2*np.pi*x/3+t))) for x in range(3))/3 for m in np.linspace(.02,.95,60) for t in np.linspace(0,np.pi/3,13))
if __name__=="__main__":
    c=1.5
    for a,ns in ((0,(1,2,4,6,8,10)),(1.,(1,2,3))):
        g=lambda T:chi1(T,1.,a,.5) if a else np.tanh(1/T); Tm=brentq(lambda T:c*g(T)-1,.05,20)
        print("a=%.0f: mean field transition at T=%.4f, condition with J_- only above T=%s"%(a,Tm,"%.4f"%brentq(lambda T:3*c*g(T)-1,.05,50)))
        for f in (1.3,.6):
            T=f*Tm; row=[]; bad=0; k=1/g(T); 
            if f>1: d=(k-c)/2; j=c+d; K=2*(j/2/T*(T/(k-j)+1/T))/(d/T)
            else: et=eta(c,a,T)
            for n in ns:
                A,B,lz=run(n,c,a,T); O=(A-B)/3; row.append((n,round(float(A),4),round(float(n*O),4))); base=3*n*logz(0,a,T)
                bad+=lz<base-1e-9; bad+=(n*O>K) if f>1 else (A<2*et/c)+(lz<base+3*n*et/T-1e-6)
            print("  T=%.2f*T_mf: (n, <m^2>, n*O)="%f,row,"bound for n*O: %.2f,"%K if f>1 else "lower bound for <m^2>: %.4f,"%(2*et/c),"violations",bad)
