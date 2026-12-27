# singlet and doublet with quantum nuclei: the function chi_1', and the estimates for n atoms, or for many weak bonds
#   part 1: closed formula for chi_1', against the spectral formula, and its monotony
#   part 2: pressure of one atom in a field, p(h)-p(0)<=chi_1'*h^2/2
#   part 3: n atoms with exchange j/n on both components, log Z-n*log z<=2C-log(1-j*chi_1'), C=b^2*j*b0/8, b=1/T, b0=norm of [S,[H,S]]
#   part 4: Gaussian interpolation W(t) for 2 atoms, derivative of log W against the averages, and against the double commutators
import numpy as np
from functools import reduce
def spin(I):
    m=I-np.arange(int(2*I+1)); p=np.diag(np.sqrt(I*(I+1)-m[1:]*(m[1:]+1)),1); return (p+p.T)/2,(p-p.T)/2j,np.diag(m)
def atom(I,D,a):                                   # H, S1, S2 for one atom with its nucleus
    I1,I2,I3=spin(I); S1=np.zeros((3,3)); S2=S1.copy(); S1[0,1]=S1[1,0]=S2[0,2]=S2[2,0]=1; e=np.eye(len(I1))
    return np.kron(np.diag([0,D,D]),e)-a*(np.kron(S1,I1)+np.kron(S2,I2)),np.kron(S1,e),np.kron(S2,e)
def xi(T,I,D,a):                                   # closed formula, energies measured from the biggest one
    m=np.arange(-I,I+1); d=len(m); x=D*D/4+a*a*(I*(I+1)-m*m); E=np.sqrt(x); s=E.max()
    f=(np.exp((E-s)/T)-np.exp(-(E+s)/T))/E; c=np.exp((E-s)/T)+np.exp(-(E+s)/T); N=f.sum()
    for i in range(d-1):
        k=I*(I+1)-m[i]*m[i+1]
        if abs(2*m[i]+1)>.1: N+=k*(f[i]-f[i+1])/(2*m[i]+1)
        else: N+=k*a*a*f[i]*(s/T/np.tanh(s/T)-1)/(2*s*s)
    return N/(c.sum()+d*np.exp(-(D/2+s)/T))
def gibbs(H,T):
    w,v=np.linalg.eigh(H); p=np.exp((w[0]-w)/T); return w,v,p
def duh(H,X,T):                                    # average of X^2, normalized Duhamel average, log Z
    w,v,p=gibbs(H,T); Z=p.sum(); y=(w[:,None]-w[None,:])/2/T; Y=abs(v.conj().T@X@v)**2*(p[:,None]+p[None,:])/2/Z
    return Y.sum(),(Y*np.divide(np.tanh(y),y,out=np.ones_like(y),where=abs(y)>1e-12)).sum(),np.log(Z)-w[0]/T
lz=lambda H,T:duh(H,H*0,T)[2]
def at(X,i,n): return reduce(np.kron,[X if j==i else np.eye(len(X)) for j in range(n)])
if __name__=="__main__":
    rng=np.random.default_rng(3); err=0; bad=0; cases=0
    for I in (.5,1,1.5,2,2.5,3,3.5):
        for a in (.1,.7,3.,12.):
            H,S,_=atom(I,2.,a); last=np.inf
            for T in (.02,.1,.4,1.5,6.):
                x=xi(T,I,2.,a); err=max(err,abs(duh(H,S,T)[1]/T/x-1)); bad+=x>last*(1+1e-13); last=x; cases+=1
    print("part 1: %d cases, biggest relative error %.1e, violations of the monotony %d"%(cases,err,bad))
    bad=cases=0; mar=9
    for I in (.5,1,1.5,2.5):
        for a in (.2,1.,4.):
            H,S,S2=atom(I,2.,a)
            for T in (.05,.3,1.,3.):
                x=xi(T,I,2.,a); z=lz(H,T)
                for h in (.05,.3,1.,3.,10.): g=x*h*h/2-T*(lz(H-h*S,T)-z); mar=min(mar,g); bad+=g<-1e-9; cases+=1
    print("part 2: %d cases, smallest margin %.1e, violations %d"%(cases,mar,bad))
    bad=cases=0; mar=9
    for I in (.5,1):
        for a in (.3,1.,3.):
            H,S,S2=atom(I,2.,a); cc=S@(H@S-S@H)-(H@S-S@H)@S; b0=np.linalg.norm(cc,2)
            for T in (.3,1.,2.):
                x=xi(T,I,2.,a); z=lz(H,T)
                for n in ((1,2,3) if I==.5 else (1,2)):
                    M=[sum(at(X,i,n) for i in range(n)) for X in (S,S2)]; H0=sum(at(H,i,n) for i in range(n))
                    for r in (.3,.7,.95):
                        j=r/x; C=j*b0/8/T**2; g=2*C-np.log(1-r)-(lz(H0-j/2/n*(M[0]@M[0]+M[1]@M[1]),T)-n*z); mar=min(mar,g); bad+=g<-1e-9; cases+=1
    print("part 3: %d cases, smallest margin %.1e, violations %d"%(cases,mar,bad))
    bad=cases=0; err=0; gx,gw=np.polynomial.hermite_e.hermegauss(60); gw=gw/gw.sum()
    for _ in range(6):
        a,T=rng.uniform(.2,2),rng.uniform(.4,2); H,S,S2=atom(.5,2.,a); v=rng.normal(size=4); v*=np.sqrt(.8/xi(T,.5,2.,a))/np.linalg.norm(v)
        X=v[0]*at(S,0,2)+v[1]*at(S2,0,2)+v[2]*at(S,1,2)+v[3]*at(S2,1,2); H0=at(H,0,2)+at(H,1,2)
        def W(t): return sum(w*np.exp(lz(H0-t/2*X@X-np.sqrt((1-t)*T)*g*X,T)) for g,w in zip(gx,gw))
        for t in (.2,.5,.8):
            num=(np.log(W(t+1e-4))-np.log(W(t-1e-4)))/2e-4; q=c=s=0
            for g,w in zip(gx,gw):
                K=H0-t/2*X@X-np.sqrt((1-t)*T)*g*X; A,B,l=duh(K,X,T); e=w*np.exp(l); s+=e; q+=e*(A-B); u,vv,p=gibbs(K,T); Q=X@(K@X-X@K)-(K@X-X@K)@X
                c+=e*np.real(np.einsum("ki,kl,li,i",vv.conj(),Q,vv,p))/p.sum()
            err=max(err,abs(num-q/s/2/T)); bad+=q/s/2/T>c/s/8/T**2+1e-9; cases+=1
    print("part 4: %d cases, formula for the derivative up to %.1e, violations %d"%(cases,err,bad))
