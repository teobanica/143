# singlet and doublet with quantum nuclei: the nuclei are ordered when the electrons are. Ring of N atoms, I=1/2 or 1, field h on the electrons
#   m=<S1>, r=<I1>, bound r >= l*D0*m/(2(1+I*l/T)), l=min(a,m*T/(4I)), D0=b^2/(T*b+a*I/4), b=1/4 for I half-integer, b=I(I+1)exp(-4aI/T)/3 in general
import numpy as np
from replicas import spin,atom,at,gibbs
if __name__=="__main__":
    bad=cases=0; q=9
    for I,N in ((.5,2),(.5,3),(1,2)):
        for a in (.1,.5,2.):
            H,S,S2=atom(I,2.,a); J1=np.kron(np.eye(3),spin(I)[0]); H0=sum(at(H,i,N) for i in range(N)); M=sum(at(S,i,N) for i in range(N))
            for J in (.3,1.5):
                for f in (0,1):
                    E=H0-J*sum(at(X,i,N)@at(X,(i+1)%N,N)*c for i in range(N) for X,c in ((S,1),(S2,f)))
                    for h in (.01,.3):
                        for T in (.1,.5,2.):
                            w,v,p=gibbs(E-h*M,T); av=lambda X:np.real(np.einsum("ki,kl,li,i",v.conj(),X,v,p))/p.sum(); m,r=av(at(S,0,N)),av(at(J1,0,N))
                            b=.25 if I==.5 else I*(I+1)*np.exp(-4*a*I/T)/3; D0=b*b/(T*b+a*I/4); l=min(a,m*T/4/I); B=l*D0*m/2/(1+I*l/T); bad+=r<B; q=min(q,r/B); cases+=1
    print("%d cases, violations %d, smallest quotient between the nuclear magnetization and its bound %.2f"%(cases,bad,q))
