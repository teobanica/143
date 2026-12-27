# The threshold R_c of the electrons, 2 singlets on the cubic lattice, with rational numbers: 1.016 <= R_c <= 1.208
#   lower bound: 5J*chi < 1 for a pair of atoms, where Gamma^2*chi <= (E+J)^2/(2E), E=sqrt(4Gamma^2+J^2)
#   upper bound: R > F_3*m for m=<sigma^x> at the center of a star with 6 neighbors, F_3 being bounded with 501 terms
from fractions import Fraction as F
from math import isqrt
def root(x,n=10**20): k=isqrt(x.numerator*n*n//x.denominator); return F(k,n),F(k+1,n)
if __name__=="__main__":
    from electrons import watson
    K=watson()[1]; assert K<F('1.244041'); print("F_3 < 1.244041")
    R=F('1.016'); J=R/6; lo,hi=root(4+J*J); x=5*J*(hi+J)**2/(2*lo); assert x<1; print("R=1.016: 5J*chi < %.5f"%(float(x)+1e-5))
    R=F('1.208'); lo,hi=root(4+R*R/6); u,v=R*R/6/(2+hi)**2,R*R/6/(2+lo)**2; m=1-2*u/(1+v+6*v*v); assert F('1.244041')*m<R; print("R=1.208: m < %.5f, F_3*m < %.5f"%(float(m)+1e-5,1.244041*float(m)+1e-5))
    # floating point check of the star and of the pair
    import numpy as np
    from functools import reduce
    X=np.array([[0,1],[1,0.]]); Z=np.diag([1.,-1]); o=lambda A,i,n:reduce(np.kron,[A if j==i else np.eye(2) for j in range(n)])
    w,v=np.linalg.eigh(-sum(o(X,i,7) for i in range(7))-1.208/6*sum(o(Z,0,7)@o(Z,i,7) for i in range(1,7))); print("exact m for the star: %.5f"%(v[:,0]@o(X,0,7)@v[:,0]))
