# Electrons alone, singlet-doublet model on the cubic lattice with J'=J, and what this gives for order with nuclei.
# Everything here is exact rational arithmetic, the decimals being printed only for reading.
#   p_k = return probability of the simple random walk at time 2k, b_n = binom(2n,n)/4^n
#   s(R) >= sum_k p_k b_{2k-1} R^{2k-1} bounds the neighbor correlation of S1, and w=1-3Rs/4 the average of P0-P1
from fractions import Fraction as F
from math import comb,factorial,isqrt
G=F('1.517')                       # upper bound for the Watson integral 1.51638...
def walk(k): return F(comb(2*k,k)*sum(comb(k,j)**2*comb(2*j,j) for j in range(k+1)),36**k)
P=[walk(k) for k in range(41)]
def b(n): return F(comb(2*n,n),4**n)
TAIL=b(81)*(G-sum(P))              # p_k, b_n decrease, and the sum of all p_k is the Watson integral
F3=sum(P[k]*b(2*k) for k in range(41))+b(82)*(G-sum(P)); K=F3**2   # K bounds the square of the integral of (1-gamma)^(-1/2)
def s(R): return sum(P[k]*b(2*k-1)*R**(2*k-1) for k in range(1,41))+TAIL*R**81
def ratio(R):                      # lower bound for I^2 J0 chi_e/F_3, with I=5/2
    S=s(R); w=1-3*R*S/4; den=(1-2*R)*w+R+5*R*S/4; assert w>0 and den>0
    return F(25,4)*R*w*w/(K*den)
GAM=F('3.52')*F('11.6045')/2; A2=10*F('.0525')**2; J0=F('.92')*GAM; lo,hi=F('.166'),F('.1661')   # Pr, in kelvins, lo<a<hi
assert lo**2<A2<hi**2
def logbound(n,x): return sum(x**j/factorial(j) for j in range(30))>n   # proves log n < x
L3,L6=F('1.0987'),F('1.7918'); assert logbound(3,L3) and logbound(6,L6)
def temp(t,T,dimers=False,secant=F(0)):   # lower bound for J0 X at any temperature <= T, with rotation tan(phi)=t of the Gibbs state
    # dimers: the energy of the electrons per atom is at most (2-j/v)*12v^2/(1+24v^2)*Gamma, j=J/Gamma, by using pairs with amplitude v=0.037
    # secant=r: we start with the hyperfine coupling r*a*sqrt(T), where the free energy has changed by at most C*(r*a)^2*T*G/J0, C=35/12
    R=F('.92'); v=F('.037'); en=(2-R/6/v)*12*v*v/(1+24*v*v) if dimers else F(0); assert en<=0
    S=s(R)+(G-1)*T/GAM; w=1-F(3,4)*(R*S+L3*T/GAM+en); x=t*t/(1+t*t); y=2*t/(1+t*t); c=lo*F(5,2)*y-2*GAM*x+J0*y*y; assert c>0
    gain=w*c-J0*((1+S)*y*y+S*x)/2; C=F(35,12); assert C*secant**2*hi**2/GAM<1-R; q=L6+C*secant**2*hi**2*G/J0
    u=F(isqrt(T.numerator*10**24//T.denominator)+1,10**12); assert u*u>T and secant*u<1   # u is a bit bigger than sqrt(T)
    e=(gain-q*u*u)/(2*hi*(1-secant*u))         # bound for e_1 at T. At smaller T: e-bound*(denominator) is concave in sqrt(T), and we check T=0
    assert gain>2*hi*e or not secant
    return S,w,gain,e,(J0*e*e/(F(17,4)*T+hi*e/4) if e>0 else F(0))
def watson(m=500):                 # G < 1.517, and a better bound for F_3: p_k < 0.238*k^(-3/2) for k >= m
    r=F('.35'); c=1-r*r/12; assert F(3)/(4*F('3.14')*c)<F('.4915')**2; assert sum((m*c*r*r/3)**j/factorial(j) for j in range(60))>23*10**6
    assert 2*F('.491501')**3<F('.238') and F('22.36')**2<m<=500; A=B=F(0); z=F(1)
    for k in range(m+1): p=walk(k); A+=p; B+=p*z; z*=F((4*k+1)*(4*k+3),(4*k+2)*(4*k+4))
    return A+F('.476')/F('22.36'),(B+F('.238')*F('.4')/m)**2          # b_{2k} < 0.4/sqrt(k), by Wallis
down=lambda x,n:"%d.%0*d"%(int(x),n,int((x-int(x))*10**n))   # truncation, for lower bounds
if __name__=="__main__":
    print("F_3 < %.6f, weighted remainder %.5f"%(float(K)+1e-6,float(TAIL)))
    for R in ('.168','.17','.2','.3','.5','.7','.8','.92','.95'): print("R=%s: I^2 J0 chi_e/F_3 > %s"%(R,down(ratio(F(R)),3)))
    # with s(R)<=.143R, the condition is concave > convex on [.168,1], so it is enough to check the 2 endpoints
    assert s(F(1))<F('.143') and K<F('1.2492')
    for R in (F('.168'),F(1)): assert F(25,4)*(1-F('.10725')*R*R)**2>F('1.2492')*(1/R-1+F('.143')*R*(F(1,2)+3*R/2))
    print("the condition holds on [0.168,1]")
    T,t=F('.00215'),F('.035'); S,w,g,e,x=temp(t,T); assert S<F('.1079') and w>F('.92546') and g>F('.01348') and x>F('1.52')>G
    print("praseodymium at 2.15 mK, simple method: S < 0.1079, w > 0.92546, gain > 0.01348 K, J0 X > %s"%down(x,4))
    T,t=F('.00343'),F('.039'); S,w,g,e,x=temp(t,T,True,F('4.5')); assert S<F('.10793') and w>F('.95088') and g>F('.01544') and e>F('.03613') and x>F('1.525')>G
    print("praseodymium at 3.43 mK, with pairs and with a secant: S < 0.10793, w > 0.95088, gain > 0.01544 K, e_1 > 0.03613, J0 X > %s"%down(x,4))
    g,f=watson(); assert g<G and f<F('1.244041'); print("Watson integral < 1.517, and F_3 < 1.244041")
    # small a, 0.148 <= R <= 0.168: secant starting at 0.285*a
    l,r,t=F('.148'),F('.168'),F('.285'); c=(1-F('.10725')*r*r)**2/(1-l+F('.143')*r*r*(F(1,2)+3*r/2)); x=l*F(25,4)*(c-2*t*t/(1-r))/(1-t); assert x>F('1.2492')
    print("R in [0.148,0.168]: Gamma*chi_e > %s, and the quantity to be compared with F_3 is > %s"%(down(c,4),down(x,4)))
    # small a, R >= 1: s<0.364, R<1.761 if chi_e is finite, w>0.519
    assert F(5,4)*(G-F(1,4))/12<F('.364')**2 and F(3)/(9*G)>F('.091'); r=1/(1/G-F('.091')); w=1-F(3,4)*F('1.761')*F('.364'); x=F(25,4)*F('.519')**2/(1-F('.519')+F(5,4)*F('.364'))
    assert r<F('1.761') and w>F('.519') and x>F('1.79'); print("R >= 1: I^2 J0 chi_e > %s"%down(x,4))
