# Coordinates for the picture of the bounds: R against log10 of T in mK, for the numbers of praseodymium.
import numpy as np
from oneatom import Tlam,GW
D=3.52*11.6045; G=D/2; a=np.sqrt(10.)*.0525
for name,l in (("T_1",1.),("T_G",GW)):
    print(name," ".join("(%.3f,%.3f)"%(R,np.log10(1e3*Tlam(l,R,G,a,2.5))) for R in (.02,.05,.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.94,.97,.985,.993,.997,.999,1.,1.002,1.005,1.01,1.02,1.05,1.1,1.163)))
