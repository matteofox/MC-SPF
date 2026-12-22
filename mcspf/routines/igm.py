import numpy as np

def igm_transmission(wl, redshift, modeldir='./'):
    
    #Mean IGM transmission from Inoue et al. (2014), wl is the observed wavelength in A
    #The coefficients of the Lyman series (Table 2 of the paper) are taken from EAZY
    #LAF is the Lyman alpha forest, DLA are the damped systems
    
    _, wl_line, laf1, laf2, laf3 = np.loadtxt(modeldir+'LAF_Inoue14.dat', unpack=True)
    _, _, dla1, dla2 = np.loadtxt(modeldir+'DLA_Inoue14.dat', unpack=True)
    
    zz = 1.+redshift
    tau_laf = np.zeros(len(wl))
    tau_dla = np.zeros(len(wl))
    
    #Lyman series
    for i in range(len(wl_line)):
        ok = (wl > wl_line[i]) & (wl < wl_line[i]*zz)
        xx = wl[ok]/wl_line[i]
        tau_laf[ok] += np.where(xx < 2.2, laf1[i]*xx**1.2, np.where(xx < 5.7, laf2[i]*xx**3.7, laf3[i]*xx**5.5))
        tau_dla[ok] += np.where(xx < 3.0, dla1[i]*xx**2, dla2[i]*xx**3)
    
    #Lyman continuum
    ok = (wl > 911.8) & (wl < 911.8*zz)
    xx = wl[ok]/911.8
    
    if redshift < 1.2:
       tau_laf[ok] += 0.3248*(xx**1.2 - zz**(-0.9)*xx**2.1)
    elif redshift < 4.7:
       tau_laf[ok] += np.where(xx < 2.2, 2.545e-2*zz**1.6*xx**2.1 + 0.3248*xx**1.2 - 0.2496*xx**2.1, \
                                         2.545e-2*(zz**1.6*xx**2.1 - xx**3.7))
    else:
       tau_laf[ok] += np.where(xx < 2.2, 5.221e-4*zz**3.4*xx**2.1 + 0.3248*xx**1.2 - 3.140e-2*xx**2.1, \
                      np.where(xx < 5.7, 5.221e-4*zz**3.4*xx**2.1 + 0.2182*xx**2.1 - 2.545e-2*xx**3.7, \
                                         5.221e-4*(zz**3.4*xx**2.1 - xx**5.5)))
    
    if redshift < 2.0:
       tau_dla[ok] += 0.2113*zz**2 - 0.07661*zz**2.3*xx**(-0.3) - 0.1347*xx**2
    else:
       tau_dla[ok] += np.where(xx < 3.0, 0.6340 + 4.696e-2*zz**3 - 1.779e-2*zz**3.3*xx**(-0.3) - 0.1347*xx**2 - 0.2905*xx**(-0.3), \
                                         4.696e-2*zz**3 - 1.779e-2*zz**3.3*xx**(-0.3) - 2.916e-2*xx**3)
    
    return np.exp(-tau_laf-tau_dla)
