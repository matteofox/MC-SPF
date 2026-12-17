#!/usr/bin/env python

import numpy as np
import os, warnings
import astropy.io.fits as fits
from scipy.special import erf
from bisect import bisect_left

from ..utils.readfilt  import init_filters
from mcspf.routines import interp as _interp

warnings.filterwarnings("ignore")


class sps_model_library:

    def __init__(self, phot_mod_file, modeldir='./', filtdir='./', sfh_pars=['TAU','AGE'], sfh_type='exp', sfh_age_par = -1, \
            emimodel='2018', emimetal=0.02, emimetalinterp=False, dustemimodel='DH02', useleitatt=False, photres=5000, read_sfh=True):
        
        """ Class that reads the models that do not depend on the object to be fitted: the stellar population 
            grid, the emission lines, the dust emission templates and the filter database.
            It is built once and then given to sps_spec_fitter (models=...) for every object, so the 
            models are read only once per run. The arrays are shared by all the objects, so sps_spec_fitter
            must never modify them in place.
            
            Two versions of the stellar population grid are kept:
            - mod_grid_hr, fym_grid_hr on wl_hr: the native resolution of the models, used to build the
              models of the spectra
            - mod_grid, fym_grid on wl: the grid used for photometry, where the models are averaged in bins
              of lambda/dlambda = photres (if photres > 0) to make the photometric models faster
            The grids are stored in single precision to save memory. The SFH grid is read only if read_sfh=True
            (it is used only by the plots). """
        
        self.modeldir = modeldir
        self.filtdir = filtdir
        self.emimetal = emimetal
        self.emimetalinterp = emimetalinterp
        self.photres = photres
        self.useleitatt = useleitatt
        
        #constants
        self.lsun  = 3.839e33 #erg/s
        self.clight  = 2.997925e18 #A/s
        self.h     = 6.6262E-27 # Planck constant in erg s
        
        ## read in the pre-computed SPS grid
        
        mfile = fits.open(phot_mod_file)
        num_ext = len(mfile)

        try:
          self.mod_lib = mfile[0].header['MODLIB']
        except:
          self.mod_lib = 'unk'
        
        #pull wavelength information from the primary extension of the models
        wdata = np.array(mfile[0].data, dtype=float)
        twl = self.airtovac(wdata)
        
        #get the wavelength information for the DH02 templates to stitch the two together
        dh_wl = np.loadtxt(modeldir+'spectra_{}.dat'.format(dustemimodel), usecols=(0,))*1e4
        dh_nwl = len(dh_wl)

        #expand wavelength grid to include range covered by DH templates
        dh_long = (dh_wl > twl.max())
        self.wl = np.r_[twl, dh_wl[dh_long]]
        self.n_wl = len(self.wl)
        

        #Define number of pars in model grid, and the necessary arrays to store the values
        self.sfh_pars = sfh_pars
        self.define_model_grid(mfile, num_ext)

        #self.mod_flux_to_lum = 1.19649518E40 #4*pi*(10pc)**2
        
        #Generate output grid and define interpolation routine to be used
        if self.sfh_npars==1:
         self.mod_grid = np.zeros((self.par_len[0], self.n_wl), dtype=np.float32)
         self.age_grid = np.zeros((self.par_len[0], 2),         dtype=float)
         self.phy_grid = np.zeros((self.par_len[0], 2),         dtype=float) #extra parameters grid
         self.interp = _interp.interp
        elif self.sfh_npars==2:
         self.mod_grid = np.zeros((self.par_len[0], self.par_len[1], self.n_wl), dtype=np.float32)
         self.age_grid = np.zeros((self.par_len[0], self.par_len[1], 2),         dtype=float)
         self.phy_grid = np.zeros((self.par_len[0], self.par_len[1], 2),         dtype=float)
         self.interp = _interp.bi_interp
        elif self.sfh_npars==3:
         self.mod_grid = np.zeros((self.par_len[0], self.par_len[1], self.par_len[2], self.n_wl), dtype=np.float32)
         self.age_grid = np.zeros((self.par_len[0], self.par_len[1], self.par_len[2], 2),         dtype=float)
         self.phy_grid = np.zeros((self.par_len[0], self.par_len[1], self.par_len[2], 2),         dtype=float)
         self.interp = _interp.tri_interp
        else:
          print('ERROR: We cannot handle SFH grids with more than 3 dimensions. Abort')
          exit()
        
        #Grid where the fractional flux from young populations is stored
        self.fym_grid = np.zeros_like(self.mod_grid)

        #self.wl starts with the model wavelengths, the models are zero on the DH02 extension
        n_twl = len(twl)

        for ii in range(1,num_ext):            
            
            mdata  = np.array(mfile[ii].data,  dtype=float)
            
            mmass  = mfile[ii].header['MSTAR']
            mmetal = mfile[ii].header['METAL']
            
            #This should be cleaned up
            if sfh_age_par == -1:
               mage = mfile[ii].header['AGE']
            elif sfh_age_par >=0 and sfh_age_par<=10:
               mage = mfile[ii].header[sfh_pars[sfh_age_par]]
            else:
               mage = sfh_age_par      
            
            pos_tuple = []
            for jj in range(self.sfh_npars):
              tmppar = mfile[ii].header[sfh_pars[jj]]
              pos_tuple.append(np.where(tmppar == self.grid_arr[jj])[0])
            
            pos_tuple.append(Ellipsis)
            pos_tuple = tuple(pos_tuple)
             
            self.mod_grid[pos_tuple] = np.r_[mdata[:, 0]/mmass, np.zeros(self.n_wl-n_twl)]
            self.fym_grid[pos_tuple] = np.r_[mdata[:, 1], np.zeros(self.n_wl-n_twl)]
            self.age_grid[pos_tuple] = mage
            self.phy_grid[pos_tuple] = mmass #TODO ALLOW FOR MULTIPLE PARS TO BE STORED

        mfile.close() 
        
        self.age_max = int(np.nanmax(self.age_grid))
        self.sfh_array = np.ones((self.age_max), dtype=float)
        if self.sfh_npars==1:
         self.sfh_grid = np.zeros((self.par_len[0], self.age_max), dtype=np.float32)
        elif self.sfh_npars==2:
         self.sfh_grid = np.zeros((self.par_len[0], self.par_len[1], self.age_max), dtype=np.float32)
        elif self.sfh_npars==3:
         self.sfh_grid = np.zeros((self.par_len[0], self.par_len[1], self.par_len[2], self.age_max), dtype=np.float32)
         
        #TO HERE
        
        if sfh_type=='custom' and read_sfh:
           
           sfh_mod_file = phot_mod_file.replace('.fits','_sfh.fits')
           print('      INFO: Reading custom SFH file: {}'.format(sfh_mod_file))
           if os.path.isfile(sfh_mod_file):
             self.read_sfh_grid(sfh_mod_file, num_ext)
        
        if (self.mod_lib).lower() == 'bc03':
            #some information on the BC03 spectral resolution (FWHM is 3A in the optical)
            self.sps_res_val = np.copy(self.wl)/300.
            self.sps_res_val[(self.wl >= 3200) & (self.wl <= 9500)] = 3.
        elif (self.mod_lib).lower() == 'cb19':
            self.sps_res_val = np.zeros_like(self.wl)+2.
            self.sps_res_val[(self.wl >= 912) & (self.wl <= 3540)] = 1.
            self.sps_res_val[(self.wl >= 3540) & (self.wl <= 7350)] = 2.5
            self.sps_res_val[(self.wl >= 7350) & (self.wl <= 9400)] = 1.
        else: 
            print('WARNING: Spectral library {} not understood, BC03 resolution will be used for spectral fits.'.format(self.mod_lib))
            self.sps_res_val = np.copy(self.wl)/300.
            self.sps_res_val[(self.wl >= 3200) & (self.wl <= 9500)] = 3.

        self.mod_grid[~np.isfinite(self.mod_grid)] = 0.
        self.fym_grid[~np.isfinite(self.fym_grid)] = 0.

        self.emimodel = emimodel
        
        #NOTE: Emission line wavelengths have to be in VACUUM
        
        if self.emimodel == '2018':
         byler_bins = [382,9,7]
         byler_fname = 'nebular_Byler_mist_2018.lines'
         metallist = np.array([6.3245e-05,2.0000e-04,3.5565e-04,6.3245e-04,1.1246e-03,2.0000e-03,3.5565e-03,6.3245e-03,1.1246e-02,2.000e-02,3.5565e-02,6.3245e-02])
         metalstrg = np.array(['-2.5000e+00','-2.0000e+00','-1.7500e+00','-1.5000e+00','-1.2500e+00','-1.0000e+00','-7.5000e-01','-5.0000e-01','-2.5000e-01','0.0000e+00','2.5000e-01','5.0000e-01'])
        else:
         byler_bins = [128,10,7]
         byler_fname = 'nebular_Byler_mist_2017.lines'
         metallist = np.array([0.00020,0.00063246,0.00209426,0.00526054,0.00814761,0.01002374,0.01261915,0.01588656,0.02,0.02517851,0.03169786])
         metalstrg = np.array(['-1.9800e+00','-1.5000e+00','-9.8000e-01','-5.8000e-01','-3.9000e-01','-3.0000e-01','-2.0000e-01','-1.0000e-01','0.0000e+00','1.0000e-01','2.0000e-01'])
        
        self.emm_scales = np.zeros((byler_bins[2],byler_bins[1],byler_bins[0]), dtype=float)
        self.emm_wls    = np.zeros(byler_bins[0],        dtype=float)
        self.emm_ages   = np.zeros(byler_bins[1],        dtype=float)
        self.emm_ions   = np.zeros(byler_bins[2],        dtype=float)
        icnt = 0
        rline = 0
        iline = 0
        
      
        if not self.emimetalinterp:
            metind = np.argmin(np.abs(metallist-self.emimetal))
            print('      INFO: Emission line metallicity requested {}, found {:5.4f}'.format(self.emimetal,metallist[metind]))
            
            with open(modeldir+byler_fname,'r') as file:
                for line in file:
                    if line[0] != '#':
                        temp = (line.strip()).split(None)
                        if not iline: #Read wave line
                            self.emm_wls[:] = np.array(temp, dtype=float)
                            iline = 1
                        else:
                            if rline: #Read line fluxes
                                self.emm_scales[icnt%7,icnt//7,:] = np.array(temp, dtype=float)*self.lsun #output should be in erg/s/QHO
                                icnt += 1
                            if len(temp) == 3 and temp[0] == metalstrg[metind]:
                                rline = 1
                                self.emm_ages[icnt//7] = float(temp[1])/1e6
                                self.emm_ions[icnt%7]  = float(temp[2])
                            else:
                                rline = 0
        else:
            if self.emimetal <= metallist[0]:
                metind1, metind2 = 0, 0
                weight1, weight2 = 1.0, 0.0
            elif self.emimetal >= metallist[-1]:
                metind1 = len(metallist) - 1
                metind2 = len(metallist) - 1
                weight1, weight2 = 1.0, 0.0
            else:
                metind2 = np.searchsorted(metallist, self.emimetal)
                metind1 = metind2 - 1
                weight2 = (self.emimetal - metallist[metind1]) / (metallist[metind2] - metallist[metind1])
                weight1 = 1.0 - weight2
            
            print('      INFO: Emission line metallicity requested: {}. Interpolating between {:5.4f} (w={:.2f}) and {:5.4f} (w={:.2f})'.format(self.emimetal, metallist[metind1], weight1, metallist[metind2], weight2))
            
            emm_scales_1 = np.zeros_like(self.emm_scales)
            emm_scales_2 = np.zeros_like(self.emm_scales)
            
            icnt1, icnt2 = 0, 0
            rline1, rline2 = 0, 0
            
            with open(modeldir+byler_fname,'r') as file:
                for line in file:
                    if line[0] != '#':
                        temp = (line.strip()).split(None)
                        if not iline: #Read wave line
                            self.emm_wls[:] = np.array(temp, dtype=float)
                            iline = 1
                        else:
                            if rline1: #Read line fluxes
                                emm_scales_1[icnt1%7,icnt1//7,:] = np.array(temp, dtype=float)*self.lsun
                                icnt1 += 1
                            if rline2:
                                emm_scales_2[icnt2%7,icnt2//7,:] = np.array(temp, dtype=float)*self.lsun
                                icnt2 += 1
                                
                            if len(temp) == 3:
                                if temp[0] == metalstrg[metind1]:
                                    rline1 = 1
                                    self.emm_ages[icnt1//7] = float(temp[1])/1e6
                                    self.emm_ions[icnt1%7]  = float(temp[2])
                                else:
                                    rline1 = 0
                                    
                                if temp[0] == metalstrg[metind2]:
                                    rline2 = 1
                                    self.emm_ages[icnt2//7] = float(temp[1])/1e6
                                    self.emm_ions[icnt2%7]  = float(temp[2])
                                else:
                                    rline2 = 0
                            else:
                                rline1 = 0
                                rline2 = 0

            self.emm_scales = emm_scales_1 * weight1 + emm_scales_2 * weight2
        
        #thb = (self.emm_wls > 4860) & (self.emm_wls < 4864)
        #tha = (self.emm_wls > 6560) & (self.emm_wls < 6565)
        #self.emm_scales = np.copy(self.emm_scales) / self.emm_scales[:,:,thb]
                
        #mscale     = np.max(self.emm_scales, axis=(0,1))
        #keep_scale = (mscale > 0.025) & (self.emm_wls<1E5)
        keep_scale = (self.emm_wls<1E5)
                
        self.emm_scales = self.emm_scales[:,:,keep_scale]
        self.emm_wls    = self.emm_wls[keep_scale]
                
        #generate pattern arrays for nebular emission lines
        dpix = np.diff(self.wl)
        self.wl_edges  = np.r_[np.array([self.wl[0]-dpix[0]/2.]), np.r_[self.wl[1:]-dpix/2., np.array([self.wl[-1]+dpix[-1]/2.])]]
        self.res_lines = np.interp(self.emm_wls, self.wl, self.sps_res_val)/2.355
      
        self.emm_lines_all = np.zeros((len(self.emm_ions), len(self.emm_ages), len(self.wl)), dtype=float)
        for jj in range(len(self.emm_ions)):
          for ii in range(len(self.emm_ages)):
            this_scale = self.emm_scales[jj,ii,:]
            self.emm_lines_all[jj,ii,:] = np.sum(this_scale[:,None]*\
                    np.diff(0.5*(1.+erf((self.wl_edges[None,:]-self.emm_wls[:,None])/\
                    np.sqrt(2.*self.res_lines**2)[:,None])), axis=1)/np.diff(self.wl_edges), axis=0)
        
        ### Lyman limit, wavelength just above it ###
        self.wl_lyman = 912.
        self.ilyman = np.searchsorted(self.wl, self.wl_lyman, side='left') #wavelength just above Lyman limit
        
        #### GRID FOR PHOTOMETRY ####
        #Keep the native resolution grids, they are needed to build the models of the spectra
        self.wl_hr       = self.wl
        self.n_wl_hr     = self.n_wl
        self.mod_grid_hr = self.mod_grid
        self.fym_grid_hr = self.fym_grid
        
        #trapezoid integration weights: np.trapezoid(y, self.wl) is equal to np.dot(self.wl_weights, y)
        self.wl_weights_hr = self._trapz_weights(self.wl_hr)
        
        if photres > 0:
            #Replace wl, mod_grid, fym_grid, emm_lines_all and wl_weights with their binned version.
            #The _hr arrays above are not modified.
            self.make_phot_grid(photres)
        else:
            #Photometry uses the native grid (the same arrays, not a copy), each bin is one pixel
            self.wl_weights = self.wl_weights_hr
            self.phot_bin_start = np.arange(self.n_wl_hr)
        
        #pre-compute attenuation curve for photometry
        self.k_cal = self._make_dusty(self.wl)

        #attenuation is computed as exp(Av*lnatt_cal), which is equal to 10**(-Av*k_cal) but faster
        self.lnatt_cal = -np.log(10.)*self.k_cal
        
        ### Lyman continuum photons (the photometric grid is not binned below the Lyman limit) ###
        self.lycont_wls = np.r_[self.wl[:self.ilyman], np.array([self.wl_lyman])]
        
        #weights to integrate lambda*f_lambda from the shortest wavelength to 912A,
        #where the spectrum is linearly interpolated between pixels ilyman-1 and ilyman
        lyweights = self._trapz_weights(self.lycont_wls)*self.lycont_wls/self.h/self.clight
        fraclyman = (self.wl_lyman-self.wl[self.ilyman-1])/(self.wl[self.ilyman]-self.wl[self.ilyman-1])
        self.lyman_weights = np.zeros(self.ilyman+1, dtype=float)
        self.lyman_weights[:self.ilyman] = lyweights[:self.ilyman]
        self.lyman_weights[self.ilyman-1] += lyweights[-1]*(1.-fraclyman)
        self.lyman_weights[self.ilyman]   += lyweights[-1]*fraclyman

        #### START LOAD DUST EMISSION TABLES ####
        #first fetch alpha values
        self.dh_alpha = np.loadtxt(modeldir+'alpha_{}.dat'.format(dustemimodel), usecols=(0,))
        self.dh_nalpha = len(self.dh_alpha)

        self.dh_dustemm = np.zeros((self.dh_nalpha, self.n_wl), dtype=float)
        for ii in range(self.dh_nalpha):
            tdust = 10**np.loadtxt(modeldir+'spectra_{}.dat'.format(dustemimodel), usecols=(ii+1,))
            #tdust[dh_wl<5e4] = 0.
            #Interpolate the models in nu*fnu to the final wave grid, then divide by wave to get flambda
            self.dh_dustemm[ii,:] = np.interp(self.wl, dh_wl, tdust)/self.wl

        #normalize to Lbol = 1
        norm = np.trapezoid(self.dh_dustemm, self.wl)
        self.dh_dustemm /= norm[:,None]

        #dust emission is only used from 2.5um (pixel idust), the stellar component included in the
        #DH02 templates is removed using the first ndustwin pixels (2.5-3um)
        self.idust    = np.searchsorted(self.wl, 2.5e4, side='left')
        self.ndustwin = np.searchsorted(self.wl, 3e4, side='right') - self.idust

        #### END LOAD DUST EMISSION TABLES ####        
        
        #filter database, the filters are read and redshifted for each object by sps_spec_fitter
        self.filters_db = init_filters(self.filtdir)
        
        
    def make_phot_grid(self, photres):
        
        #Photometry does not need the full resolution of the models. Between the Lyman limit and 2.5um 
        #the pixels are grouped in bins of constant dlambda/lambda = 1/photres. Where the models are 
        #already sampled more coarsely than that, each pixel stays in its own bin. The Lyman continuum 
        #and the dust emission region are not binned.
        istart = self.ilyman+2
        iend   = np.searchsorted(self.wl_hr, 2.5e4, side='left')
        
        #bin number of each pixel between istart and iend, and first pixel of each bin
        binnum = np.floor(np.log(self.wl_hr[istart:iend]/self.wl_hr[istart])*photres)
        newbin = istart + 1 + np.nonzero(np.diff(binnum))[0]
        
        #first pixel of every bin of the photometric grid (pixels outside istart-iend are bins of one pixel)
        self.phot_bin_start = np.r_[np.arange(istart+1), newbin, np.arange(iend, self.n_wl_hr)]
        
        #The integration weight of a bin is the sum of the weights of its pixels, so that the 
        #integrals of the binned spectra (luminosities, band fluxes) are the same as before binning
        self.wl_weights = np.add.reduceat(self.wl_weights_hr, self.phot_bin_start)
        self.wl   = self._bin_spectrum(self.wl_hr)
        self.n_wl = len(self.wl)
        
        #Bin the model grid one model at a time (to limit the memory used). The young fraction is 
        #averaged weighting by the flux, i.e. binned young flux / binned total flux
        self.mod_grid = np.zeros(self.mod_grid_hr.shape[:-1] + (self.n_wl,), dtype=np.float32)
        self.fym_grid = np.zeros_like(self.mod_grid)
        
        for imod in np.ndindex(self.mod_grid_hr.shape[:-1]):
            self.mod_grid[imod] = self._bin_spectrum(self.mod_grid_hr[imod])
            self.fym_grid[imod] = self._bin_spectrum(self.mod_grid_hr[imod]*self.fym_grid_hr[imod]) / self.mod_grid[imod]
        
        self.fym_grid[~np.isfinite(self.fym_grid)] = 0.
        
        #Emission lines (they are generated at the native resolution, then binned)
        self.emm_lines_all = self._bin_spectrum(self.emm_lines_all)
        
        print('      INFO: Model grid for photometry binned to R={}: {} pixels instead of {}'.format(photres, self.n_wl, self.n_wl_hr))
        
    def _bin_spectrum(self, spec):
        
        #Average of spec in the bins of the photometric grid, weighted with the trapezoid weights.
        #spec can be a single spectrum or an array of spectra with wavelength along the last axis
        return np.add.reduceat(spec*self.wl_weights_hr, self.phot_bin_start, axis=-1) / self.wl_weights
        

    def define_model_grid(self, mfile, next):
    
        #Pass through extensions to get grid parameters
        self.sfh_npars = len(self.sfh_pars)
        ext_sfhpar1, ext_sfhpar2, ext_sfhpar3, ext_metal = [],[],[],[]
        
        for ii in range(1,next):
            if ii==1:
             try:
                self.timeunit = mfile[ii].header['AGEUNIT']
             except:
                self.timeunit = 'Myr'
                print('      WARNING: AGEUNIT keyword not found. Using Myr')
            
            _par1   = mfile[ii].header[self.sfh_pars[0]]
            ext_sfhpar1.append(float(_par1))
 
            if self.sfh_npars>=2:
               _par2   = mfile[ii].header[self.sfh_pars[1]] 
               ext_sfhpar2.append(float(_par2))
            
            if self.sfh_npars>=3:
              _par3   = mfile[ii].header[self.sfh_pars[2]] 
              ext_sfhpar3.append(float(_par3))

        self.grid_arr  = [np.unique(ext_sfhpar1),np.unique(ext_sfhpar2),np.unique(ext_sfhpar3)]
                
        self.par_len = [len(self.grid_arr[k]) for k in range(self.sfh_npars)]


    def read_sfh_grid(self, sfh_mod_file, num_ext):
        
        sfile = fits.open(sfh_mod_file)
        for ii in range(1,num_ext):            
        
          sdata   = np.array(sfile[ii].data,  dtype=float)
          
          slength = sfile[ii].header['NAXIS2']
          
          pos_tuple = []
          for jj in range(self.sfh_npars):
              tmppar = sfile[ii].header[self.sfh_pars[jj]]
              pos_tuple.append(np.where(tmppar == self.grid_arr[jj])[0])
            
          pos_tuple.append(Ellipsis)
          pos_tuple = tuple(pos_tuple)
             
          if slength>=self.age_max:
            tmparr = sdata[:self.age_max,1]
          else:
            tmparr = np.zeros(self.age_max)
            tmparr[:slength] = sdata[:,1]
            ratio_extrap = sdata[-1,1]/sdata[-2,1]
            for ss in range(slength, np.min((slength+1000,self.age_max-1))):
               tmparr[ss] = tmparr[ss-1]*ratio_extrap
          
          self.sfh_grid[pos_tuple] = tmparr

        #Template SFH taken at the first node of the model grid. It is only used by the
        #analytic SFH functions. Index it generically so that it works for grids with
        #1, 2 or 3 SFH parameters: a hardcoded [0,0,:] returned a 2D array for
        #3-parameter grids. Copy it so callers cannot modify sfh_grid in place.
        self.sfh_array = np.array(self.sfh_grid[(0,)*self.sfh_npars], dtype=float)
          
          #mp.plot(np.arange(14000),tmparr)
          #mp.plot(sdata[:,1])
          #mp.show()           
        
        
    def vactoair(self, linLam):
        """Convert vacuum wavelengths to air wavelengths using the conversion
        given by Morton (1991, ApJS, 77, 119).

        """
        wave2 = np.asarray(linLam, dtype=float)**2
        fact = 1. + 2.735182e-4 + 131.4182/wave2 + 2.76249e8/(wave2*wave2)
        return linLam/fact


    def airtovac(self, linLam):
        """Convert air wavelengths to vacuum wavelengths using the conversion
        given by Morton (1991, ApJS, 77, 119).

        """
        sigma2 = np.asarray(1E4/linLam, dtype=float)**2
        
        fact = 1. + 6.4328e-5 + 2.949281e-2/(146.-sigma2) + 2.5540e-4/(41.-sigma2)
        fact[linLam < 2000] = 1.0
        
        return linLam*fact
    
    def _trapz_weights(self, wl):

        #weights of the trapezoid rule, so that the integral of y over wl is np.dot(weights, y)
        dwl = np.abs(np.diff(wl))
        weights = np.zeros(len(wl), dtype=float)
        weights[:-1] += dwl/2.
        weights[1:]  += dwl/2.

        return weights

    def _make_dusty(self, wl):

        n_wl = len(wl)
        k_cal = np.zeros(n_wl, dtype=float)

        #compute attenuation assuming Calzetti+ 2000 law
        #single component 

        R = 4.05
        div = wl.searchsorted(6300., side='left')
        
        #Longer than 6300
        k_cal[div:] = 2.659*( -1.857 + 1.04*(1e4/wl[div:])) + R
        #Shorter than 6300
        k_cal[:div] = 2.659*(-2.156 + 1.509*(1e4/wl[:div]) - 0.198*(1e4/wl[:div])**2 + 0.011*(1e4/wl[:div])**3) + R
        

        #IF REQUESTED Use leiterer 2002 formula below 1500A
        if self.useleitatt:
          div = wl.searchsorted(1500., side='left')
          #Shorter than 1500
          k_cal[:div] = (5.472 + 0.671e4 / wl[:div] - 9.218e5 / wl[:div] ** 2 + 2.620e9 / wl[:div] ** 3)

        #Fix negative values with zeros
        zero = bisect_left(-k_cal, 0.)
        k_cal[zero:] = 0.

        #2175A bump
        #eb = 1.0
        k_bump = np.zeros(n_wl, dtype=float)
        #k_bump[:] = eb*(wl*350)**2 / ((wl**2 - 2175.**2)**2 + (wl*350)**2)
        
        #k_tot is the total selective attenuation A(lam)/E(B-V).
        #For calzetti R(V) = A(V)/E(B-V)
        k_tot = k_cal + k_bump 
                
        #Return 0.4*A(lam)/A(V)
        return 0.4*(k_cal+ k_bump)/R


