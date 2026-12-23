#!/usr/bin/env python

import numpy as np
import os, warnings
import itertools
import astropy.io.fits as fits
from scipy.special import erf
from bisect import bisect_left

from ..utils.readfilt  import init_filters
from mcspf.routines import interp as _interp

warnings.filterwarnings("ignore")


class sps_model_library:

    def __init__(self, phot_mod_file, modeldir='./', filtdir='./', sfh_pars=['TAU','AGE'], sfh_type='exp', sfh_age_par = -1, \
            emimodel='2018', dustemimodel='DH02', useleitatt=False, photres=5000, read_sfh=True, sfh2_file=None):
        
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
            (it is used only by the plots).
            
            An optional second grid (sfh2_file) is read in the same way (mod_grid2, fym_grid2, ...). Its parameters
            must be parameters of the first grid. A METAL parameter in absolute Z is converted to log(Z/Zsun). """
        
        self.modeldir = modeldir
        self.filtdir = filtdir
        self.photres = photres
        self.useleitatt = useleitatt
        
        #constants
        self.lsun  = 3.839e33 #erg/s
        self.clight  = 2.997925e18 #A/s
        self.h     = 6.6262E-27 # Planck constant in erg s
        
        ## read in the pre-computed SPS grid
        
        mfile = fits.open(phot_mod_file)

        try:
          self.mod_lib = mfile[0].header['MODLIB']
        except:
          self.mod_lib = 'unk'
        
        #solar metallicity used for log(Z/Zsun)
        try:
          self.zsun = mfile[0].header['ZSUN']
        except:
          self.zsun = 0.02
        
        #metallicity of the models, used when it is not a parameter of the grid (solar if not given)
        try:
          self.logz_file = mfile[1].header['METAL']
          if self.logz_file > 0:
             self.logz_file = np.log10(self.logz_file/self.zsun)
        except:
          self.logz_file = 0.
        
        #pull wavelength information from the primary extension of the models
        wdata = np.array(mfile[0].data, dtype=float)
        twl = self.airtovac(wdata)
        mfile.close()
        
        #get the wavelength information for the DH02 templates to stitch the two together
        dh_wl = np.loadtxt(modeldir+'spectra_{}.dat'.format(dustemimodel), usecols=(0,))*1e4
        dh_nwl = len(dh_wl)

        #expand wavelength grid to include range covered by DH templates
        dh_long = (dh_wl > twl.max())
        self.wl = np.r_[twl, dh_wl[dh_long]]
        self.n_wl = len(self.wl)
        self.n_twl = len(twl)
        
        #Read the model grid. The names of the parameters are the same as in the header, but METAL is called logZ
        self.sfh_pars  = sfh_pars
        self.sfh_npars = len(sfh_pars)
        self.sfh_names = [self.par_name(par) for par in sfh_pars]
        self.grid_arr, self.par_len, self.mod_grid, self.fym_grid, self.age_grid, self.phy_grid = self.read_model_grid(phot_mod_file, sfh_pars, sfh_age_par)
        self.interp = self.get_interp(self.sfh_npars)
        
        self.age_max = int(np.nanmax(self.age_grid))
        self.sfh_array = np.ones((self.age_max), dtype=float)
        self.sfh_grid = np.zeros(self.par_len+[self.age_max], dtype=np.float32)
        
        if sfh_type=='custom' and read_sfh:
           
           sfh_mod_file = phot_mod_file.replace('.fits','_sfh.fits')
           print('      INFO: Reading custom SFH file: {}'.format(sfh_mod_file))
           if os.path.isfile(sfh_mod_file):
             self.read_sfh_grid(sfh_mod_file, self.sfh_grid, self.grid_arr, sfh_pars)
             
             #Template SFH taken at the first node of the model grid. It is only used by the analytic SFH functions
             self.sfh_array = np.array(self.sfh_grid[(0,)*self.sfh_npars], dtype=float)
        
        #Optional second grid, summed to the first one
        self.sfh2 = sfh2_file is not None
        self.mod_grid2, self.fym_grid2 = None, None
        
        if self.sfh2:
           sfile = fits.open(sfh2_file)
           self.sfh2_pars = []
           npar = 1
           while 'PAR{}'.format(npar) in sfile[0].header:
              self.sfh2_pars.append(sfile[0].header['PAR{}'.format(npar)])
              npar += 1
           sfile.close()
           
           for par in self.sfh2_pars:
              if par not in sfh_pars:
                 raise NotImplementedError('Parameter {} of the second SFH grid is not a parameter of the first grid'.format(par))
           
           #the age of the second grid is not used, so it is not read
           self.sfh2_names = [self.par_name(par) for par in self.sfh2_pars]
           self.grid2_arr, self.par2_len, self.mod_grid2, self.fym_grid2, _, self.phy_grid2 = self.read_model_grid(sfh2_file, self.sfh2_pars, self.age_max)
           self.interp2 = self.get_interp(len(self.sfh2_pars))
           
           #The second grid can have different values of the parameters, but it must cover the range of the first grid
           for jj in range(len(self.sfh2_pars)):
              grid1 = self.grid_arr[sfh_pars.index(self.sfh2_pars[jj])]
              if self.grid2_arr[jj].min() > grid1.min() or self.grid2_arr[jj].max() < grid1.max():
                 raise ValueError('The second SFH grid does not cover the range of {} of the first grid'.format(self.sfh2_pars[jj]))
           print('      INFO: Second SFH grid {} with parameters {}'.format(os.path.basename(sfh2_file), ' '.join(self.sfh2_names)))
           
           self.sfh_grid2 = np.zeros(self.par2_len+[self.age_max], dtype=np.float32)
           sfh_mod_file = sfh2_file.replace('.fits','_sfh.fits')
           if sfh_type=='custom' and read_sfh and os.path.isfile(sfh_mod_file):
              print('      INFO: Reading custom SFH file: {}'.format(sfh_mod_file))
              self.read_sfh_grid(sfh_mod_file, self.sfh_grid2, self.grid2_arr, self.sfh2_pars)
        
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

        self.emimodel = emimodel
        
        #NOTE: Emission line wavelengths have to be in VACUUM
        
        #The metallicities of the tables are log(Z/Zsun), Zsun is 0.0142 for the 2018 table (Byler et al. 2018, MIST)
        #and 0.019 for the 2017 table (Byler et al. 2017, it is the Padova table of FSPS)
        if self.emimodel == '2018':
         byler_bins = [382,9,7]
         byler_fname = 'nebular_Byler_mist_2018.lines'
         byler_zsun = 0.0142
         metalstrg = np.array(['-2.5000e+00','-2.0000e+00','-1.7500e+00','-1.5000e+00','-1.2500e+00','-1.0000e+00','-7.5000e-01','-5.0000e-01','-2.5000e-01','0.0000e+00','2.5000e-01','5.0000e-01'])
        else:
         byler_bins = [128,10,7]
         byler_fname = 'nebular_Byler_mist_2017.lines'
         byler_zsun = 0.019
         metalstrg = np.array(['-1.9800e+00','-1.5000e+00','-9.8000e-01','-5.8000e-01','-3.9000e-01','-3.0000e-01','-2.0000e-01','-1.0000e-01','0.0000e+00','1.0000e-01','2.0000e-01'])
        
        #All the metallicities are read, they are interpolated by the fitter in log(Z/Zsun) with the Zsun of the models
        self.emm_logz   = np.array(metalstrg, dtype=float) + np.log10(byler_zsun/self.zsun)
        self.emm_scales = np.zeros((len(metalstrg),byler_bins[2],byler_bins[1],byler_bins[0]), dtype=float)
        self.emm_wls    = np.zeros(byler_bins[0],        dtype=float)
        self.emm_ages   = np.zeros(byler_bins[1],        dtype=float)
        self.emm_ions   = np.zeros(byler_bins[2],        dtype=float)
        nblock = byler_bins[1]*byler_bins[2]
        icnt = 0
        iline = 0
        
        with open(modeldir+byler_fname,'r') as file:
            for line in file:
                if line[0] != '#':
                    temp = (line.strip()).split(None)
                    if not iline: #Read wave line
                        self.emm_wls[:] = np.array(temp, dtype=float)
                        iline = 1
                    elif len(temp) == 3: #Read metallicity, age and ionization parameter
                        imet = list(metalstrg).index(temp[0])
                        iion = (icnt%nblock)%byler_bins[2]
                        iage = (icnt%nblock)//byler_bins[2]
                        self.emm_ages[iage] = float(temp[1])/1e6
                        self.emm_ions[iion] = float(temp[2])
                    else: #Read line fluxes
                        self.emm_scales[imet,iion,iage,:] = np.array(temp, dtype=float)*self.lsun #output should be in erg/s/QHO
                        icnt += 1
        
        #thb = (self.emm_wls > 4860) & (self.emm_wls < 4864)
        #tha = (self.emm_wls > 6560) & (self.emm_wls < 6565)
        #self.emm_scales = np.copy(self.emm_scales) / self.emm_scales[:,:,thb]
                
        #mscale     = np.max(self.emm_scales, axis=(0,1))
        #keep_scale = (mscale > 0.025) & (self.emm_wls<1E5)
        keep_scale = (self.emm_wls<1E5)
                
        self.emm_scales = self.emm_scales[:,:,:,keep_scale]
        self.emm_wls    = self.emm_wls[keep_scale]
                
        #generate pattern arrays for nebular emission lines
        dpix = np.diff(self.wl)
        self.wl_edges  = np.r_[np.array([self.wl[0]-dpix[0]/2.]), np.r_[self.wl[1:]-dpix/2., np.array([self.wl[-1]+dpix[-1]/2.])]]
        self.res_lines = np.interp(self.emm_wls, self.wl, self.sps_res_val)/2.355
      
        #profile of each line with unit flux, then the sum of the lines for each metallicity, ionization and age
        line_prof = np.diff(0.5*(1.+erf((self.wl_edges[None,:]-self.emm_wls[:,None])/\
                    np.sqrt(2.*self.res_lines**2)[:,None])), axis=1)/np.diff(self.wl_edges)
        self.emm_lines_all = np.dot(self.emm_scales, line_prof)
        
        ### Lyman limit, wavelength just above it ###
        self.wl_lyman = 912.
        self.ilyman = np.searchsorted(self.wl, self.wl_lyman, side='left') #wavelength just above Lyman limit
        
        #### GRID FOR PHOTOMETRY ####
        #Keep the native resolution grids, they are needed to build the models of the spectra
        self.wl_hr       = self.wl
        self.n_wl_hr     = self.n_wl
        self.mod_grid_hr = self.mod_grid
        self.fym_grid_hr = self.fym_grid
        self.mod_grid2_hr = self.mod_grid2
        self.fym_grid2_hr = self.fym_grid2
        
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
        
        self.mod_grid, self.fym_grid = self.bin_grid(self.mod_grid_hr, self.fym_grid_hr, self.par_len)
        if self.sfh2:
           self.mod_grid2, self.fym_grid2 = self.bin_grid(self.mod_grid2_hr, self.fym_grid2_hr, self.par2_len)
        
        #Emission lines (they are generated at the native resolution, then binned)
        self.emm_lines_all = self._bin_spectrum(self.emm_lines_all)
        
        print('      INFO: Model grid for photometry binned to R={}: {} pixels instead of {}'.format(photres, self.n_wl, self.n_wl_hr))
        
    def _bin_spectrum(self, spec):
        
        #Average of spec in the bins of the photometric grid, weighted with the trapezoid weights.
        #spec can be a single spectrum or an array of spectra with wavelength along the last axis
        return np.add.reduceat(spec*self.wl_weights_hr, self.phot_bin_start, axis=-1) / self.wl_weights
        

    def bin_grid(self, mod_grid_hr, fym_grid_hr, par_len):
        
        #Bin the model grid one model at a time (to limit the memory used). The young fraction is 
        #averaged weighting by the flux, i.e. binned young flux / binned total flux
        mod_grid = np.zeros(par_len+[self.n_wl], dtype=np.float32)
        fym_grid = np.zeros_like(mod_grid)
        
        tmprange = [np.arange(n) for n in par_len]
        for it in itertools.product(*tmprange):
            fullit = it + (Ellipsis,)
            mod_grid[fullit] = self._bin_spectrum(mod_grid_hr[fullit])
            fym_grid[fullit] = self._bin_spectrum(mod_grid_hr[fullit]*fym_grid_hr[fullit]) / mod_grid[fullit]
        
        fym_grid[~np.isfinite(fym_grid)] = 0.
        return mod_grid, fym_grid
        
    def par_name(self, par):
        if par == 'METAL':
           return 'logZ'
        return par
    
    def get_interp(self, npars):
        if npars==1:
           return _interp.interp
        elif npars==2:
           return _interp.bi_interp
        elif npars==3:
           return _interp.tri_interp
        print('ERROR: We cannot handle SFH grids with more than 3 dimensions. Abort')
        exit()
    
    def get_par(self, header, par):
        #value of a grid parameter in an extension header, METAL in absolute Z is converted to log(Z/Zsun)
        if par == 'METAL' and self.metal_isabs:
           return np.log10(float(header[par])/self.zsun)
        return float(header[par])
    
    def define_model_grid(self, mfile, next, sfh_pars):
    
        #Pass through extensions to get grid parameters
        try:
           self.timeunit = mfile[1].header['AGEUNIT']
        except:
           self.timeunit = 'Myr'
           print('      WARNING: AGEUNIT keyword not found. Using Myr')
        
        #METAL is taken as absolute Z if all the values are positive, otherwise as log(Z/Zsun)
        if 'METAL' in sfh_pars:
           metals = np.array([float(mfile[ii].header['METAL']) for ii in range(1,next)])
           self.metal_isabs = np.all(metals > 0)
        
        grid_arr = []
        for jj in range(len(sfh_pars)):
            ext_sfhpar = [self.get_par(mfile[ii].header, sfh_pars[jj]) for ii in range(1,next)]
            grid_arr.append(np.unique(ext_sfhpar))
                
        par_len = [len(grid_arr[k]) for k in range(len(sfh_pars))]
        return grid_arr, par_len
    
    def read_model_grid(self, mod_file, sfh_pars, sfh_age_par):
        
        #Read a grid of models: the spectra (per unit surviving stellar mass), the fraction of flux from
        #young stars, the age and the surviving stellar mass per unit formed mass (MSTAR)
        mfile = fits.open(mod_file)
        num_ext = len(mfile)
        
        if len(mfile[0].data) != self.n_twl:
           print('ERROR: The models in {} have a different wavelength grid. Abort'.format(mod_file))
           exit()
        
        grid_arr, par_len = self.define_model_grid(mfile, num_ext, sfh_pars)
        
        mod_grid = np.zeros(par_len+[self.n_wl], dtype=np.float32)
        fym_grid = np.zeros_like(mod_grid)
        age_grid = np.zeros(par_len+[2], dtype=float)
        phy_grid = np.zeros(par_len+[2], dtype=float)
        
        #self.wl starts with the model wavelengths, the models are zero on the DH02 extension
        for ii in range(1,num_ext):            
            
            mdata  = np.array(mfile[ii].data,  dtype=float)
            mmass  = mfile[ii].header['MSTAR']
            
            #This should be cleaned up
            if sfh_age_par == -1:
               mage = mfile[ii].header['AGE']
            elif sfh_age_par >=0 and sfh_age_par<=10:
               mage = mfile[ii].header[sfh_pars[sfh_age_par]]
            else:
               mage = sfh_age_par      
            
            pos_tuple = []
            for jj in range(len(sfh_pars)):
              tmppar = self.get_par(mfile[ii].header, sfh_pars[jj])
              pos_tuple.append(np.where(tmppar == grid_arr[jj])[0])
            
            pos_tuple.append(Ellipsis)
            pos_tuple = tuple(pos_tuple)
             
            mod_grid[pos_tuple] = np.r_[mdata[:, 0]/mmass, np.zeros(self.n_wl-self.n_twl)]
            fym_grid[pos_tuple] = np.r_[mdata[:, 1], np.zeros(self.n_wl-self.n_twl)]
            age_grid[pos_tuple] = mage
            phy_grid[pos_tuple] = mmass #TODO ALLOW FOR MULTIPLE PARS TO BE STORED

        mfile.close() 
        
        mod_grid[~np.isfinite(mod_grid)] = 0.
        fym_grid[~np.isfinite(fym_grid)] = 0.
        
        return grid_arr, par_len, mod_grid, fym_grid, age_grid, phy_grid

    def read_sfh_grid(self, sfh_mod_file, sfh_grid, grid_arr, sfh_pars):
        
        #Fill sfh_grid with the SFHs in sfh_mod_file
        sfile = fits.open(sfh_mod_file)
        for ii in range(1,len(sfile)):            
        
          sdata   = np.array(sfile[ii].data,  dtype=float)
          
          slength = sfile[ii].header['NAXIS2']
          
          pos_tuple = []
          for jj in range(len(sfh_pars)):
              tmppar = self.get_par(sfile[ii].header, sfh_pars[jj])
              pos_tuple.append(np.where(tmppar == grid_arr[jj])[0])
            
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
          
          sfh_grid[pos_tuple] = tmparr
        
        sfile.close()
        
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


