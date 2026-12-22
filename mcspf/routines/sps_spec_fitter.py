#!/usr/bin/env python

import numpy as np
import os, warnings
import string, gc, time
from scipy.special import erf, log_ndtr
from astropy.modeling import models,fitting
import astropy.io.fits as fits
from scipy.interpolate import RectBivariateSpline as rect
from scipy.ndimage import minimum_filter as minfilt
from bisect import bisect_left
import astropy.units as u
import astropy.stats as stats
import sys
import itertools
from contextlib import contextmanager

#Imports specific for the full version
from astropy.convolution import convolve_fft, convolve
import numpy.polynomial as poly

from ..utils.magtools  import getmag_spec
from ..utils.readfilt  import get_filter
from ..utils.sincrebin import sincrebin_single_os as sincrebin
from ..utils.cbroaden  import broaden

from mcspf.routines import interp as _interp
from .sps_model_library import sps_model_library
from .igm import igm_transmission

import matplotlib.pyplot as mp

warnings.filterwarnings("ignore")


class sps_spec_fitter:

    def __init__(self, redshift, phot_mod_file, flux_obs, eflux_obs, filter_list, lim_obs, \
            cropspec=[100,20000], spec_in=[None], res_in=[None], polymax=[20,20,20,20,20], \
            fit_spec=True, fit_phot=True, priors=None, modeldir='./', filtdir='./', dl=None, cosmo=None, \
            sfh_pars=['TAU','AGE'], sfh_type='exp', sfh_age_par = -1, sfhpar1range = None, sfhpar2range=None, sfhpar3range=None, \
            emimodel='2018', dustemimodel='DH02', avrange=[0.,4.],velrange=[-250.,250.], sigrange = [1,500.], fescrange=[0.,1.],\
            useleitatt=False, spfunit = 1E-20, models=None, photres=5000, sfh2_file=None, addigmtrans=False):
        
        """ Class for dealing with MultiNest fitting """
        
        #Define if photometry and or spectroscopy should be fit
        if spec_in is not None:
          self.fit_spec = fit_spec
        else:
          self.fit_spec = False  
        
        self.fit_phot = fit_phot
               
        if cosmo is None:
           from astropy.cosmology import FlatLambdaCDM
           cosmo = FlatLambdaCDM(H0=70,Om0=0.3)
        
       #input information of the galaxy to be fitted
        self.redshift = redshift
        self.modeldir = modeldir
        self.filtdir = filtdir
        self.spec_in = spec_in
        self.res_in = res_in
        self.cropspec = cropspec
        self.polymax = polymax
        self.spfunit = spfunit
        self.addigmtrans = addigmtrans
        
        #constants
        self.small_num = 1e-70
        self.lsun  = 3.839e33 #erg/s
        self.pc2cm = 3.08568e18 #pc to cm
        self.clight  = 2.997925e18 #A/s
        self.h     = 6.6262E-27 # Planck constant in erg s
        self.Mpc_to_cm = u.Mpc.to(u.cm)
        
        #Derive luminosity distance in Mpc
        if dl is None:
           dl = cosmo.luminosity_distance(redshift).value

        self.flux_to_lum = (self.Mpc_to_cm*dl)**2*4.*np.pi #4pi*dl^2 in cm^2, not used here but in plotting
        
        #Legacy, not used here
        #self.mag2cgs = np.log10(self.lsun/4.0/np.pi/(self.pc2cm*self.pc2cm)/100.)
        #self.dist = 4.0*np.pi*(self.pc2cm*self.pc2cm)*100.
        #self.angstrom_to_km = u.angstrom.to(u.km)
        
        #some derived parameters
        self.gal_age = cosmo.age(self.redshift).value #In Gyr here, will be modified later if necessary
        self.dm = 5.*np.log10(dl*1e5) #DM brings source at 10pc
        self.fscale = 10**(-0.4*self.dm)

        #Read the models that do not depend on the object (stellar populations, emission lines, dust
        #emission, filter database), unless a model library shared by several objects is given
        if models is None:
            models = sps_model_library(phot_mod_file, modeldir=modeldir, filtdir=filtdir, sfh_pars=sfh_pars, \
                       sfh_type=sfh_type, sfh_age_par=sfh_age_par, emimodel=emimodel, dustemimodel=dustemimodel, \
                       useleitatt=useleitatt, photres=photres, sfh2_file=sfh2_file)
        self.models = models
        
        #Take the model quantities from the library. These are not copies, the arrays are shared 
        #with the library (and with the other objects), so they must never be modified here.
        self.mod_lib   = models.mod_lib
        self.timeunit  = models.timeunit
        self.sfh_pars  = models.sfh_pars
        self.grid_arr  = models.grid_arr
        self.par_len   = models.par_len
        self.interp    = models.interp
        self.age_grid  = models.age_grid
        self.phy_grid  = models.phy_grid
        self.sfh_grid  = models.sfh_grid
        self.sfh_array = models.sfh_array
        self.age_max   = models.age_max
        
        #SFH parameters: the parameters of the model grid (ngrid), plus the amplitude of the second SFH if given
        self.ngrid     = models.sfh_npars
        self.sfh_npars = models.sfh_npars
        self.sfh_names = list(models.sfh_names)
        
        #Second SFH grid. Its amplitude SFH2FAC is the ratio of the mass formed in the second SFH to the mass formed in the first
        self.sfh2 = models.sfh2
        self.mod_grid2_hr, self.fym_grid2_hr = None, None
        if self.sfh2:
           self.sfh_npars += 1
           self.sfh_names.append('SFH2FAC')
           self.sfh2_ind     = [models.sfh_pars.index(par) for par in models.sfh2_pars]
           self.grid2_arr    = models.grid2_arr
           self.par2_len     = models.par2_len
           self.interp2      = models.interp2
           self.phy_grid2    = models.phy_grid2
           self.sfh_grid2    = models.sfh_grid2
           self.mod_grid2_hr = models.mod_grid2_hr
           self.fym_grid2_hr = models.fym_grid2_hr
        
        #native resolution grid, used for the spectra
        self.wl_hr       = models.wl_hr
        self.mod_grid_hr = models.mod_grid_hr
        self.fym_grid_hr = models.fym_grid_hr
        self.sps_res_val = models.sps_res_val
        
        #grid used for photometry (binned to R=photres)
        self.wl         = models.wl
        self.n_wl       = models.n_wl
        self.wl_weights = models.wl_weights
        self.mod_grid   = models.mod_grid
        self.fym_grid   = models.fym_grid
        self.mod_grid2  = models.mod_grid2
        self.fym_grid2  = models.fym_grid2
        self.k_cal      = models.k_cal
        self.lnatt_cal  = models.lnatt_cal
        self.red_wl     = self.wl * (1.+self.redshift)
        
        #IGM transmission (1 if not requested)
        self.igm_phot = 1.
        if self.addigmtrans:
           self.igm_phot = igm_transmission(self.red_wl, self.redshift, self.modeldir)
        
        #Lyman continuum
        self.wl_lyman      = models.wl_lyman
        self.ilyman        = models.ilyman
        self.lyman_weights = models.lyman_weights
        self.clyman_young  = None 
        self.clyman_old    = None 
        
        #emission lines
        self.emm_scales    = models.emm_scales
        self.emm_wls       = models.emm_wls
        self.emm_ages      = models.emm_ages
        self.emm_ions      = models.emm_ions
        self.emm_logz      = models.emm_logz
        self.emm_lines_all = models.emm_lines_all
        
        #dust emission
        self.dh_alpha   = models.dh_alpha
        self.dh_dustemm = models.dh_dustemm
        self.idust      = models.idust
        self.ndustwin   = models.ndustwin
        
        #If model units are in Myr modify cosmo age accordingly
        if self.timeunit == 'Myr':
           self.gal_age *= 1000
        self.sfhpar_lims = []
        
        self.filters = filter_list #should already correspond to FSPS names
        self.n_bands = len(self.filters)
        #Filters are computed on the native grid (to sample narrow filters well). The band fluxes are 
        #computed as np.dot(self.band_matrix, spec): the matrix includes the filter transmission, the 
        #wavelength and the trapezoid weights in the observed frame (rest frame weights times 1+z), 
        #summed in the bins of the photometric grid
        red_wl_hr = self.wl_hr * (1.+self.redshift)
        self.bands, self.pivot_wl = self._get_filters(red_wl_hr)
        band_matrix_hr = self.bands * red_wl_hr * models.wl_weights_hr*(1.+self.redshift)
        self.band_matrix = np.add.reduceat(band_matrix_hr, models.phot_bin_start, axis=1)

        #photometric measurements (convert from fnu to flambda)
        #Input at this stage is in erg/cm^2/s/Hz output in erg/cm2/s/A
        self.flux_obs = flux_obs * self.clight/self.pivot_wl**2
        self.eflux_obs = eflux_obs * self.clight/self.pivot_wl**2
        self.iphot2 = 1./(self.eflux_obs**2)
        self.lim_obs = lim_obs
        
        if spec_in[0] is not None:
            self.n_spec = len(spec_in)
        else:
            self.n_spec = 0
        
        #Parameter names, in the same order as the columns of the output files. lnf2 only with two spectra
        self.parnames = self.sfh_names + ['Av', 'Av_extra', 'Dale_alpha', 'lMstar', 'sigma', 'vel', \
                        'sigma_gas', 'age_gas', 'ion_gas', 'logZ_gas', 'fesc', 'lnf1']
        if self.n_spec == 2:
            self.parnames.append('lnf2')
        self.ndims = len(self.parnames)
        
        #Priors, one line per parameter: name type values. The types are:
        #free min max, fixed value, gauss mean sigma (optional min max), tied other factor (name = factor*other),
        #pdf file (optional min max)
        self.prtype   = ['free']*self.ndims
        self.prvals   = [[] for ii in range(self.ndims)]
        self.tied_to  = np.zeros(self.ndims, dtype=int) - 1
        self.tied_fac = np.zeros(self.ndims)
        
        #Default for the gas metallicity: tied to the stellar one, or fixed to the metallicity of the models
        if 'logZ' in self.sfh_names:
           default = [['logZ_gas', 'tied', 'logZ', '1']]
        else:
           default = [['logZ_gas', 'fixed', str(models.logz_file)]]
        if priors is not None:
           priors = default + priors
        else:
           priors = default
        
        for line in priors:
           if line[0] not in self.parnames or line[1] not in ['free', 'fixed', 'gauss', 'tied', 'pdf']:
              print('      WARNING: Prior {} not understood. Ignored'.format(' '.join(line)))
              continue
           if line[1] == 'tied' and (len(line) != 4 or line[2] not in self.parnames):
              print('      WARNING: Prior {} not understood. Ignored'.format(' '.join(line)))
              continue
           if line[1] == 'pdf' and len(line) not in [3, 5]:
              print('      WARNING: Prior {} not understood. Ignored'.format(' '.join(line)))
              continue
           ind = self.parnames.index(line[0])
           self.prtype[ind] = line[1]
           if line[1] == 'tied':
              self.prvals[ind] = line[2:]
              self.tied_to[ind] = self.parnames.index(line[2])
              self.tied_fac[ind] = float(line[3])
           elif line[1] == 'pdf':
              self.prvals[ind] = line[2:]
              self.tied_to[ind] = -1
           else:
              self.prvals[ind] = np.array(line[2:], dtype=float)
              self.tied_to[ind] = -1
        
        #A parameter can be tied only to a free or fixed parameter
        for ind in range(self.ndims):
           if self.prtype[ind] == 'tied' and self.prtype[self.tied_to[ind]] == 'tied':
              print('      WARNING: {} is tied to {}, which is also tied. {} will be free'.format(self.parnames[ind], self.parnames[self.tied_to[ind]], self.parnames[ind]))
              self.prtype[ind] = 'free'
              self.prvals[ind] = []
              self.tied_to[ind] = -1
        
        sfhparranges = [sfhpar1range, sfhpar2range, sfhpar3range]
        self.bounds = []
        
        for pp in range(self.ngrid):
            if self.prtype[pp] == 'free' and len(self.prvals[pp]) == 2:
               sfhparranges[pp] = self.prvals[pp]
            if self.prtype[pp] == 'gauss' and len(self.prvals[pp]) == 4:
               sfhparranges[pp] = self.prvals[pp][2:]
            this_sfhpar_lims = self.sanitize_sfhpar_lims(sfhparranges[pp],pp)
            self.bounds.append(this_sfhpar_lims)
        
        if self.sfh2:
            self.bounds.append(np.array((0., 1.)))
        
        self.bounds += [np.array((avrange[0], avrange[1])), np.array((0., 5.)), \
                np.array((self.dh_alpha[0], self.dh_alpha[-1])), np.array((3,12)), \
                np.array((sigrange[0], sigrange[1])), np.array((velrange[0], velrange[1])), \
                np.array((1.,200.)), np.array((self.emm_ages.min(), 10)), \
                np.array((self.emm_ions.min(), self.emm_ions.max())), np.array((self.emm_logz.min(), self.emm_logz.max())), \
                np.array((fescrange[0], fescrange[1])), np.array((-2, 2))]
        if self.n_spec == 2:
            self.bounds.append(np.array((-2, 2)))
        
        #fixed holds the value of the fixed parameters (nan for the others)
        self.fixed = np.zeros(self.ndims) + np.nan
        self.gauss_mean = np.zeros(self.ndims) + np.nan
        self.gauss_sig  = np.zeros(self.ndims) + np.nan
        
        for ind in range(self.ngrid, self.ndims):
            if self.prtype[ind] == 'free' and len(self.prvals[ind]) == 2:
               self.bounds[ind] = self.prvals[ind]
            if self.prtype[ind] == 'gauss' and len(self.prvals[ind]) == 4:
               self.bounds[ind] = self.prvals[ind][2:]
        
        for ind in range(self.ndims):
            if self.prtype[ind] == 'fixed':
               self.fixed[ind] = self.prvals[ind][0]
               self.bounds[ind] = np.array((self.fixed[ind], self.fixed[ind]))
            if self.prtype[ind] == 'gauss':
               self.gauss_mean[ind] = self.prvals[ind][0]
               self.gauss_sig[ind]  = self.prvals[ind][1]
        
        #Cumulative probability of each parameter, used to scale the cube. It is a line between the bounds, 
        #except for the pdf priors
        self.prior_x   = list(self.bounds)
        self.prior_cdf = [np.array((0., 1.)) for ind in range(self.ndims)]
        for ind in range(self.ndims):
            if self.prtype[ind] == 'pdf':
               self.prior_x[ind], self.prior_cdf[ind] = self.read_pdf_prior(self.prvals[ind], self.bounds[ind])
               self.bounds[ind] = np.array((self.prior_x[ind][0], self.prior_x[ind][-1]))
        
        #the range of a tied parameter is the range of the other parameter times the factor
        for ind in range(self.ndims):
            if self.prtype[ind] == 'tied':
               tbounds = self.tied_fac[ind]*self.bounds[self.tied_to[ind]]
               self.bounds[ind] = np.array((tbounds.min(), tbounds.max()))
        
        #Only the free parameters are seen by the solvers
        self.free = [ind for ind in range(self.ndims) if self.prtype[ind] in ['free', 'gauss', 'pdf']]
        self.nfree = len(self.free)
        self.tied = [ind for ind in range(self.ndims) if self.prtype[ind] == 'tied']
        
        #needed by spec_init
        self.vel_lims    = self.bounds[self.sfh_npars+5]
        self.emmsig_lims = self.bounds[self.sfh_npars+6]
        
        if (sigrange[0] != 1) or (sigrange[1] != 500):
            print('      INFO: Custom stellar sigma range is: {} - {}'.format(sigrange[0], sigrange[1]))

        if (velrange[0] != -250) or (velrange[1] != 250):
            print('      INFO: Custom stellar velocity range is: {} - {}'.format(velrange[0], velrange[1]))
        
        for ind in range(self.ndims):
            if self.prtype[ind] != 'free':
               print('      INFO: Prior for {}: {} {}'.format(self.parnames[ind], self.prtype[ind], ' '.join([str(v) for v in self.prvals[ind]])))
            if self.prtype[ind] == 'pdf':
               pc = np.interp([0.16, 0.5, 0.84], self.prior_cdf[ind], self.prior_x[ind])
               print('            range {:.3f} - {:.3f}, median {:.3f}, 16-84% {:.3f} {:.3f}'.format(self.bounds[ind][0], self.bounds[ind][1], pc[1], pc[0], pc[2]))
        
        #if an input spectrum is provided, do additional processes
        if spec_in[0] is not None:
            
            self.wl_obj       = []
            self.obj          = []
            self.obj_noise    = []
            self.npix_obj     = []
            self.log_wl       = []
            self.log_wl_edges = []
            self.log_obj      = []
            self.log_noise    = []
            self.goodpix_spec = []
            self.log_model_wl = []
            self.log_model_wl_edges = []
            self.n_model_wl         = []
            self.spec_k_cal         = []
            self.igm_spec           = []
            self.spec_norm          = []
            self.npad               = []
            self.log_spec_grid      = []
            self.log_fysp_grid      = []
            self.log_spec_grid2     = []
            self.log_fysp_grid2     = []
            self.log_emm_wls    = []
            self.log_emm_scales = []
            self.diff_pix       = []
            self.vsys_pix       = []
            self.obs_kms        = []
            self.kernel_kms     = []
            self.kms2pix        = []
            self.poly_deg       = []
            self.scaled_lambda  = []
            

            
            for ind in range(self.n_spec):
                self.spec_init(self.spec_in[ind], self.res_in[ind], self.polymax[ind], self.cropspec[2*ind:2*ind+2])
                print('      INFO: Polynomial degree used for spectrum {} is: {}'.format(ind+1,self.poly_deg[ind]))
        
        
    def sanitize_sfhpar_lims(self, sfhparrange, ind):
    
        if sfhparrange is None:
            if self.sfh_pars[ind].upper() =='AGE':
              maxval_valid = np.min((self.grid_arr[ind].max(), self.gal_age))
            else:
              maxval_valid = self.grid_arr[ind].max()
            self.sfhpar_lims.append(np.array((self.grid_arr[ind].min(), maxval_valid)))
        else:
            #Verify validity of user requested values
            minval_valid = np.max((self.grid_arr[ind].min(), sfhparrange[0]))
            if self.sfh_pars[ind].upper() =='AGE':
              maxval_valid = np.min((self.grid_arr[ind].max(), sfhparrange[1], self.gal_age))
            else:
              maxval_valid = np.min((self.grid_arr[ind].max(), sfhparrange[1]))
            self.sfhpar_lims.append(np.array((minval_valid, maxval_valid)))
            
        print('      INFO: SFH PAR{} range is: {:.1f} - {:.1f}'.format(ind+1, self.sfhpar_lims[ind][0], self.sfhpar_lims[ind][1]))
        return self.sfhpar_lims[ind]

    def read_pdf_prior(self, prvals, bounds):
        #Column 1 is the parameter value (increasing), column 2 is the pdf (any normalisation)
        xfile, pdffile = np.loadtxt(prvals[0], usecols=(0,1), unpack=True, ndmin=2)
        
        minval = max(bounds[0], xfile[0])
        maxval = min(bounds[1], xfile[-1])
        if len(prvals) == 3:
            minval = max(minval, float(prvals[1]))
            maxval = min(maxval, float(prvals[2]))
        
        xgrid = np.linspace(minval, maxval, 5000)
        pdf   = np.interp(xgrid, xfile, pdffile)
        if minval >= maxval or pdf.max() <= 0:
            raise ValueError('The prior in {} is empty between {} and {}'.format(prvals[0], minval, maxval))
        
        #The small floor is needed to have a cdf that always increases
        pdf = np.maximum(pdf, 1e-12*pdf.max())
        cdf = np.append(0, np.cumsum(0.5*(pdf[1:]+pdf[:-1])))
        return xgrid, cdf/cdf[-1]


    def spec_init(self, specfile, resfile, polymax, cropspec):

        #so it can be used in the fit           
        file = fits.open(specfile)
        obj       = np.asarray(file[0].data, dtype=float)
        obj_noise = np.asarray(file[1].data, dtype=float)
        wl_obj    = np.asarray(file[2].data, dtype=float)
                
        #open up resolution file
        rfile = fits.open(resfile)
        rhdr = rfile[0].header
        
        lsf_res = np.asarray(rfile[0].data, dtype=float) #This is R
        crval, cdelt, crpix, size = rhdr['CRVAL1'], rhdr['CD1_1'], 1., rhdr['NAXIS1']
        lsf_wl = ((np.arange(size, dtype=float)+1 - crpix)*cdelt + crval)
        lsf_res = lsf_wl / lsf_res #Now in FWHM in A
        rfile.close()
        
        #clip off the spectrum as requested by the user
        range_crop = (wl_obj > cropspec[0]) & (wl_obj < cropspec[1])
        
        wl_obj = wl_obj[range_crop]
        obj = obj[range_crop] * self.spfunit
        obj_noise = obj_noise[range_crop] * self.spfunit
        npix_obj = len(wl_obj)
        
        goodpix_lin =  np.isfinite(obj) & np.isfinite(obj_noise)
        if goodpix_lin.sum() <10:
           print('    WARNING: Too few spectral valid points. Spectrum will not be fit.')
           self.fit_spec=False
        
        #rebin the object to log
        log_wl, dlam_log = np.linspace(np.log10(wl_obj[0]), np.log10(wl_obj[-1]), npix_obj, retstep=True)
        log_wl_edges = np.r_[log_wl-dlam_log/2., log_wl[-1:]+dlam_log/2.]
        
        log_obj = sincrebin(10**log_wl, wl_obj, obj)
        log_noise = np.sqrt(sincrebin(10**log_wl, wl_obj, obj_noise**2))
        
        #mask nans, pixels with zero noise and data equal to zero
        goodpix_spec = np.isfinite(log_obj) & np.isfinite(log_noise) & (log_noise>0) & (log_obj!=0)

        #Filter to avoid edge effects due to sincrebin
        goodpix_spec = minfilt(goodpix_spec, size=3)
                  
        #mp.plot(log_wl, log_obj, 'k-')
        #mp.plot(log_wl[~goodpix_spec], log_obj[~goodpix_spec], 'ro', mec='red', ms=3.0)
        #mp.show()
        
        #setup for polynomial normalization
        low_log, high_log = min(log_wl), max(log_wl)
        slam_log = high_log-low_log
        mlam_log = (high_log+low_log)/2.
        
        low_lin, high_lin = min(wl_obj), max(wl_obj)
        mlam_lin = (high_lin+low_lin)/2.
        
        scaled_lambda = (log_wl - mlam_log) * 2/slam_log
        poly_deg = min(int((high_lin - low_lin)/100.), polymax)
        
        #normalize the observed spectrum
        #norm_window = ((log_wl > np.log10(mlam_lin-125)) & (log_wl < np.log10(mlam_lin+125)))
        #spec_norm = np.nansum(log_obj[norm_window]/log_noise[norm_window]**2)/np.nansum(1./log_noise[norm_window]**2)
        
        dummy, spec_norm, dummy = stats.sigma_clipped_stats(log_obj[goodpix_spec])
        
        log_obj   = log_obj/spec_norm
        log_noise = log_noise/spec_norm
                
        #Prepare absorption profile (wave must be rest)    
        spec_k_cal = self.models._make_dusty((10**log_wl)/(1+self.redshift))
        
        igm_spec = 1.
        if self.addigmtrans:
           igm_spec = igm_transmission(10**log_wl, self.redshift, self.modeldir)

        #Now work through the models (at their native resolution, the _hr grid)
        use_wl = (self.wl_hr > 900) & (self.wl_hr < 20000)
        model_spec_wl = self.wl_hr[use_wl] * (1+self.redshift)
        log_model_wl = np.arange(np.log10(model_spec_wl[0]),np.log10(model_spec_wl[-1])+dlam_log/2., dlam_log)
        
        #keep only the model pixels within 2000 pixels of the observed range, to save memory.
        #A smaller margin changes the edges of the convolved models (FFT ringing)
        imin = max(np.searchsorted(log_model_wl, log_wl[0]) - 2000, 0)
        imax = min(np.searchsorted(log_model_wl, log_wl[-1]) + 2000, len(log_model_wl))
        log_model_wl = log_model_wl[imin:imax]
        log_model_wl_edges = np.r_[log_model_wl-dlam_log/2., log_model_wl[-1:]+dlam_log/2.]
        n_model_wl = len(log_model_wl)
        npad = 2**int(np.ceil(np.log2(n_model_wl)))

        #mask pixels outside the template range
        goodpix_spec[log_wl < min(log_model_wl)] = False
        goodpix_spec[log_wl > max(log_model_wl)] = False
                
        #spectral resolutions in FWHM in A, for observations interpolate at observed-frame waves
        sps_res = np.interp(10**log_wl, self.wl_hr*(1+self.redshift), self.sps_res_val) 
        obs_res = np.interp(10**log_wl, lsf_wl, lsf_res)
                
        kms2pix = np.log(10)*self.clight*dlam_log/1e13

        sps_kms = (sps_res/2.355)*(self.clight/1e13)/((10**log_wl)/(1+self.redshift))
        obs_kms = (obs_res/2.355)*(self.clight/1e13)/((10**log_wl)) #Wave here has to be obs frame
        kernel_kms = np.sqrt(obs_kms**2 - sps_kms**2) #if positive then observations have lower resolution

        #fig, ax = mp.subplots()
        #ax.plot(10**log_wl, sps_kms, '-k')
        #ax.plot(10**log_wl, obs_kms, '-r')
        #mp.show()
                
        #models on the log wavelength grid of the spectrum
        log_spec_grid, log_fysp_grid = self._log_grid(self.mod_grid_hr, self.fym_grid_hr, self.par_len, use_wl, model_spec_wl, log_model_wl)
        log_spec_grid2, log_fysp_grid2 = None, None
        if self.sfh2:
           log_spec_grid2, log_fysp_grid2 = self._log_grid(self.mod_grid2_hr, self.fym_grid2_hr, self.par2_len, use_wl, model_spec_wl, log_model_wl)

        #cut down emission line arrays for the spectral grid. Lines further than 10 sigma (for the 
        #largest velocity and line width) from the observed range give exactly zero flux and are not used
        vmax = np.max(np.abs(self.vel_lims)) + 10.*np.sqrt(self.emmsig_lims[1]**2 + np.nanmax(obs_kms)**2)
        vmax_frac = vmax/(self.clight/1e13)
        emm_obs_wls = self.emm_wls*(1+self.redshift)
        log_emm_use = (emm_obs_wls > 10**log_model_wl[0]) & (emm_obs_wls < 10**log_model_wl[-1]) & \
                      (emm_obs_wls*(1+vmax_frac) > 10**log_wl_edges[0]) & (emm_obs_wls*(1-vmax_frac) < 10**log_wl_edges[-1])
        log_emm_wls = self.emm_wls[log_emm_use] *(1+self.redshift)
        log_emm_scales = self.emm_scales[:,:,:,log_emm_use]
        
        #tha = np.where((log_emm_wls/(1+self.redshift) > 6560) & (log_emm_wls/(1+self.redshift) < 6565))
        #thb = np.where((log_emm_wls/(1+self.redshift) > 4858) & (log_emm_wls/(1+self.redshift) < 4864))
        #print tha, thb
        
        #only the first npix_obj+1 edges of the model grid are used (they are shifted to the observed edges by vsys_pix)
        diff_pix = (log_model_wl_edges[None,:npix_obj+1] - np.log10(log_emm_wls)[:,None])/dlam_log #in pixels
        vsys_pix = (log_model_wl[0] - log_wl[0])*np.log(10)*self.clight/kms2pix/1e13
        
        #Add relevant values to arrays
        self.wl_obj.append(wl_obj)
        self.obj.append(obj)
        self.obj_noise.append(obj_noise)
        self.npix_obj.append(npix_obj)
        self.log_wl.append(log_wl)
        self.log_wl_edges.append(log_wl_edges)
        self.log_obj.append(log_obj)
        self.log_noise.append(log_noise) 
        self.goodpix_spec.append(goodpix_spec) 
        self.log_model_wl.append(log_model_wl)
        self.log_model_wl_edges.append(log_model_wl_edges)
        self.n_model_wl.append(n_model_wl)
        self.spec_norm.append(spec_norm)
        self.spec_k_cal.append(spec_k_cal)
        self.igm_spec.append(igm_spec)
        self.npad.append(npad)
        self.poly_deg.append(poly_deg)
        self.kms2pix.append(kms2pix)
        self.kernel_kms.append(kernel_kms)
        self.obs_kms.append(obs_kms)
        self.log_spec_grid.append(log_spec_grid)
        self.log_fysp_grid.append(log_fysp_grid)
        self.log_spec_grid2.append(log_spec_grid2)
        self.log_fysp_grid2.append(log_fysp_grid2)
        self.log_emm_wls.append(log_emm_wls)
        self.log_emm_scales.append(log_emm_scales)
        self.scaled_lambda.append(scaled_lambda)
        self.diff_pix.append(diff_pix)
        self.vsys_pix.append(vsys_pix)
    
    def _log_grid(self, mod_grid_hr, fym_grid_hr, par_len, use_wl, model_spec_wl, log_model_wl):
        
        #Resample the models (and the young fraction) to the log wavelength grid of a spectrum
        log_spec_grid = np.zeros(par_len+[len(log_model_wl)], dtype=np.float32)
        log_fysp_grid = np.zeros_like(log_spec_grid)
        
        tmprange = [np.arange(n) for n in par_len]
        for it in itertools.product(*tmprange):
            fullit = it + (Ellipsis,)
            this_templ = mod_grid_hr[fullit]  
            this_young = fym_grid_hr[fullit] * this_templ
            log_spec  = np.interp(10**log_model_wl,  model_spec_wl, this_templ[use_wl]/(1+self.redshift))
            log_young = np.interp(10**log_model_wl,  model_spec_wl, this_young[use_wl]/(1+self.redshift))

            log_spec_grid[fullit] = log_spec
            log_fysp_grid[fullit] = log_young/log_spec
        
        return log_spec_grid, log_fysp_grid
    
    #The solvers see only the free parameters: cube has nfree elements
    def _scale_cube_dy(self, cube):

        sc_cube = np.copy(cube)
        for ii in range(self.nfree):
            sc_cube[ii] = np.interp(sc_cube[ii], self.prior_cdf[self.free[ii]], self.prior_x[self.free[ii]])
        return sc_cube


    #This should be used with MultiNest 
    def _scale_cube_mn(self, cube, ndims, nparams):
        for ii in range(ndims):
            cube[ii] = np.interp(cube[ii], self.prior_cdf[self.free[ii]], self.prior_x[self.free[ii]])

        return

    #This should be used with UltraNest
    def _scale_cube_un(self, cube):
        return self._scale_cube_dy(cube)

    def full_pars(self, pfree):
        #From the free parameters of the solvers to all the parameters, in the order of parnames
        p = np.copy(self.fixed)
        for ii in range(self.nfree):
            p[self.free[ii]] = pfree[ii]
        for ind in self.tied:
            p[ind] = self.tied_fac[ind]*p[self.tied_to[ind]]
        return p

    def full_samples(self, samples):
        #Same as full_pars for an array of samples (one sample per row)
        out = np.zeros((len(samples), self.ndims))
        for ii in range(len(samples)):
            out[ii] = self.full_pars(samples[ii])
        return out

    def _losvd_rfft(self, vel, sigma, spid):
        """Generate analytic fourier transform of the LOSVD following Cappellari et al. 2016 and pPXF,
        simplified for purposes here"""
        nl = self.npad[spid]//2 + 1
        losvd_rfft = np.zeros(nl, dtype=complex)
        vel_pix = vel/self.kms2pix[spid] + self.vsys_pix[spid]
        sigma_pix = sigma/self.kms2pix[spid] #20230718 Removed sigma**2 due to issue with units

        #compute the FFT
        a = vel_pix / sigma_pix
        w = np.linspace(0, np.pi*sigma_pix, nl)
        losvd_rfft[:] = np.exp(1j*a*w - 0.5*w**2)

        return np.conj(losvd_rfft)

    def _vel_convolve_fft(self, spec, sigma, vel, spid):
        
        #convolve input spectrum to given velocity
        #generate kernel (in pixels)
        fft_losvd = self._losvd_rfft(vel, sigma, spid)

        #pre-compute fft of the continuum template library
        fft_template = np.fft.rfft(spec, n=self.npad[spid], axis=0)

        tmpl = np.fft.irfft(fft_template*fft_losvd)

        return tmpl[:self.n_model_wl[spid]]

    def _get_filters(self, red_wl):
        #red_wl is the observed frame wavelength grid on which the filters are computed
        #fetch filter transmission curves from FSPS
        #normalize and interpolate onto standard grid
        bands = np.zeros((self.n_bands, len(red_wl)), dtype=float)
        pivot = np.zeros(self.n_bands, dtype=float)
        
        #lookup for filter number given name (the database is read once in the model library)
        filters_db = self.models.filters_db
        
        for ii, filt in enumerate(self.filters):
            
            if 'line' in filt: #not sure what this is for
             return 0,0
           
            fobj = get_filter(filters_db, filt)
            fwl, ftrans = fobj.transmission
            ftrans = np.maximum(ftrans, 0.)
            trans_interp = np.asarray(np.interp(red_wl, fwl, ftrans, left=0., right=0.), dtype=float) 

            #normalize transmission
            ttrans = np.trapezoid(np.copy(trans_interp)*red_wl, red_wl) #for integrating f_lambda
            if ttrans < self.small_num: ttrans = 1.
            ntrans = np.maximum(trans_interp / ttrans, 0.0)
            
            if 'mips' in filt:
                td = np.trapezoid(((fobj.lambda_eff/red_wl)**(2.))*ntrans*red_wl, red_wl)
                ntrans = ntrans/max(1e-70,td)

            if 'irac' in filt or 'pacs' in filt or 'spire' in filt or 'iras' in filt: 
                td = np.trapezoid(((fobj.lambda_eff/red_wl)**(1.))*ntrans*red_wl, red_wl)
                ntrans = ntrans/max(1e-70,td)
            
            #Calculate pivot wavelength following equation lam_pivot from SVO filter service
            pivot_wl = np.sqrt(np.trapezoid(ntrans*red_wl, red_wl) / np.trapezoid(ntrans / red_wl, red_wl))
            bands[ii,:] = ntrans
            pivot[ii] = pivot_wl
        
        return bands, pivot

    def _get_mag_single(self, spec, ret_flux=True):
        
        #compute observed frame magnitudes and fluxes, return what has been requested
        
        #trapezoid integral of bands*spec*red_wl over red_wl (as done by getmag_spec)
        tflux = np.dot(self.band_matrix, spec)

        if not ret_flux:
            tmag = -2.5*np.log10(tflux*self.fscale) - 48.6
            if np.all(tflux) > 0:
                return tmag
            else:
                tmag[tflux <= 0] = -99.
                return tmag
        
        #Return fluxes in erg/s/cm^2/A
        if np.all(tflux) > 0:        
            return tflux*self.fscale
        else:
            flux = tflux*self.fscale
            flux[tflux <= 0] = 0.
            return flux 

    def lnprior(self, p, ndim):
        if all(b[0] <= v <= b[1] for v, b in zip(p, self.bounds)):
            
            pav = 0
            for par in range(ndim):
                if self.prtype[par] == 'gauss':
                  val = self.gauss_mean[par]
                  sig = self.gauss_sig[par]
                  pav  +=  -0.5*(((p[par]-val)/sig)**2 + np.log(2.*np.pi*sig**2))
            
            return pav

        return -np.inf

    def lnlhood_worker(self, p):

        spec_lhood = 0
        phot_lhood = 0

        #### APPLY THE PRIOR FIRST, no need to compute the models outside of it #####
        pr = self.lnprior(p, self.ndims)

        if not np.isfinite(pr):
            return -np.inf

        if self.fit_spec == True:
          
          for ss in range(self.n_spec):
            model_spec = self.reconstruct_spec(p, self.ndims, ss)
            
            if np.all(model_spec == 0.):
                return -np.inf

            ispec2 = 1./((self.log_noise[ss]*np.exp(p[self.sfh_npars+11+ss]))**2)

            spec_lhood += -0.5*np.nansum((ispec2*(self.log_obj[ss]-model_spec)**2 - np.log(ispec2) + np.log(2.*np.pi))[self.goodpix_spec[ss]])
                  
           
        if self.fit_phot == True:
          
          model_phot, _ = self.reconstruct_phot(p, self.ndims)
         
          if np.all(model_phot == 0.) or np.any(~np.isfinite(model_phot)):
             return -np.inf

          iphot2 = self.iphot2

          if np.sum(self.lim_obs):
             #Log of the Gaussian cumulative probability for the upper limits, same as log(0.5*(1+erf(x/sqrt(2)))).
             #log_ndtr stays accurate far in the tail, where the erf form rounds to log(0) = -inf (beyond about 8 sigma)
             lnlim = log_ndtr((self.eflux_obs-model_phot)/self.eflux_obs)[self.lim_obs == 1]
             phot_lhood = np.nansum(-0.5*((iphot2*(self.flux_obs-model_phot)**2)[self.lim_obs == 0] - \
                     np.log(iphot2[self.lim_obs == 0]) + np.log(2.*np.pi))) + \
                     np.nansum(lnlim)
          else:
             phot_lhood = -0.5*np.nansum(((iphot2*(self.flux_obs-model_phot)**2) - np.log(iphot2) + np.log(2.*np.pi)))

        return spec_lhood + phot_lhood + pr
    
    #This should be used with Dynesty
    def lnlhood_dy(self, p):
        
        return  self.lnlhood_worker(self.full_pars(p))

    #This should be used with Multinest
    def lnlhood_mn(self, p, ndim, nparams):
        
        return self.lnlhood_worker(self.full_pars([p[ii] for ii in range(ndim)]))
    
    #This should be used with UltraNest    
    def lnlhood_un(self, p):
        
        val = self.lnlhood_worker(self.full_pars(p))
        if np.isfinite(val):
          return val
        else:
         return -1e70  
        
    #This should be used with PolyChord (returns logL and the empty list of derived parameters)
    def lnlhood_pc(self, p):
        
        return self.lnlhood_un(p), []
        
    def _get_mstars(self, p):
        
        #surviving stellar mass per unit mass formed in the first SFH
        isfh = tuple(p[:self.ngrid])
        mstars = self.interp(self.phy_grid, isfh, self.grid_arr)[0]
        if self.sfh2:
           mstars += p[self.ngrid]*self.interp2(self.phy_grid2, tuple(p[self.sfh2_ind]), self.grid2_arr)[0]
        return mstars
    
    def _get_models(self, mod_grid, fym_grid, mod_grid2, fym_grid2, p, nwl=None):
        
        #Interpolate the models (per unit surviving mass) at p, only the first nwl pixels if given. 
        #Returns the total and the young spectra. With a second SFH the two spectra are summed
        #weighting each by its surviving mass
        isfh = tuple(p[:self.ngrid])
        spec  = self.interp(mod_grid[...,:nwl], isfh, self.grid_arr)
        young = self.interp(fym_grid[...,:nwl], isfh, self.grid_arr) * spec
        
        if self.sfh2:
           isfh2 = tuple(p[self.sfh2_ind])
           mass1 = self.interp(self.phy_grid, isfh, self.grid_arr)[0]
           mass2 = p[self.ngrid]*self.interp2(self.phy_grid2, isfh2, self.grid2_arr)[0]
           spec2  = self.interp2(mod_grid2[...,:nwl], isfh2, self.grid2_arr)
           young2 = self.interp2(fym_grid2[...,:nwl], isfh2, self.grid2_arr) * spec2
           spec  = (mass1*spec  + mass2*spec2)  / (mass1+mass2)
           young = (mass1*young + mass2*young2) / (mass1+mass2)
        
        return spec, young

    def _get_clyman(self, spec, fesc): #compute number of Lyman continuum photons
        #spectrum in erg/s/cm2/A so it returns the flux of ionizing photons not the rate
        #only the first ilyman+1 pixels are used, so spec can also be cut at that length
        nlyman = np.dot(self.lyman_weights, spec[:self.ilyman+1])

        #modify input spectrum to remove photons 
        if fesc>0:
           spec[:self.ilyman] *= fesc
    
        return nlyman*(1.-fesc), spec
      
    def _get_nebular(self, emm_spec): 
        
        emm_young = self.clyman_young * emm_spec 
        emm_old   = self.clyman_old   * emm_spec 
        
        return emm_young, emm_old

    def _make_spec_emm(self, vel, sigma, emm_age, emm_ion, emm_z, spid):
        
        vel_pix = vel/self.kms2pix[spid] + self.vsys_pix[spid]
        
        #Here assume the narrowest line is defined by the resolution of the observations
        #Need to extend the array by one element because of the diff functions below. 
        #Resolution is a smooth function so it should be ok
        obs_kms = np.r_[self.obs_kms[spid],self.obs_kms[spid][-1]]
        sigma_pix = np.sqrt(sigma**2+obs_kms**2)/self.kms2pix[spid]

        temp_emm_scales = _interp.tri_interp(self.log_emm_scales[spid], (emm_z, emm_ion, emm_age), (self.emm_logz, self.emm_ions, self.emm_ages)) 
        
        #t1 = np.where((self.log_emm_wls[spid]/(1+self.redshift) > 1215.5) & (self.log_emm_wls[spid]/(1+self.redshift) < 1215.9))
        #t2 = np.where((self.log_emm_wls[spid]/(1+self.redshift) > 1402) & (self.log_emm_wls[spid]/(1+self.redshift) < 1404))
        #print(t1, t2, temp_emm_scales[t1], temp_emm_scales[t2])
                
        emm_grid = np.sum(temp_emm_scales[:,None]*\
                np.diff(0.5*(1.+erf((self.diff_pix[spid]-vel_pix)/np.sqrt(2.)/sigma_pix)), axis=1)/\
                np.diff(10**self.log_wl_edges[spid])[None,:], axis=0)
        
        return emm_grid

    def reconstruct_spec(self, p, ndim, spid, retall=False):
        
        #Parameters: SFHpars, Av, Av_ext, Alpha, Lmass, Sigma, Vel, SigmaGas, AgeGas, IonGas, logZGas, Fesc, lnf1, lnf2
        #           sfh_npars    0      1     2     3      4     5      6        7       8        9      10     11    12
        
        iav, iav_ext, _, ilmass, isig, ivel, isig_gas, iage_gas, iion_gas, izgas, ifesc = p[self.sfh_npars:self.sfh_npars+11] 
        
        #interpolate the photometric grid (non redshifted) only up to the Lyman limit,
        #as it is only needed for the lyman continuum photons (this part of the grid is not binned)
        spec_model, young_model = self._get_models(self.mod_grid, self.fym_grid, self.mod_grid2, self.fym_grid2, p, self.ilyman+1)
        old_model = spec_model - young_model

        #get number of lyman continuum photons
        self.clyman_young, temp_young = self._get_clyman(young_model, ifesc)
        self.clyman_old,   temp_old   = self._get_clyman(old_model, ifesc)

        #build the emission line arrays and attenuate given Av and A_extra
        emm_lines_spec     = self._make_spec_emm(ivel, isig_gas, iage_gas, iion_gas, izgas, spid)
        emm_young, emm_old = self._get_nebular(emm_lines_spec)

        #Fobs = Fint*10^(-0.4*Alam/Av*Av)
        att_old   = 10**(-iav*self.spec_k_cal[spid])
        att_young = 10**(-(iav+iav_ext)*self.spec_k_cal[spid])
        dusty_emm = (att_old * emm_old + att_young * emm_young) * self.igm_spec[spid]
        
        #interpolate the spectral model grid to given values (this is in the observed frame, i.e. redshifted)
        hr_spec_model, hr_young_model = self._get_models(self.log_spec_grid[spid], self.log_fysp_grid[spid], \
                                        self.log_spec_grid2[spid], self.log_fysp_grid2[spid], p)
                
        #attenuate the continuum model and convolve to given dispersion
        spec_young = self._vel_convolve_fft(hr_young_model, isig, ivel, spid)[:self.npix_obj[spid]]
        spec_old   = self._vel_convolve_fft(hr_spec_model-hr_young_model, isig, ivel, spid)[:self.npix_obj[spid]]
        
        #Now convolve to intrumental resolution only if observations are lower res than model
        if np.all(np.isfinite(self.kernel_kms[spid])):
              spec_young = broaden(spec_young, self.kernel_kms[spid]/self.kms2pix[spid])
              spec_old   = broaden(spec_old,   self.kernel_kms[spid]/self.kms2pix[spid])
                        
        dusty_spec = (att_old * spec_old + att_young * spec_young) * self.igm_spec[spid]
                
        #rescaled variance
        scale_sig = self.log_noise[spid]*np.exp(p[self.sfh_npars+11+spid])
        
        #remove shape differences between spectrum and model
        try:
           if self.poly_deg[spid]>0:
             cont_poly = self._poly_norm(self.log_obj[spid]/(dusty_spec+dusty_emm), scale_sig**2/(dusty_spec+dusty_emm)**2, self.poly_deg[spid], spid)
           else:
             print('     WARNING: Using fixed scaling of spectra')
             cont_poly = np.ones_like(dusty_spec) * self.fscale * 10**ilmass / self.spec_norm[spid]
        except:
           return np.zeros((2))
        
        #fig, ax = mp.subplots()
        #ok = (self.goodpix_spec[spid]) 
        #ax.scatter(10**self.log_wl[spid][ok], self.log_obj[spid][ok], marker='o', color='red')
        #ax.plot(10**self.log_wl[spid][ok], self.log_obj[spid][ok], '-k')
        #ax.plot(10**self.log_wl[spid][ok], ((dusty_spec+dusty_emm)*cont_poly)[ok], '-r')
        #ax.plot(10**self.log_wl[spid][ok], ((dusty_spec)/np.median(dusty_spec))[ok], '-b')
        #mp.show()
                        
        totspec = (dusty_spec + dusty_emm)*cont_poly
        contspec = dusty_spec*cont_poly
        emispec  = dusty_emm*cont_poly
                
        if retall:
          return totspec, contspec, emispec
        else:
          #return the re-normalized model + emission lines
          return  totspec


    def reconstruct_phot(self, p, ndim):

        #Parameters: SFHpars, Av, Av_ext, Alpha, Lmass, DUMMY, DUMMY, DUMMY, AgeGas, IonGas, logZGas, Fesc, DUMMY, DUMMY
        #                      0      1     2     3      4       5      6      7       8        9      10     11     12
        
        iav, iav_ext, ialpha, ilmass, _, _, _, iage_gas, iion_gas, izgas, ifesc = p[self.sfh_npars:self.sfh_npars+11] 
        
        #interpolate the full photometric grid (non redshifted for lyman continuum photons)
        spec_model, young_model = self._get_models(self.mod_grid, self.fym_grid, self.mod_grid2, self.fym_grid2, p)
        old_model = spec_model - young_model

        #get number of lyman continuum photons
        self.clyman_young, temp_young   = self._get_clyman(young_model, ifesc)
        self.clyman_old,   temp_old     = self._get_clyman(old_model, ifesc)
        
        #### Include nebular emission ####
        iemm_lines = _interp.tri_interp(self.emm_lines_all, (izgas, iion_gas, iage_gas), (self.emm_logz, self.emm_ions, self.emm_ages)) 
        emm_young, emm_old = self._get_nebular(iemm_lines)

        #Send model to observed frame, scale flux down and wave up (wave is pre computed as self.wl_red)
        tot_young = (temp_young+emm_young) / (1+self.redshift)
        tot_old   = (temp_old  +emm_old) / (1+self.redshift)

        #attenuate photometry spectrum, k_cal is precomputed in the rest frame as it should be
        #att_old is 10**(-iav*k_cal) and att_young is 10**(-(iav+iav_ext)*k_cal)
        att_old   = np.exp(iav*self.lnatt_cal)
        att_young = att_old * np.exp(iav_ext*self.lnatt_cal)

        self.dusty_phot_young = att_young * tot_young
        self.dusty_phot_old   = att_old * tot_old
        self.dusty_phot       = self.dusty_phot_young + self.dusty_phot_old

        #### THERMAL DUST EMISSION ####
        #Energy balance: both luminosities are computed from the spectra already divided by (1+z),
        #so the absorbed energy has the same units as dusty_phot. (Before Dec 2026 lbol_init was not
        #divided by (1+z), which overestimated the dust emission of objects at z>0)
        lbol_init = np.dot(self.wl_weights, tot_young+tot_old)
        lbol_att  = np.dot(self.wl_weights, self.dusty_phot)

        dust_emm = (lbol_init - lbol_att)

        #The dust emission is zero below 2.5um, so it is computed only from pixel idust onwards
        ir_weights = self.wl_weights[self.idust:]
        ir_att_old = att_old[self.idust:]
        ir_model   = spec_model[self.idust:]
        tdust_phot = _interp.interp(self.dh_dustemm[:,self.idust:], (ialpha,), (self.dh_alpha,))

        #remove stellar component which is included in dale models (2.5-3um window)
        win = self.ndustwin
        scale = np.sum(ir_model[:win]*tdust_phot[:win]) / np.sum(ir_model[:win]*ir_model[:win])

        tdust_phot -= scale*ir_model
        tdust_phot[tdust_phot < 0.] = 0.

        norm = np.dot(ir_weights, tdust_phot)

        dust_phot = tdust_phot * dust_emm / norm
        tdust_phot = np.zeros_like(dust_phot)
        icnt = 0.
        lboln, lbolo = 0, 1e5

        while (lbolo-lboln) > 1e-15 and icnt < 5:
            lbolo = np.dot(ir_weights, dust_phot)
            dust_phot = dust_phot * ir_att_old

            tdust_phot += dust_phot

            lboln = np.dot(ir_weights, dust_phot)
            dust_phot = np.maximum(tdust_phot*(lbolo-lboln)/norm, self.small_num)
            icnt += 1

        self.dusty_phot_dust = np.zeros(self.n_wl, dtype=float)
        self.dusty_phot_dust[self.idust:] = tdust_phot

        #The IGM absorbs the light after the dust, it does not enter the energy balance
        self.dusty_phot_young = self.dusty_phot_young * self.igm_phot
        self.dusty_phot_old   = self.dusty_phot_old * self.igm_phot
        self.dusty_phot       = self.dusty_phot * self.igm_phot

        total_phot = self.dusty_phot + self.dusty_phot_dust
        flux_model = self._get_mag_single(total_phot)

        return flux_model*(10**ilmass), total_phot*(10**ilmass)

    def _poly_norm(self, spectrum, noise, degree, spid):
        good = np.isfinite(noise) & np.isfinite(spectrum) & (noise > 0) & self.goodpix_spec[spid]
        coeff = np.polyfit(self.scaled_lambda[spid][good], spectrum[good], degree, w=1./np.sqrt(noise[good]))
        return np.polyval(coeff, self.scaled_lambda[spid])

    def reconstruct_sfh(self, p, ndim):
        #parameters
        isfh = tuple(p[:self.ngrid])
        
        #interpolate the sfh grid (per unit mass formed in the first SFH)
        sfh_interp = self.interp(self.sfh_grid, isfh, self.grid_arr)
        age_interp = self.interp(self.age_grid, isfh, self.grid_arr)
        if self.sfh2:
           sfh_interp += p[self.ngrid]*self.interp2(self.sfh_grid2, tuple(p[self.sfh2_ind]), self.grid2_arr)

        return sfh_interp, age_interp[0]
    
    def __call__(self, p):
        lp = self.lnprior(p, ndim)
        if not np.isfinite(lp):
            return -np.inf

        lh = self.lnlhood(p)
        if not np.isfinite(lh):
            return -np.inf

        return lh + lp

    def __enter__(self):
        return self
        
    def __exit__(self, type, value, trace):
        gc.collect()


