"""
Restructured once more, now we take LensFuel to define several aspects which depends on the model we are running:
    - kwargs_source
    - kwargs_add_lens (e.g. LOS)
    - Simulation properties
"""
import dill,os
import warnings
import numpy as np
from copy import deepcopy
# for debug plots
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

from scipy.spatial import Delaunay
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RectBivariateSpline,griddata

import astropy.units as u
from astropy.stats import sigma_clip

from lenstronomy.Util.util import array2image,image2array 
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.ImSim.Numerics.numerics_subframe import NumericsSubFrame

# My libs
import nazgul.MountDoom.cracks_of_doom as cod
from python_tools.get_res import load_whatever
from python_tools.tools import to_dimless,mkdir,to_uid,silencer,dict_equal

# Class structure
from nazgul.basic_gal import BasicGal
from nazgul.MountDoom.generate_gal_lens import GalLens
from nazgul.MountDoom.cracks_of_doom import store_lens,_resolve_gal_path,LoadLens

# Default values
# particle lens class and params.
from nazgul.pathfinder import tmp_dir
from nazgul.configurations import pixel_num,min_thetaE
from nazgul.MountDoom.cracks_of_doom import source_model_list,get_kwargs_sourceSim


verbose = True
empty_kwargs_add_lenses = {"lens_model_list":[],"kwargs_lens":[]}


def _init_LensSystem_from_GalLens(obj,galLens,lensFuel,kwargs_lensmodel={}):
    galLens.unpack()
    obj.gallens = galLens
    # We assume that the cosmology has to be the same as the galaxy:
    obj.cosmo               = galLens.cosmo
    # LensModel
    obj.kwargs_lensmodel    = kwargs_lensmodel
    obj._reformat_kwargs_lensmodel() # ensure it contains at least the redshifts
    obj.lensFuel            = lensFuel
    obj.lensFuel.setup(galLens)
    # Setup additional lens parameters
    obj.kwargs_add_lenses   = lensFuel.kwargs_add_lenses
    # Initiate the Sim and Obs.Sim
    obj.SimTrue             = lensFuel.SimTrue
    obj.SimObs              = lensFuel.SimObs 
    obj.savedir             = lensFuel.savedir
    mkdir(obj.savedir)
    return obj
    
class LensSystem(BasicGal):
    # Large attributes to not store and to recompute/reload BEFORE computation
    _large_attributes_setup  = []
    # Large attributes to not store and to recompute/reload AFTER computation
    _large_attributes_unpack = ["cosmo","lens_model"]
    # the following are model-run dependent
    _attributes_not_to_store= ["model_res_dir",
                               "deltaPix",
                               "pixel_num"]
    def __init__(self,
                 lensFuel,
                 kwargs_gallens,     
                 kwargs_lensmodel={},
                 ):
        """
        :param
            kwargs_gallens: Defining the Galaxy lens parameters:
                Galaxy :           PartGal instance
                kwlens_part:       kw_args of the PartLens class
                pixel_num:         int, number of pixel
                kw_prior_z_source: kwargs, define the prior distribution of the z_source to be sampled from
                min_thetaE:        float (ideally with units of arcsec), define the minumum thetaE for which the galaxy is considered a lens
           
            lensFuel: Instance of LensFuel class, defining additional lensing models (e.g. LOS), 
                    the source profile and the simulated observational properties
            kwargs_lensmodel: additional kwargs to pass to LensModel (e.g. z_lens, as != z_galaxy)
        """ 

        # initialise it independently
        galLens = GalLens(**kwargs_gallens)
        self    = _init_LensSystem_from_GalLens(obj=self,
                                                galLens=galLens,
                                                lensFuel=lensFuel,
                                                kwargs_lensmodel=kwargs_lensmodel)
        

    def _identity(self):
        return (
            self.gallens._identity(),
            self.lensFuel._identity(),
            self.kwargs_lensmodel)
        
    def _needs_setup(self):
        # overwrite need setup to the specifics of this class
        
        # if lacks very necessary classes: 
        _maps  =["alpha","psi","hessian","kw_shear","kw_crit"]
        _req_classes = [i+"_default" for i in _maps]
        if not all([hasattr(self,rqc) for rqc in _req_classes]):
            return True
            
        # if the gallens needs to be setup
        if self.gallens._needs_setup():
            return True
        # if the source position has to be sampled
        if not hasattr(self,"kwargs_source"):
            return True
        # if truth are not present
        if not os.path.isfile(self.path_kw_truths):
            return True
        # if lacks necessary classes: (note:lightweight, so we still store them
        _req_classes = ["data_class","psf_class","source_model_class","kwargs_numerics"]
        if not all([hasattr(self,rqc) for rqc in _req_classes]):
            return True
            
        return False
        
    @silencer
    def setup(self,
                #update_source_pos=True,
                reload=True,
                verbose=verbose):
        if not self._needs_setup():
            # skip unecessary setup
            return 0
        upload_successful = False
        if reload:
            upload_successful = self.upload_prev()
            
        if not upload_successful:
            self._setup(verbose=verbose)
            
    def _setup(self,verbose=verbose):
        self.gallens.unpack()
        self.gallens.run()
        self.create_lens(verbose=verbose)
        # change of philosophy: source need to be sampled ONCE, then it's fixed
        self.setup_kwargs_source(verbose=verbose)
        # save "truths values": for now: theta_E, kwargs_source
        self.save_truths()
        # store the results
        self.store()

    def save_truths(self):
        # save theta_E, kwargs_source and eventual kwargs_add_lenses
        # note: the lens is centred in 0,0
        kw_truths = {"theta_E_lens0":     self.gallens.thetaE.value,
                     "center_x_lens0":    0, 
                     "center_y_lens0":    0,
                     "kwargs_source":     self.kwargs_source,
                     "kwargs_add_lenses": self.kwargs_add_lenses}
        
        try:
            kw_truths_old = load_whatever(self.path_kw_truths)
            # add a hidden switch to ignore truth check 
            check_truth = not getattr(self,"_ignore_truth",False)
            if not dict_equal(kw_truths,kw_truths_old):
                if check_truth:
                    raise RuntimeError(f"Truths value have changed since last time\nNew: \n{kw_truths}\nOld: \n{kw_truths_old}\nFile: \n{self.path_kw_truths}") 
                else:
                    warnings.warn("We have different truths than the original, but I was instructed to ignore this. Be careful")
                    # We still store it just in case
                    raise FileNotFoundError
            else:
                print("Truths already present and consistent, not updating them")
        except FileNotFoundError:
            with open(self.path_kw_truths,"wb") as f:
                dill.dump(kw_truths,f)
        print(f"Stored kw_truths in {self.path_kw_truths}")
        return 0
                     
    #############################


    @property
    def pkl_path(self):
        return _resolve_gal_path(self.savedir)/f"{self.name}_{self._hash_b64}.pkl"
    @property
    def _rnd_seed(self):
        """
        Define a random seed unique for this specific lens. 
        Used for reproducibility  
        """
        _str = self._identity()
        # have to cut it if not it's too long
        seed = int(str(to_uid(_str))[:9])
        return seed

    def ReadClass(self,cl,verbose=True):
        LS = LoadLens(cl.pkl_path,verbose=verbose)
        return LS
    
    @silencer
    def _unpack(self,verbose=True):
        """Reconstruct all attributes that were intentionally removed
        before serialization.
        """
        print("Unpacking lens system...")
        self.gallens.unpack()
        self.cosmo = self.gallens.cosmo

    def __str__(self):
        """Human-readable identifier.

        Lazily initializes the name if it has not been generated yet.
        """
        return f'Name:{self.name}\nHash:{self._hash_b64}'

    @property
    def name(self):
        # define name and path of savefile
        name_lnsp = self.gallens.name
        # to correct asap
        name = name_lnsp.replace("Sub_","LS_")
        return name

    @property
    def path_kw_sampled_source(self):
        return self.savedir/f"kw_sampled_source_pos_prj{self.gallens.proj_index}.dll"
    @property
    def path_kw_truths(self):
        # this will be model dependent, stored only after lensfuel defined
        return self.savedir/f"kw_truths_prj{self.gallens.proj_index}.dll"

    def get_truths(self):
        return load_whatever(self.path_kw_truths)
        
    @classmethod
    def from_GalLens(cls, galLens,lensFuel,kwargs_lensmodel={}):
        """Construct from an existing GalLens and LensFuel instances."""
        obj = cls.__new__(cls)
        obj = _init_LensSystem_from_GalLens(obj=obj,
                                            galLens=galLens,
                                            lensFuel=lensFuel,
                                            kwargs_lensmodel=kwargs_lensmodel)
        return obj

    def _cached_by_radec(self, cache_attr, compute_fn, _radec=None):
        if _radec is None:
            default_attr = cache_attr + "_default"
            if not hasattr(self, default_attr):
                setattr(self, default_attr, compute_fn())
            return getattr(self, default_attr)
        radec_attr = "_radec_"+cache_attr

        if (not hasattr(self, cache_attr)
                or not hasattr(self, radec_attr)
                or not np.array_equal(getattr(self, radec_attr), _radec)):
            value = compute_fn(_radec=_radec)   # may raise: nothing gets stored
            setattr(self, cache_attr, value)
            setattr(self, radec_attr, np.array(_radec, copy=True))
        return getattr(self, cache_attr)
    #############################

    ###############
    ###############
    

    def create_lens(self,verbose=verbose):
        # Define the radius based on ~ theta_E
        self.radius    = self.gallens.radius
        if verbose:
            print("Image radius:",np.round(self.radius,3))        
        # setup dataclasses (dataclass,psf_class,sourcemodel and some helper kwargs):
        self.setup_dataclasses_True(verbose=verbose)
        # setup lenses 
        self.setup_lenses(verbose=verbose)        
        
    def store(self):
        store_lens(self)
        
    def setup_dataclasses_True(self,verbose=True):
        """
        Define all classes not dependent on lensing
        Handled by SimAPI
        """
        if verbose:
            print("Setting up data classes for 'true' simulation...")
        self.data_class,self.psf_class,self.source_model_class,self.kwargs_numerics = cod.get_dataclasses(self.SimTrue)
        if verbose:
            print("... 'True' Data classes set up")
        return 0

    def _reformat_kwargs_lensmodel(self):
        # ensure that kwargs_lensmodel has at least the cosmology,
        # the default z_lens and z_source (if not input differently)
        default_kw_lm = {"z_lens":self.gallens.z_lens,
                         "z_source":self.gallens.z_source,
                         "cosmo":self.cosmo}
        
        kwargs_lensmodel = self.kwargs_lensmodel
        if kwargs_lensmodel is None or kwargs_lensmodel=={}:
            # for consistency, we set z_lens==z_gal and z_source == z_source_sampled
            kwargs_lensmodel = default_kw_lm
        
        # update default_kw_lm with input kwargs_lensmodel if present
        default_kw_lm |= kwargs_lensmodel
        self.kwargs_lensmodel = default_kw_lm
        
    def setup_lenses(self,verbose=verbose):
        """
        Setup lensing parameters tailored for lenstronomy
        """
        if hasattr(self,"lens_model") and hasattr(self,"kwargs_lens"):
            if verbose:
                print("Lens model already setup")
            return 0
        if verbose:
            print("Setting up lensing parameters...")
        add_lens_model_list    = self.kwargs_add_lenses["lens_model_list"]
        add_kwargs_lens        = self.kwargs_add_lenses["kwargs_lens"]
        lens_model_list        = ["PART_GAL",*add_lens_model_list]
        self.kwargs_lens       = [{},*add_kwargs_lens]
        # gallens is passed as an object, needs to be setup before that
        self.gallens.setup()
        pkwl_part_lens         = {"lenspart":self.gallens}
        # if the z are given explicitely and are different from the default ones, use those -> will need to rescale all the maps
        if self.kwargs_lensmodel.get("z_lens",self.gallens.z_lens)!=self.gallens.z_lens:
            raise RuntimeError("pragma no cover: to implement cosmological rescaling of maps for different redshifts")
            pkwl_part_lens["z_lens"] = self.kwargs_lensmodel["z_lens"]
        if self.kwargs_lensmodel.get("z_source",self.gallens.z_source)!=self.gallens.z_source:
            raise RuntimeError("pragma no cover: to implement cosmological rescaling of maps for different redshifts")
            pkwl_part_lens["z_source"] = self.kwargs_lensmodel["z_source"]
        profile_kwargs_list    = [pkwl_part_lens]
        for adlml in add_lens_model_list:
            profile_kwargs_list.append({})
        self.lens_model = LensModel(lens_model_list=lens_model_list,
                                    profile_kwargs_list = profile_kwargs_list,
                                    **self.kwargs_lensmodel) # this might not be necessary (but shoudln't hurt either)
        if verbose:
            print("... Lensing parameters set up")
    
    ########################
    # Lensing Computations #
    ########################
    
    def _alpha_map(self,_radec=None):
        if _radec is None:
            _radec = self.gallens._radec
        print("Computing lensing alpha map from LensModel...")
        _ra,_dec = _radec
        alpha_x,alpha_y = self.lens_model.alpha(_ra, _dec, self.kwargs_lens)
        alpha_x,alpha_y = array2image(alpha_x),array2image(alpha_y)
        return alpha_x,alpha_y

    def _psi_map(self,_radec=None):
        if _radec is None:
            _radec = self.gallens._radec #arcsecs  
        print("Computing lensing PM potential  from LensModel...")
        _ra,_dec = _radec
        psi = self.lens_model.potential(_ra, _dec, self.kwargs_lens)
        psi = array2image(psi)
        return psi
        

    def alpha_map(self, _radec=None):
        
        _alpha_x,_alpha_y = self._cached_by_radec("alpha",self._alpha_map,_radec=_radec)
        return _alpha_x,_alpha_y
        """
        if _radec is None:
            if not hasattr(self, "_alpha_x_default"):
                self._alpha_x_default,self._alpha_y_default = self._alpha_map()
            return self._alpha_x_default,self._alpha_y_default
    
        if not hasattr(self, "_radec_alpha") or not np.array_equal(self._radec_alpha, _radec):
            self._radec_alpha = _radec
            self._alpha_x,self._alpha_y = self._alpha_map(_radec=_radec)
        return self._alpha_x,self._alpha_y
        """
        
    def psi_map(self, _radec=None):
        psi =  self._cached_by_radec("psi",self._psi_map,_radec=_radec)
        return psi
        """
        if _radec is None:
            if not hasattr(self, "_psi_default"):
                self._psi_default = self._psi_map()
            return self._psi_default
    
        if not hasattr(self, "_radec_psi") or not np.array_equal(self._radec_psi, _radec):
            self._radec_psi = _radec
            self._psi = self._psi_map(_radec=_radec)
        return self._psi
        """
    def _kappa_map_from_lens(self,_radec=None,exact=False):
        # compute analytically from the particles -> actually should not be the way to do it !
        print("Computing kappa map from PM...")
        # the following should prob. be in the unpack function
        if _radec is None:
            _radec = self.gallens._radec
        _ra,_dec = _radec
        # if we get here, gallens needs to be properly setup
        kappa = self.lens_model.kappa(_ra, _dec, self.kwargs_lens)
        kappa = array2image(kappa)
        return kappa
        
    def kappa_map(self,_radec=None):
        # compute from density map
        # actually better bc does not depend on the particle profile
        print("Computing kappa map from density map...")
        kappa = self.gallens._kappa_map(_radec=_radec)
        if self.kwargs_add_lenses["lens_model_list"]!=[]:
            # Add kappa of the additional profiles
            if _radec is None:
                _radec = self.gallens._radec
            _ra,_dec   = _radec
            # cached lens_model_only_add (should be always the same)
            if not hasattr(self,"_lens_model_only_add"):
                self._lens_model_only_add = LensModel(lens_model_list=self.kwargs_add_lenses["lens_model_list"],
                                           **self.kwargs_lensmodel)
                
            kappa_add  = self._lens_model_only_add.kappa(_ra, _dec, self.kwargs_add_lenses["kwargs_lens"])
            kappa     += array2image(kappa_add)
        return kappa
            
    # Shear components and caustics/CL
    def _hessian(self,_radec=None):
        """Computes the hessian matrix on the grid by taking the gradient 
        of the alpha map
        """
        print("Computing hessian as gradient of the deflection map...")
        if _radec is None:
            _radec          = self.gallens._radec
        alpha_x,alpha_y = self.alpha_map(_radec=_radec)
        _ra,_dec = _radec
        RA0,DEC0 = array2image(_ra)[0],array2image(_dec)[:,0]
        # taking the non-dimensional pixel scale for the gradient
        dalpha_x_dy, dalpha_x_dx = np.gradient(alpha_x, DEC0, RA0)   # [d/d(axis0=dec), d/d(axis1=ra)]
        dalpha_y_dy, dalpha_y_dx = np.gradient(alpha_y, DEC0, RA0)
        f_xx,f_xy,f_yx,f_yy  = dalpha_x_dx,dalpha_x_dy,dalpha_y_dx,dalpha_y_dy
        return f_xx,f_xy,f_yx,f_yy

    def hessian_map(self,_radec=None):
        hessian = self._cached_by_radec("hessian",self._hessian,_radec=_radec)
        return hessian
        
    def _get_kw_shear(self,_radec=None):
        """From the hessian matrix compute the shear components
        """
        f_xx,f_xy,f_yx,f_yy = self.hessian_map(_radec=_radec)
        # derived shear1,shear2 and shear
        shear1 = 1./2 * (f_xx - f_yy)
        shear2 = f_xy
        shear  = np.hypot(shear1,shear2)
        kw_shear = {"shear1":shear1,"shear2":shear2,"shear":shear}
        return kw_shear

    def get_kw_shear(self,_radec=None):
        kw_shear = self._cached_by_radec("kw_shear",self._get_kw_shear,_radec=_radec)
        return kw_shear
        
    def shear_map(self,_radec=None):
        return self.get_kw_shear(_radec=_radec)["shear"]
    
    # Caustics
    ##########
    def get_kw_critical_curve_caustics(self,
                                       _radec=None):
        kw_crit = self._cached_by_radec("kw_crit",self._get_kw_critical_curve_caustics,_radec=_radec)
        return kw_crit
        """
        if _radec is None:
            if not hasattr(self, "_kw_crit_default"):
                self._kw_crit_default = self._get_kw_critical_curve_caustics()
            return self._kw_crit_default
    
        if not hasattr(self, "_radec_kw_crit") or not np.array_equal(self._radec_kw_crit, _radec):
            self._radec_kw_crit = _radec
            self._kw_crit = self._get_kw_critical_curve_caustics(_radec=_radec)
        return self._kw_crit
        """
    def _get_kw_critical_curve_caustics(self,
                                       _radec=None):
        """ Fit the critical curve and map it to the caustic
        """
        # note: alpha is computed from the particle (and shear from alpha)
        # thus depends on the particle lens model chosen, while kappa
        # is obtained directly as a density map + cosmological scaling
        print("Computing critical lines...")
        alpha_x,alpha_y = self.alpha_map(_radec=_radec)
        kappa           = self.kappa_map(_radec=_radec)
        shear           = self.shear_map(_radec=_radec)

        # coords
        if _radec is None:
            _radec          = self.gallens._radec
        dir_debug = self.pkl_path.parent
        kw_crit =  compute_kw_critical_curve_caustics(alpha_x,
                                    alpha_y,
                                    kappa,
                                    shear,
                                    radec=_radec,
                                    min_points = 10,
                                    kw_extents = self.gallens.kw_extents,
                                                     dir_debug=dir_debug)
        
        return kw_crit
    ########################
    
    ########################
    # Creating Lensed image:
    ########################
    
    # Source
    #########
        
    def setup_kwargs_source(self,_radec=None,recompute=False,verbose=True):
        """
        Setup the kwarg_soure by sampling the source position within 
        the tangential critical caustic
        """
        if hasattr(self,"kwargs_source"):
            if self.kwargs_source["center_x"] == 0 and self.kwargs_source["center_y"] == 0:
                raise RuntimeError("Center of kwargs_source still 0")
            return self.kwargs_source
            
        kwargs_source = deepcopy(self.lensFuel.kwargs_source_init)
        if verbose:
            print("Sampling source position within tangential caustic")
        
        if _radec is None:
            _radec = self.gallens._radec
        rnd_seed = self._rnd_seed
        # fixing seed for reproducibility            
        print(f"Fixing seed to {rnd_seed}")
        np.random.seed(rnd_seed)
        res_path = self.path_kw_sampled_source
        try:
            assert not recompute
            kw_sampled_source_pos = load_whatever(res_path)
            old_kw_add_lens = kw_sampled_source_pos["kwargs_add_lenses"]
            if dict_equal(old_kw_add_lens,self.kwargs_add_lenses):
                if verbose:
                    print("Loaded pre-computed source position")
                ra_source  = kw_sampled_source_pos["ra_source"]
                dec_source = kw_sampled_source_pos["dec_source"]
            else:
                if verbose:
                    print(f"Pre-computed source position did not have the same additional lens parameters:\nOld:\n{old_kw_add_lens}\nNew\n{self.kwargs_add_lenses}")
                raise RuntimeError() 
        except:
            ra_source,dec_source = _sample_source_pos(self,kw_sampling_source=self.lensFuel.kw_sampling_source,_radec=_radec)
            kw_sampled_source_pos = {"ra_source":ra_source,"dec_source":dec_source,
                                     "kwargs_add_lenses":self.kwargs_add_lenses}
            with open(res_path,"wb") as f:
                dill.dump(kw_sampled_source_pos,f)
            if verbose:
                print(f"Stored computed source position {res_path}")
            
        kwargs_source["center_x"] = ra_source
        kwargs_source["center_y"] = dec_source
        self.kwargs_source = kwargs_source
        # Note: still need to convert mag in amp (Sim dependent)
        return 0
    
    # Simulating observations
    #########################
    def get_lensed_image(self,Sim,unconvolved=True):
        # We convert the magnitude into amplitude
        kwargs_source = get_kwargs_sourceSim(Sim,
                                      lens=self)
        kwargs_source_list         = [kwargs_source]
        imageNumerics,sourceModel = get_imageNumerics(Sim=Sim,return_sourceModel=True)
        image_sim = _get_lensed_image(self.alpha_map,
                                      imageNumerics,
                                      sourceModel,
                                      kwargs_source_list,
                                      gallens = self.gallens,
                                      unconvolved=unconvolved)
        return image_sim


    def obs_image(self):
        """Obtain simulated observed images 
        """
        image_SimObs     = self.get_lensed_image(Sim=self.SimObs,
                                                 unconvolved=False)
        # noisy:
        rnd_seed = self._rnd_seed
        # fixing seed for reproducibility            
        #print(f"Fixing seed to {rnd_seed}")
        rnd_state = np.random.get_state()
        np.random.seed(rnd_seed)
        image_SimObsnoisy  = image_SimObs + self.SimObs.noise_for_model(model=image_SimObs)
        error_SimObs       = self.SimObs.estimate_noise(image_SimObsnoisy) # NOT variance
        np.random.set_state(rnd_state)
        return image_SimObsnoisy,error_SimObs
        
    def true_image(self):
        """Obtain simulated images without observational effects 
        """
        image_SimTrue     = self.get_lensed_image(Sim=self.SimTrue,
                                                 unconvolved=True)
        return image_SimTrue
        
    
    def sim_multi_band_list(self):
        """Setup Simulation given band specific, its psf and source_model_list 
        """
        image_SimObsnoisy,error_SimObs = self.obs_image()
        kw_data_sim               = self.SimObs.kwargs_data
        kw_data_sim["image_data"] = image_SimObsnoisy
        kw_data_sim["noise_map"]  = error_SimObs
        kw_psf_sim                = self.SimObs.kwargs_psf
        # consider if to add psf error - depends on observations
        if "point_source_supersampling_factor" in kw_psf_sim.keys():
            kw_numerics_sim = {'point_source_supersampling_factor':kw_psf_sim["point_source_supersampling_factor"]} 
        else:
            kw_numerics_sim = {'point_source_supersampling_factor':1}
        image_band      = [kw_data_sim, kw_psf_sim, kw_numerics_sim]
        multi_band_list = [image_band]
        return multi_band_list

def get_xy_source_plane(alpha_map,_radec):
    """Map the x,y grid into the source plane
    (used to fit the light of the source to the image)
    """
    # coords
    RA,DEC      = cod.get_RADEC(_radec)
    alpha_x,alpha_y = alpha_map        
    x_source_plane, y_source_plane = RA-alpha_x,DEC-alpha_y
    # the coords have to be given as flat
    x_source_plane = image2array(x_source_plane)
    y_source_plane = image2array(y_source_plane)
    return x_source_plane,y_source_plane

def _get_lensed_image(alpha_map_fnct,
                     imageNumerics,
                     sourceModel,
                     kwargs_source_list,
                     gallens  = None,
                     deltaPix = None,
                     _radec   = None,  
                     unconvolved=True):
    assert gallens is not None or _radec is not None
    assert gallens is not None or deltaPix is not None
    if _radec is None:
        _radec = gallens._radec

    # We compute it ""exactly"" (it's still by interpolating the alpha map, but handled by lenstornomy)
    coord_out   = imageNumerics.coordinates_evaluate
    alpha_map = alpha_map_fnct(_radec=coord_out)
    x_source_plane,y_source_plane = get_xy_source_plane(_radec=coord_out,alpha_map=alpha_map)
    
   
    # note: following is in flux/arcsec^2 -> has to be converted into flux/pix eventually
    source_light                  = sourceModel.surface_brightness(x_source_plane, y_source_plane, 
                                                                   kwargs_source_list, k=None)
    # the following is to compare the Sim to the "native" resolution of the gallens image
    sim_deltapix = imageNumerics.grid_class.pixel_width
    gal_deltapix = deltaPix
    if gal_deltapix is None:
        gal_deltapix  = to_dimless(gallens.deltaPix)
    if sim_deltapix<gal_deltapix*(1-1e-9):
        raise RuntimeError("Simulated observatory can not have higher resolution than baseline simulation") 
    image_sim = imageNumerics.re_size_convolve(source_light, unconvolved=unconvolved)
    return image_sim

def compute_kw_critical_curve_caustics(alpha_x,
                                    alpha_y,
                                    kappa,
                                    shear,
                                    radec,
                                    min_points = 10,
                                    kw_extents=None,
                                    dir_debug = tmp_dir):
    """ Fit the critical curve and map it to the caustic
    alpha_x alpha map x
    alpha_y alpha map y
    kappa   kappa map
    shear   shear map
    radec   ra and dec map
    min_points: it's not enough that there is 1 point<0, there have to be at least a few
    """

    # note: alpha is computed from the particle (and shear from alpha)
    # thus depends on the particle lens model chosen, while kappa
    # is obtained directly as a density map + cosmological scaling
    print("Computing critical lines...")       

    # Radec would give the number of pixel
    pixel_num   = int(np.sqrt(radec[0].size))
    # coords
    RA,DEC      = cod.get_RADEC(radec)
    ra0,dec0    = RA[0],DEC.T[0]

    eigen_rad_orig = 1 - kappa + shear
    eigen_tan_orig = 1 - kappa - shear

    if not np.any(eigen_rad_orig<0):
        raise RuntimeError("No negative radial eigenvalue - something is off")
    if not np.any(eigen_tan_orig<0):
        raise RuntimeError("No negative tangential eigenvalue - something is off")
    
    # clipping outliers and smoothing with a guassian filter (wrapper try to optimise the smoothing)
    eigen_rad,is_rad_smooth = wrapper_clip_smooth_map(eigen_rad_orig,name="Eigen radial",min_points=min_points)
    eigen_tan,is_tan_smooth = wrapper_clip_smooth_map(eigen_tan_orig,name="Eigen tangetial",
                                                      min_points=min_points)

    iery,ierx = get0_index(eigen_rad,pixel_num)
    iety,ietx = get0_index(eigen_tan,pixel_num)
    
    if len(iery)<min_points:            
        ####DEBUG####
        nm = dir_debug/"eigen_rad.dll"
        with open(nm,"wb") as f:
            dill.dump([eigen_rad_orig,eigen_rad,is_rad_smooth],
                      f)
        print(f"Check {nm}")
        ###############
        dbg_plot = dir_debug/"eigen_rad.png"
        fig,axis = plt.subplots(1,2)
        if kw_extents:
            ext = kw_extents["extent_arcsec"]
        else:
            ext = None
        im0 = axis[0].imshow(np.abs(eigen_rad_orig),
                             extent=ext,origin="lower")
        axis[0].set_title("|Eigen rad|")
        divider = make_axes_locatable(axis[1])
        cax = divider.append_axes('right', size='5%', pad=0.05)
        fig.colorbar(im0, cax=cax, orientation='vertical')
        
        im0 = axis[1].imshow(np.abs(eigen_rad),
                             extent=ext,origin="lower")
        str_smooth=""
        if is_rad_smooth:
            str_smooth = " and smoothed"
        axis[1].set_title("|Eigen rad| (clipped"+str_smooth+")")
        divider = make_axes_locatable(axis[0])
        cax = divider.append_axes('right', size='5%', pad=0.05)
        fig.colorbar(im0, cax=cax, orientation='vertical')
        fig.tight_layout()
        fig.savefig(dbg_plot)
        print(f"Saving {dbg_plot}")
        plt.close(fig)
        raise RuntimeError(f"Radial critical curve not found.\nCheck {dbg_plot}")

    if len(iety)<min_points:
        dbg_plot = dir_debug/"eigen_tan.png"
        if kw_extents:
            ext = kw_extents["extent_arcsec"]
        else:
            ext = None
        fig,axis = plt.subplots(1,2)
        im0 = axis[0].imshow(np.abs(eigen_tan_orig),
                             extent=ext,origin="lower")
        axis[0].set_title("|Eigen tan|")
        divider = make_axes_locatable(axis[1])
        cax = divider.append_axes('right', size='5%', pad=0.05)
        fig.colorbar(im0, cax=cax, orientation='vertical')
        
        im0 = axis[1].imshow(np.abs(eigen_tan),
                             extent=ext,origin="lower")
        axis[1].set_title("|Eigen tan| (clipped and smoothed)")
        divider = make_axes_locatable(axis[0])
        cax = divider.append_axes('right', size='5%', pad=0.05)
        fig.colorbar(im0, cax=cax, orientation='vertical')
        fig.tight_layout()
        fig.savefig(dbg_plot)
        print(f"Saving {dbg_plot}")
        plt.close(fig)
        raise RuntimeError(f"Tangential critical curve not found.\nCheck {dbg_plot}")

    # critical and caustics divided in tangential and radial
    cl_rad_x_noisy,cl_rad_y_noisy   = ra0[ierx],dec0[iery]    
    cl_tan_x_noisy,cl_tan_y_noisy   = ra0[ietx],dec0[iety]
    # fit them with splines  
    cl_rad_x,cl_rad_y = cod.fit_xy_spline(cl_rad_x_noisy,cl_rad_y_noisy)
    cl_tan_x,cl_tan_y = cod.fit_xy_spline(cl_tan_x_noisy,cl_tan_y_noisy)

    # fit alpha in 2D
    # TODO: verify that it is indeed dec0,ra0 and not the other way out ->correct, see TEST
    alpha_x_spline = RectBivariateSpline(dec0,ra0, alpha_x)
    alpha_y_spline = RectBivariateSpline(dec0,ra0, alpha_y)
    """
    cc_rad_x_noisy = cl_rad_x_noisy -alpha_x_spline.ev(cl_rad_x_noisy,cl_rad_y_noisy)
    cc_rad_y_noisy = cl_rad_y_noisy -alpha_y_spline.ev(cl_rad_x_noisy,cl_rad_y_noisy)

    cc_tan_x_noisy = cl_tan_x_noisy -alpha_x_spline.ev(cl_tan_x_noisy,cl_tan_y_noisy)
    cc_tan_y_noisy = cl_tan_y_noisy -alpha_y_spline.ev(cl_tan_x_noisy,cl_tan_y_noisy)
    """

    cc_rad_x = cl_rad_x-alpha_x_spline.ev(cl_rad_y,cl_rad_x)
    cc_rad_y = cl_rad_y-alpha_y_spline.ev(cl_rad_y,cl_rad_x)

    cc_tan_x  = cl_tan_x-alpha_x_spline.ev(cl_tan_y,cl_tan_x)
    cc_tan_y  = cl_tan_y-alpha_y_spline.ev(cl_tan_y,cl_tan_x)

    kw_crit = {"caustics":{"radial":[cc_rad_x,cc_rad_y],
                           "tangential":[cc_tan_x,cc_tan_y]},
               "critical_lines":{"radial":[cl_rad_x,cl_rad_y],
                                 "tangential":[cl_tan_x,cl_tan_y]},
               "rad_smooth":is_rad_smooth,
                "tan_smooth":is_tan_smooth,
              }
    return kw_crit
    
def clip_map(map,sigma2clip=8,verbose=True):
    if verbose:
        print(f"Clipping map")
    sgc = sigma_clip(map,sigma=sigma2clip)
    msk_map = np.invert(sgc.mask)
    return map*msk_map

def clip_smooth_map(map,sigma2clip=8,sigma2smooth=3,verbose=True):
    msked_map = clip_map(map,sigma2clip=sigma2clip,verbose=verbose)
    if verbose:
        print(f"Smoothing map")
    map_smooth = gaussian_filter(msked_map,sigma=sigma2smooth)
    return map_smooth


def wrapper_clip_smooth_map(map,min_points=10,sigma2clip=8,
                            sigma2smooth_min=1,sigma2smooth_max=10,name=None,verbose=False):
    is_smooth = False
    for s2s in np.linspace(sigma2smooth_max,sigma2smooth_min,20):
        map_smooth = clip_smooth_map(map,sigma2clip=sigma2clip,sigma2smooth=s2s,verbose=verbose)
        points = len(np.where(map_smooth<0)[0])
        if points>min_points:
            is_smooth = True
            return map_smooth,is_smooth
    if not is_smooth:            
        warnings.warn(f"{name} could not be smoothed - using un-smoothed map (increase noise)")
    return map_smooth,is_smooth


def get_imageNumerics(Sim,return_sourceModel=False):    
    data_class,psf_class,sourceModel,kwargs_numerics = cod.get_dataclasses(Sim)
    imageNumerics = NumericsSubFrame(pixel_grid=data_class,
                                     psf=psf_class, 
                                     **kwargs_numerics)
    if return_sourceModel:
        return imageNumerics,sourceModel
    return imageNumerics
 
def get0_index(map,pixel_num):
    """
    # have to find when those are ~0
    mintv = np.min(np.abs(eigen_rad))
    Dv    = np.max(np.abs(eigen_rad)) - mintv
    maxtv = mintv + 0.1*Dv
    test_values = np.linspace(mintv,maxtv,20)
    """
    test_values = np.linspace(.1,4)
    ix,iy = [],[] #placeholders 
    # radial
    for tv in test_values:
        if len(ix)/(pixel_num**2) >0.001 :
            break
        else:
            iy,ix = np.where(cod.MAD_mask(np.abs(map),0,tv)) 
    # not the inverted order
    return ix,iy

def _sample_source_pos_within_caustics(lens,caustics="both",_radec=None):
    """
    Sample the source position within the tangential and radial caustics
    Note: we could restrict to within only tang. 
    """
    kw_caustics  = lens.get_kw_critical_curve_caustics(_radec=_radec)
    ra_ct,dec_ct = kw_caustics["caustics"]["tangential"]
    ra_cr,dec_cr = kw_caustics["caustics"]["radial"]
    # We compute the convex hull defined by the tangential caustic
    # sample uniformily from max to min, and accept only if
    # within the convex hull
    # not exact but fairly precise nonetheless
    if kw_caustics["tan_smooth"]:
        hull_tan  = Delaunay(np.array([ra_ct,dec_ct]).T)
        def accept_tan(x0,y0):
            return hull_tan.find_simplex([x0,y0])!=-1
    else:
        r0ct,d0ct = np.mean(ra_ct),np.mean(dec_ct)
        r0st,d0st = np.std(ra_ct),np.std(dec_ct)
        sigt = np.hypot(r0st,d0st)
        def accept_tan(x0,y0):
            # within 1 sigma from the center
            return np.hypot(x0-r0ct,y0-d0ct) < sigt

    
    if kw_caustics["rad_smooth"]:
        hull_rad  = Delaunay(np.array([ra_cr,dec_cr]).T)
        def accept_rad(x0,y0):
            return hull_rad.find_simplex([x_cnd,y_cnd])!=-1
    else:
        r0cr,d0cr = np.mean(ra_cr),np.mean(dec_cr)
        r0sr,d0sr = np.std(ra_cr),np.std(dec_cr)
        sigr = np.hypot(r0sr,d0sr)
        def accept_rad(x0,y0):
            # within 1 sigma from the center
            return np.hypot(x0-r0cr,y0-d0cr) < sigr
    
    x_bounds = np.array([np.min([ra_ct.min(),ra_cr.min()]),
                         np.max([ra_ct.max(),ra_cr.max()]) 
                        ])
    y_bounds = np.array([np.min([dec_ct.min(),dec_cr.min()]),
                         np.max([dec_ct.max(),dec_cr.max()])
                        ])
    
    #x_bounds = np.array([ra_ct.min(),ra_ct.max()])
    #y_bounds = np.array([dec_ct.min(),dec_ct.max()])
    
    ra_source,dec_source = None,None
    for i in range(1000):
        # sample within range
        x_cnd = np.random.uniform(*x_bounds)
        y_cnd = np.random.uniform(*y_bounds)
        
        # accept if inside the hull (if smooth) or 
        # within a sigma of the mean if not smooth
        if caustics =="both":
            if accept_rad(x_cnd,y_cnd) and accept_tan(x_cnd,y_cnd):
                ra_source,dec_source = x_cnd,y_cnd
                break
        elif caustics =="tan":
            if accept_tan(x_cnd,y_cnd):
                ra_source,dec_source = x_cnd,y_cnd
                break
        elif caustics =="rad":
            if accept_rad(x_cnd,y_cnd):
                ra_source,dec_source = x_cnd,y_cnd
                break
        else:
            raise RuntimeError(f"Caustics can be rad, tan or both, not {caustics}")
    if ra_source is None:
        print(x_bounds)
        print(y_bounds)
        dir_debug = lens.pkl_path.parent
        _plot_caustics(kw_caustics,dir_res=dir_debug)
        raise RuntimeError("Failed to sample a source position")
    return ra_source,dec_source

def _sample_source_pos(lens,kw_sampling_source,radec=None):
    sampling_type = kw_sampling_source["sampling_type"]
    if sampling_type == "within_tan_and_rad":
        return _sample_source_pos_within_caustics(lens,caustics="both",radec=radec)
    elif sampling_type == "within_tan":
        return _sample_source_pos_within_caustics(lens,caustics="tan",radec=radec)
    elif sampling_type == "gauss_around_MAD":
        sigma_source_pos = kw_sampling_source["sigma_source_pos"]
        return tuple(np.random.normal([0,0],sigma_source_pos,(2))) # to avoid numerical issue w 0,0
    elif sampling_type == "behind_MAD":
        return 1e-9,1e-9 # to avoid numerical issue w 0,0
    elif sampling_type == "fixed":
        return kw_sampling_source["source_pos"]
    else:
        raise RuntimeError(f"sampling_type can be within_tan_and_rad, within_tan, gauss_around_MAD, behind_MAD or fixed, not {sampling_type}")

def _plot_caustics(kw_caustics,dir_res=tmp_dir):
    plt.close()
    ra_ct,dec_ct = kw_caustics["caustics"]["tangential"]
    ra_cr,dec_cr = kw_caustics["caustics"]["radial"]
    #ra_cr,dec_cr = kw_caustics["caustics"]["radial"]
    plt.scatter(ra_cr,dec_cr,marker=".",label="radial",color="b")
    plt.scatter(ra_ct,dec_ct,marker=".",label="tang.",color="r")
    plt.legend()
    plt.savefig(dir_res/"radec_ct_cr_debug.png")
    plt.close()
    
def interpolate_map(map,coord,coord_out):
    map_flat = image2array(map)
    map_out  = griddata(coord,map_flat,coord_out)
    if len(np.shape(coord_out))==2:
        map_out = array2image(map_out)
    return map_out
"""
# another option, marginally more complex, but faster and marginally more accurate but assumes always a regular grid
from scipy.interpolate import RegularGridInterpolator


_x = array2image(flat_x)[0]
_y = array2image(flat_y)[:,0]
f = RegularGridInterpolator((_y,_x), map, method="linear",
                          bounds_error=False, fill_value=None)  # fill_value=None -> extrapolate
# the following example fit it to the input coords to show that it's indeed 1:1
map_out = f(np.column_stack([flat_y, flat_x])).reshape(map.shape)
#plt.imshow(map - map_out ,cmap="bwr",vmin=-1e-16,vmax=1e-16)
#plt.colorbar()
"""


# add a map coordinate to pixel that can take either kpc or arcsec
# add to Sim, as this is the one we are interested on
def map_coord2pix(data_class,coord1,coord2,arcXkpc):
    print("to test this conversion")
    if type(coord1)==u.quantity.Quantity:
        assert type(arcXkpc)==u.quantity.Quantity
        assert coord1.unit == coord2.unit
        if coord1.unit == u.kpc:
            coord1 = coord1*arcXkpc
            coord2 = coord2*arcXkpc
            coord1 = coord1*arcXkpc
        elif coord1.unit!=u.arcsec:
            raise ValueError(f"Only accepeted units are kpc or arcsec, not {coord1.unit}")
        coord1 = coord1.value
        coord2 = coord2.value    
    return data_class.map_coord2pix(coord1,coord2)
