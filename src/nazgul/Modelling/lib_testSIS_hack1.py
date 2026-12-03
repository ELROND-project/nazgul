from copy import deepcopy
from nazgul.configurations import nazgul_path
from pathlib import Path
from python_tools.tools import mkdir,to_dimless
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.Util.util import array2image,image2array,make_grid

from nazgul.Modelling.model_testSIS import n_smpl,tE_in,z_lens, create_SIS_gallens

from nazgul.MountDoom.cracks_of_doom import get_RADEC
from nazgul.Modelling.model_testSIS import tE_in

z_source_fix = 1.2
kw_prior_z_source_fixed = {"fixed_z_source":z_source_fix,"z_source_max":10} # should be given st it doesn't matter 

n_smpl_SIS = n_smpl
gallens = create_SIS_gallens(tE_in=tE_in,n_smpl=n_smpl_SIS,reload=True,
                             kw_prior_z_source=kw_prior_z_source_fixed)
gallens.unpack()

cosmo = gallens.cosmo
z_lens= gallens.z_lens
z_source = gallens.z_source
pixel_num = gallens.pixel_num
deltaPix = gallens.deltaPix
radius = gallens.radius
thetaE  = gallens.thetaE
arcXkpc = gallens.arcXkpc
z_source_min = gallens.z_source_min
z_source_max = gallens.z_source_max
pixel_num_padd = gallens.pixel_num_padd
kw_extents_padd = gallens.kw_extents_padd
kw_extents = gallens.kw_extents
_radec_padd = gallens._radec_padd
pad_pix = gallens.pad_pix #int((pixel_num_padd-pixel_num)/2.)

# this is the one w/o LOS
kw_lens_true_noLOS = [{'theta_E':     tE_in, 
                         'center_x':    0.0, 
                         'center_y':    0.0}]
class Hack_Gal():
    gal_dir = nazgul_path/"RingBearer/Hack/Gal/"
    mkdir(gal_dir)
    simsuite = "ANL_TEST"
    sim = "SIS"
    snap = "0"
    name = "HackGalSIS"

class Hack_Gal_EPL():
    gal_dir = nazgul_path/"RingBearer/Hack/Gal_EPL/"
    mkdir(gal_dir)
    simsuite = "ANL_TEST"
    sim = "EPL"
    snap = "0"
    name = "HackGalEPL"
    gamma = 1.9
    e1    = 0.1
    e2    = -0.2


class Hack_Gallens_from_gallens():
    Gal = Hack_Gal()
    def __init__(self,gallens):
        self.cosmo = gallens.cosmo
        self.deltaPix = gallens.deltaPix
        self.arcXkpc = gallens.arcXkpc
        self.pixel_num = gallens.pixel_num
        self.radius  =  gallens.radius
        self.thetaE  = gallens.thetaE
        self.name = "hack_galaxy"
        self.proj_index = 0
        self.z_lens = gallens.z_lens
        self.z_source = gallens.z_source
        self.z_source_min = gallens.z_source_min
        self.z_source_max = gallens.z_source_max
        self.kw_extents = gallens.kw_extents
        
        self.pad_pix = gallens.pad_pix
        self.pixel_num_padd = gallens.pixel_num_padd
        self.kw_extents_padd = gallens.kw_extents_padd

        self._kw_lens_true = kw_lens_true_noLOS
        self._lenslist = ["SIS"]
        self._lensModel = LensModel(self._lenslist)

        self.alpha_map_padd = self._alpha_map(self._radec_padd)
        self.kappa_map_padd = self._kappa_map(self._radec_padd)
        self.psi_map_padd = self._psi_map(self._radec_padd)
        self.hessian_map_padd = self._hessian(self._radec_padd)

        self.savedir = self.Gal.gal_dir.parent/"Sub"
        mkdir(self.savedir)
        self.pkl_path = self.savedir/"Sub_HackGal.pkl"
    @property
    def _radec(self):
        ra, dec = self._radec_padd
        crop = lambda a: image2array(self._crop_padd(array2image(a)))
        return crop(ra), crop(dec)
        
    @property
    def _radec_padd(self):
        return make_grid(self.pixel_num_padd,to_dimless(self.deltaPix))

    def _identity(self):
        return ("hack")
    def setup(self):
        return None
    def _needs_setup(self):
        return False
    def unpack(self):
        return None
    def run(self):
        return None
    def _alpha_map(self,_radec):
        flat_ra, flat_dec = _radec
        _alpha_x,_alpha_y = self._lensModel.alpha(x=flat_ra,y=flat_dec,kwargs=self._kw_lens_true)
        alpha_x,alpha_y = array2image(_alpha_x),array2image(_alpha_y)
        return alpha_x,alpha_y  
        
    def _kappa_map(self,_radec):
        flat_ra, flat_dec = _radec
        _kappa = self._lensModel.kappa(x=flat_ra,y=flat_dec,kwargs=self._kw_lens_true)
        kappa = array2image(_kappa)
        return kappa
        
    def _psi_map(self,_radec):
        flat_ra, flat_dec = _radec
        _psi = self._lensModel.potential(x=flat_ra,y=flat_dec,kwargs=self._kw_lens_true)
        psi = array2image(_psi)
        return psi
    def _hessian(self,_radec):
        flat_ra, flat_dec = _radec
        _fxx,_fxy,_fyx,_fyy = self._lensModel.hessian(x=flat_ra,y=flat_dec,kwargs=self._kw_lens_true)
        fxx,fxy,fyx,fyy = array2image(_fxx),array2image(_fxy),array2image(_fyx),array2image(_fyy)
        return fxx,fxy,fyx,fyy  

    def get_RADEC(self):
        return get_RADEC(self._radec)
    def get_RADEC_padd(self):
        return get_RADEC(self._radec_padd)
        
    def _crop_padd(self, m):
        if isinstance(m, (tuple, list)):
            return type(m)(self._crop_padd(x) for x in m)
        n = self.pad_pix
        return m[n:m.shape[0] - n, n:m.shape[1] - n] # n=0 safe (m[0:-0] would be empty)
 
    @property
    def alpha_map(self):
        return self._crop_padd(self.alpha_map_padd)
    @property
    def kappa_map(self):
        return self._crop_padd(self.kappa_map_padd)
    @property
    def psi_map(self):
        return self._crop_padd(self.psi_map_padd)
    @property
    def hessian_map(self):
        return self._crop_padd(self.hessian_map_padd)


class Hack_Gallens(Hack_Gallens_from_gallens):
    def __init__(self):
        super().__init__(gallens=gallens)
        

class Hack_Gallens_EPL(Hack_Gallens):
    def __init__(self):
        super().__init__()
        Gal = Hack_Gal_EPL()

        _kw_lens_true_EPL = deepcopy(kw_lens_true_noLOS)
        _kw_lens_true_EPL[0]["gamma"] = Gal.gamma
        _kw_lens_true_EPL[0]["e1"] = Gal.e1
        _kw_lens_true_EPL[0]["e2"] = Gal.e2
        self._kw_lens_true = _kw_lens_true_EPL
        self._lenslist = ["EPL"]
        self._lensModel = LensModel(self._lenslist)
        # must rerun this
        self.alpha_map_padd = self._alpha_map(self._radec_padd)
        self.kappa_map_padd = self._kappa_map(self._radec_padd)
        self.psi_map_padd = self._psi_map(self._radec_padd)
        self.hessian_map_padd = self._hessian(self._radec_padd)
        # must rerun the property maps
        self.alpha_map
        self.kappa_map
        self.psi_map
        self.hessian_map

class Hack_Gallens_NewPix(Hack_Gallens):
    def __init__(self,new_pixel_num):
        super().__init__()
        # new pixel num
        self.pixel_num = new_pixel_num
        self.pixel_num_padd = new_pixel_num + 2*self.pad_pix

        # update the resolution
        old_pixelnum = gallens.pixel_num
        self.deltaPix = gallens.deltaPix*old_pixelnum/self.pixel_num

        
        # must rerun this
        self.alpha_map_padd = self._alpha_map(self._radec_padd)
        self.kappa_map_padd = self._kappa_map(self._radec_padd)
        self.psi_map_padd = self._psi_map(self._radec_padd)
        self.hessian_map_padd = self._hessian(self._radec_padd)
        # must rerun the property maps
        self.alpha_map
        self.kappa_map
        self.psi_map
        self.hessian_map