from copy import deepcopy
from nazgul.Modelling.lib_test import n_smpl,z_lens,tE_in
gamma_epl_in = 1.9
e1_in = .1
e2_in = -.2
kw_EPL_true ={"theta_E":tE_in,
              "e1":e1_in,
              "e2":e2_in,
              "gamma":gamma_epl_in,
             'center_x':0,
             'center_y':0}

kw_part_gal_epl = {"n_smpl":n_smpl,
                  "z_lens":z_lens}| deepcopy(kw_EPL_true)

reload_EPL = True

from nazgul.Translator.translator import PartGal
from nazgul.MountDoom.generate_gal_lens import GalLens
from nazgul.particle_lenses import default_kwlens_part_ASTA
from nazgul.MountDoom.cracks_of_doom import kw_prior_z_source_stnd


def create_EPL_gallens(n_smpl=n_smpl,
                       kw_part_gal_epl=kw_part_gal_epl,
                       kwlens_part_AS=default_kwlens_part_ASTA,
                       kw_prior_z_source=kw_prior_z_source_stnd,
                       reload=reload_EPL):
    if "center_x" in kw_part_gal_epl.keys():
        kw_part_gal_epl.pop("center_x")
    if "center_y" in kw_part_gal_epl.keys():
        kw_part_gal_epl.pop("center_y")
    
    EPLGal = PartGal(kw_part_gal_epl,
                     sim="EPL",simsuite="ANL_TEST") 
    
    EPLGal.run(reload=reload) 
    EPLGal.store_gal()
    lensgal = GalLens(EPLGal,0,
                      kwlens_part=kwlens_part_AS,
                      kw_prior_z_source=kw_prior_z_source)
    lensgal.run(read_prev=reload)
    lensgal.store()
    return lensgal



def get_kwargs_params(*args,**kwargs):
    kw_prms_lens_init = [{'theta_E': 1.7,
                          'gamma':2,
                          'e1':0,
                          'e2':0,
        'center_x': 0.0,
        'center_y': 0.0},
       {'gamma1_los': 0,
        'gamma2_los': 0,
        'gamma1_od': 0.0,
        'gamma2_od': 0.0,
        'omega_los': 0.0}]
    kw_prms_lens_sigma = [{'theta_E': 0.3, 
                           'gamma':0.3,
                          'e1':0.3,
                          'e2':0.3,
                           'center_x': 0.1, 'center_y': 0.1},
       {'gamma1_los': 0.1,
        'gamma2_los': 0.1,
        'gamma1_od': 0.1,
        'gamma2_od': 0.1,
        'omega_los': 0.0005}]
    kw_prms_lens_fix = [{}, {'kappa_od': 0.0, 'kappa_los': 0.0, 'omega_od': 0.0}]
    kw_prms_lens_min = [{'theta_E': 0.0, 
                         'gamma':1.,
                          'e1':-.5,
                          'e2':-.5,
                         'center_x': -10.0, 'center_y': -10.0},
       {'gamma1_los': -0.5,
        'gamma2_los': -0.5,
        'gamma1_od': -0.5,
        'gamma2_od': -0.5,
        'omega_los': -0.002}]
    
    kw_prms_lens_max = [{'theta_E': 5,
                          'gamma':2.9,
                          'e1':+.5,
                          'e2':+.5,

        'center_x': 10.0,
        'center_y': 10.0},
       {'gamma1_los': 0.5,
        'gamma2_los': 0.5,
        'gamma1_od': 0.5,
        'gamma2_od': 0.5,
        'omega_los': 0.002}]
    
    kw_params_lens = kw_prms_lens_init,kw_prms_lens_sigma,kw_prms_lens_fix,kw_prms_lens_min,kw_prms_lens_max

    from nazgul.Modelling.lib_test import get_kwargs_params

    kw_params_source = get_kwargs_params()["source_model"]
    kwargs_params = {'lens_model': kw_params_lens,
                    'source_model': kw_params_source}
    return kwargs_params

lens_model_list   = ['EPL','LOS_MINIMAL']
source_model_list = ["SERSIC_ELLIPSE"]

# Hacks:
from nazgul.configurations import nazgul_path
from python_tools.tools import mkdir,to_dimless
from lenstronomy.LensModel.lens_model import LensModel
class Hack_Gal_EPL():
    gal_dir = nazgul_path/"RingBearer/Hack/Gal_EPL/"
    mkdir(gal_dir)
    simsuite = "ANL_TEST"
    sim = "EPL"
    snap = "0"
    name = "HackGalEPL"
    kw_EPL_true = kw_EPL_true

from nazgul.Modelling.lib_testSIS_hack1 import Hack_Gallens_from_gallens

class Hack_Gallens_EPL_from_gallens(Hack_Gallens_from_gallens):
    def __init__(self,gallens):
        super().__init__(gallens)
        Gal = Hack_Gal_EPL()
        
        self._kw_lens_true = [Gal.kw_EPL_true]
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
