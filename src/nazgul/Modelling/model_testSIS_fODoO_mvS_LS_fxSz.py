"""
Simulate an image with SIS and try to model it - leave gamma OD and omega LOS free

-> assume optimistic HST observations
-> now introduce a new source pos and fixed, large LOS values 

Aim: 
! equivalent to model_testSIS_fODoO_hack2_1_mvS_LargerGamma but in nazgul !
henceforth
model_REF = model_testSIS_fODoO_hack2_1_mvS_LargerGamma
-> fix redshift source
"""
import sys
import argparse
import numpy as np

from python_tools.tools import mkdir

from nazgul.MountDoom.lens_system import LensSystem
from nazgul.Modelling.pathfinder import model_res_base

# LOS simulated as dependent on gal name (not z)

from nazgul.MountDoom.generate_gal_lens import GalLens
from nazgul.MountDoom.cracks_of_doom import kwargs_source_default

z_source_fix = 1.2
kw_prior_z_source_fixed = {"fixed_z_source":z_source_fix,"z_source_max":1000} # should be given st it doesn't matter 

reload_SIS = True
mask_center = True
gauss_tE_prior = True
overwrite_results = True
check_if_workin_on_it = False

res_dir_base      = model_res_base/"testSIS_fODoO_mvS_LS_fxSz/"
mkdir(res_dir_base)

description_model = "Try to model a single SIS w LOS, and model the lens with EPL +LOS minimal (with free gamma OD and omega LOS), and an elliptical sersic source - now with fixed lens pos - and Optimistic Observation (def. lnstr. HST band) - now with a moved source and a larger LOS -fixed source redshift"

from nazgul.ObsData.band import band_obs_optimistic
from nazgul.MountDoom.lib_LensFuel import LensFuel

kw_los_gal = {"lens_model_list": ["LOS"],
            "kwargs_lens": [{'kappa_od': 0, 'kappa_os': 0, 'kappa_ds': 0,
                      'omega_od': 0, 'omega_os': 0, 'omega_ds': 0,
                      'gamma1_od':  0.01, 'gamma2_od': 0.02,
                      'gamma1_os':  0.0, 'gamma2_os': 0.01,
                      'gamma1_ds':  0.04, 'gamma2_ds': -0.01}] }


lensfuel_los_gal_optimistic_band_largeLOS = LensFuel("LOSGal_optimisticObs_largeLOS",
                                            band_obs = band_obs_optimistic,
                                            kwargs_add_lenses=kw_los_gal)
# handle for external programs
lensfuel = lensfuel_los_gal_optimistic_band_largeLOS

from nazgul.Modelling.model_testSIS import create_SIS_gallens,n_smpl,tE_in,z_lens

lens_model_list   = ['SIS','LOS_MINIMAL']
source_model_list = ["SERSIC_ELLIPSE"]

def get_kwargs_params(lens):
    # this is 1:1 with model_REF, just made to match the code
    kw_prms_lens_init = [{'theta_E': 1.7,
        'center_x': 0.0,
        'center_y': 0.0},
       {'gamma1_los': 0,
        'gamma2_los': 0,
        'gamma1_od': 0.0,
        'gamma2_od': 0.0,
        'omega_los': 0.0}]
    kw_prms_lens_sigma = [{'theta_E': 0.3, 'center_x': 0.1, 'center_y': 0.1},
       {'gamma1_los': 0.1,
        'gamma2_los': 0.1,
        'gamma1_od': 0.1,
        'gamma2_od': 0.1,
        'omega_los': 0.0005}]
    kw_prms_lens_fix = [{}, {'kappa_od': 0.0, 'kappa_los': 0.0, 'omega_od': 0.0}]
    kw_prms_lens_min = [{'theta_E': 0.0, 'center_x': -10.0, 'center_y': -10.0},
       {'gamma1_los': -0.5,
        'gamma2_los': -0.5,
        'gamma1_od': -0.5,
        'gamma2_od': -0.5,
        'omega_los': -0.002}]
    
    kw_prms_lens_max = [{'theta_E': np.float64(4.379109991947686),
        'center_x': 10.0,
        'center_y': 10.0},
       {'gamma1_los': 0.5,
        'gamma2_los': 0.5,
        'gamma1_od': 0.5,
        'gamma2_od': 0.5,
        'omega_los': 0.002}]
    
    kw_params_lens = kw_prms_lens_init,kw_prms_lens_sigma,kw_prms_lens_fix,kw_prms_lens_min,kw_prms_lens_max
    
    kw_prms_source_init =  [{'R_sersic': 0.03,
                            'n_sersic': 1.0,
                            'e1': 0.0,
                            'e2': 0.0,
                            'center_x': 0.0,
                            'center_y': 0.2}]
    kw_prms_source_sigma=   [{'R_sersic': 0.1,
                            'n_sersic': 0.5,
                            'e1': 0.2,
                            'e2': 0.2,
                            'center_x': 0.1,
                            'center_y': 0.1}]
    kw_prms_source_fix =  [{}]
    kw_prms_source_min =   [{'R_sersic': 0.001,
                            'e1': -0.5,
                            'e2': -0.5,
                            'n_sersic': 0.5,
                            'center_x': -10,
                            'center_y': -10}]
    kw_prms_source_max= [{'R_sersic': 10,
                        'e1': 0.5,
                        'e2': 0.5,
                        'n_sersic': 5.0,
                        'center_x': 10,
                        'center_y': 10}]
    
    kw_params_source = kw_prms_source_init,kw_prms_source_sigma,kw_prms_source_fix,kw_prms_source_min,kw_prms_source_max
    kwargs_params = {'lens_model': kw_params_lens,
                    'source_model': kw_params_source}
    return kwargs_params

kw_model = {"lens_model_list":lens_model_list,
            "source_model_list":source_model_list,
            "get_kwargs_params":get_kwargs_params}

if __name__=="__main__":
    from nazgul.Modelling.lib_models import setup_lens,get_res_dir,model_lens,n_it_std,n_burn_std,n_run_std,n_part_std

    parser = argparse.ArgumentParser(prog=sys.argv[0],description=description_model)
    parser.add_argument('-rt','--run_type',type=int,dest="run_type",default=0,help= f"""Type of run:
        0 = standard, PSO_it = {n_it_std} PSO_prt = {n_part_std} MCMCb = {n_burn_std} MCMCr = {n_run_std}  
        1 = test run  PSO_it = 3      PSO_prt = 3      MCMCb = 1     MCMCr = 2 
        2 = test run (longer)  PSO_it = 100      PSO_prt = 20      MCMCb = 100     MCMCr = 200 
        (PSO_it: PSO iterations, PSO_prt: PSO particles, MCMCr: MCMC run steps, MCMCb: MCMC burn in steps)\n""")
    
    args     = parser.parse_args()
    run_type = args.run_type
    simsuite = "ANL_TEST"
    sim      = "SIS"
    subsim   = None
    
    if run_type==0:
        n_it   = n_it_std
        n_part = n_part_std
        n_burn = n_burn_std
        n_run  = n_run_std
        n_smpl_SIS = n_smpl
    elif run_type == 1:
        n_it   = 3
        n_part = 3
        n_burn = 1
        n_run  = 2
        n_smpl_SIS = int(1e3)
        check_if_workin_on_it= False
    elif run_type==2:
        n_it   = 100
        n_part = 20
        n_burn = 100
        n_run  = 200
        check_if_workin_on_it = False
    else:
        raise ValueError(f"run_type must be 0,1 or 2, not {run_type}")
    
    res_dir = get_res_dir(res_dir_base,simsuite,sim,
                          subsim=subsim,run_type=run_type)
    
    lens_sys = create_SIS_gallens(n_smpl=n_smpl_SIS,reload=reload_SIS,kw_prior_z_source=kw_prior_z_source_fixed)
    lens_sys.unpack()
    lens2model = LensSystem.from_GalLens(lens_sys,lensFuel=lensfuel_los_gal_optimistic_band_largeLOS)
    # the SIS has no radial CC, so the sampling of the source pos fails
    # we can trick it by defining it a priori
    kwargs_source_pos = {"center_x":0.2, # move source pos
                         "center_y":0}
    lens2model.kwargs_source = kwargs_source_default|kwargs_source_pos
    lens2model.setup(reload=False)
    
    lens = setup_lens(lens=lens2model,
                      res_dir=res_dir,
                      check_if_workin_on_it=check_if_workin_on_it,
                      overwrite=overwrite_results)           
    
    model_lens(lens,kw_model,
               n_it   = n_it,
               n_part = n_part,
               n_burn = n_burn,
               n_run  = n_run,
               mask_center=mask_center,              
               gauss_tE_prior=gauss_tE_prior)
