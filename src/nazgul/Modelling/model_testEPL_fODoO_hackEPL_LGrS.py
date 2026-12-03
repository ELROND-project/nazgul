"""
Simulate an image with SIS and try to model it - leave gamma OD and omega LOS free
-> SUBSTANCIALLY DIFFERENT MODEL: we now run several models with the source moving in the background and passing trough the center of the SIS. We then estimate the tension and relate that to the position of the osurce

-> assume optimistic HST observations 

-> hack2: use native lenstronomy to produce the image and model it, but with optimistic Obs as setup for the observations 
-> 2.1: actually get every ref to nazgul out and only put explicit values
-> move the source -> now move a lot
-> larger gamma LOS values
-> rever to hack 1: still use nazgul, but with analytical alpha map 
-> use a EPL hacked galaxy
"""
import sys,os
import dill
import argparse
import warnings
import numpy as np
from pathlib import Path
from warnings import warn
from python_tools.tools import mkdir
from python_tools.get_res import load_whatever

from nazgul.Modelling.pathfinder import model_res_base

from nazgul.lib_stat import tension_multidim
from nazgul.MountDoom.cracks_of_doom import kwargs_source_default
from python_tools.tools_WOI import workin_on_it, set_workin_on_it, is_someone_workin_on_it

# this is the only one we should be fine loading -> long to load and not used
#from nazgul.Modelling.lib_models  import plot_model_plot
mask_center = True
gauss_tE_prior = True
overwrite_results = True
check_if_workin_on_it = True

res_dir_base      = model_res_base/"testEPL_fODoO_hackEPL_LGrS/"
mkdir(res_dir_base)

description_model = "Try to model a single SIS w LOS, and model the lens with EPL +LOS minimal (with free gamma OD and omega LOS), and an elliptical sersic source - now with fixed lens pos - and Optimistic Observation (def. lnstr. HST band) - hacked II: use lenstronomy to produce the image, not nazgul - now without any ref. to nazgul. Now w. Larger Gamma LOS values - Now with a 'running source' in the background, to estimate the tension w. gamma_LOS >> revert to 'hack1' method, passing an analtical alpha map to the nazgul gal. Now use a EPL alpha map "


kw_add_lenses = [{'kappa_od': 0, 'kappa_os': 0, 'kappa_ds': 0,
              'omega_od': 0, 'omega_os': 0, 'omega_ds': 0,
              'gamma1_od':  0.01, 'gamma2_od': 0.02,
              'gamma1_os':  0.0, 'gamma2_os': 0.01,
              'gamma1_ds':  0.04, 'gamma2_ds': -0.01}]

kw_gamma_los_true = {"gamma1_los": kw_add_lenses[0]["gamma1_od"] +kw_add_lenses[0]["gamma1_os"] - kw_add_lenses[0]["gamma1_ds"]    ,
                     "gamma2_los": kw_add_lenses[0]["gamma2_od"] +kw_add_lenses[0]["gamma2_os"] - kw_add_lenses[0]["gamma2_ds"]}


kw_los_gal = {"lens_model_list": ["LOS"],
            "kwargs_lens": kw_add_lenses}

from nazgul.MountDoom.lib_LensFuel import LensFuel
from nazgul.MountDoom.lens_system import LensSystem
from nazgul.ObsData.band import band_obs_optimistic

lensfuel_los_gal_optimistic_band_largeLOS = LensFuel("LOSGal_optimisticObs_largeLOS",
                                            band_obs = band_obs_optimistic,
                                            kwargs_add_lenses=kw_los_gal)


from nazgul.Modelling.lib_testSIS_hack1 import Hack_Gallens_EPL
from nazgul.Modelling.model_testSIS_fODoO_mvS_LS import tE_in,n_smpl,source_model_list


pos_x_source_ratio_tE = np.linspace(0,0.3,30)
pos_x_source = pos_x_source_ratio_tE * tE_in



def get_kwargs_params(lens):
    # this is 1:1 with model_REF, just made to match the code

    kw_prms_lens_init = [{'theta_E': 1.7,
        'center_x': 0.0,
        'center_y': 0.0,
        'e1':0.0,
        'e2':0.0,
        'gamma':2.0},
       {'gamma1_los': 0,
        'gamma2_los': 0,
        'gamma1_od': 0.0,
        'gamma2_od': 0.0,
        'omega_los': 0.0}]
    kw_prms_lens_sigma = [{'theta_E': 0.3, 'center_x': 0.1, 'center_y': 0.1,'gamma':.1,'e1':0.1,'e2':0.1},
       {'gamma1_los': 0.1,
        'gamma2_los': 0.1,
        'gamma1_od': 0.1,
        'gamma2_od': 0.1,
        'omega_los': 0.0005}]
    kw_prms_lens_fix = [{}, {'kappa_od': 0.0, 'kappa_los': 0.0, 'omega_od': 0.0}]
    kw_prms_lens_min = [{'theta_E': 0.0, 'center_x': -10.0, 'center_y': -10.0,'gamma':1,'e1':-.5,'e2':-0.5},
       {'gamma1_los': -0.5,
        'gamma2_los': -0.5,
        'gamma1_od': -0.5,
        'gamma2_od': -0.5,
        'omega_los': -0.002}]
    
    kw_prms_lens_max = [{'theta_E': np.float64(4.379109991947686),
        'center_x': 10.0,
        'center_y': 10.0,
        'e1':+0.5,
        'e2':+0.5,
        'gamma':3},
       {'gamma1_los': 0.5,
        'gamma2_los': 0.5,
        'gamma1_od': 0.5,
        'gamma2_od': 0.5,
        'omega_los': 0.002}]
    
    kw_params_lens = kw_prms_lens_init,kw_prms_lens_sigma,kw_prms_lens_fix,kw_prms_lens_min,kw_prms_lens_max
    # same kw_params for the source
    from nazgul.Modelling.model_testSIS_fODoO_mvS_LS import get_kwargs_params
    kw_params_source = get_kwargs_params(lens)["source_model"]
    kwargs_params = {'lens_model': kw_params_lens,
                    'source_model': kw_params_source}
    return kwargs_params


kw_model_EPL = {"lens_model_list":["EPL","LOS_MINIMAL"],
            "source_model_list":source_model_list,
            "get_kwargs_params":get_kwargs_params}




if __name__=="__main__":
    print("STARTING MAIN")

    from nazgul.Modelling.lib_models import setup_lens,model_lens,get_res_dir,n_it_std,n_burn_std,n_run_std,n_part_std


    parser = argparse.ArgumentParser(prog=sys.argv[0],description=description_model)
    parser.add_argument('-rt','--run_type',type=int,dest="run_type",default=0,help= f"""Type of run:
        0 = standard, PSO_it = {n_it_std} PSO_prt = {n_part_std} MCMCb = {n_burn_std} MCMCr = {n_run_std}  
        1 = test run  PSO_it = 3      PSO_prt = 3      MCMCb = 1     MCMCr = 2 
        2 = test run (longer)  PSO_it = 100      PSO_prt = 20      MCMCb = 100     MCMCr = 200 
        (PSO_it: PSO iterations, PSO_prt: PSO particles, MCMCr: MCMC run steps, MCMCb: MCMC burn in steps)\n""")
    
    args     = parser.parse_args()
    run_type = args.run_type
    simsuite = "ANL_TEST"
    sim      = "EPL"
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
        raise ValueError("not really working")
    else:
        raise ValueError(f"run_type must be 0,1 or 2, not {run_type}")
    res_dir = get_res_dir(res_dir_base,simsuite,sim,
                          subsim=subsim,run_type=run_type)

    result_tension = []

    for i,pos_x_source_i in enumerate(pos_x_source):
        print(i)
        lens_sys = Hack_Gallens_EPL()
        lens2model = LensSystem.from_GalLens(lens_sys,lensFuel=lensfuel_los_gal_optimistic_band_largeLOS)
        # the SIS has no radial CC, so the sampling of the source pos fails
        # we can trick it by defining it a priori
        # can't be 0,0 exactly as it would trigger an error :
        kwargs_source_pos = {"center_x":pos_x_source_i,
                             "center_y":1e-9} 
        lens2model.kwargs_source = kwargs_source_default|kwargs_source_pos
        
        print("We ignore the kwargs_truth in order to avoid issues when re-defining the lens_system")
        
        lens2model._ignore_truth = True #flag to avoid issue with 
        lens2model.setup(reload=False)
        lens = setup_lens(lens=lens2model,
                          res_dir=res_dir,
                          check_if_workin_on_it=False,
                          overwrite=overwrite_results)  

        # check if workin on it done by hand
        #############
        model_res_dir_run_i = f"{res_dir}/snap_0_hack_galaxy/runs_{i}/"
        # create subdir where to store the runs
        mkdir(model_res_dir_run_i)
        lens.model_res_dir = model_res_dir_run_i

        # verify that no-one is working on it
        if check_if_workin_on_it:
            if is_someone_workin_on_it(model_res_dir_run_i):
                warnings.warn(f"This lens, {lens.name} is being worked on, skipping - if not, delete the WOI.dll file:\n{model_res_dir_run_i}/WOI.dll") 
                continue       
        set_workin_on_it(model_res_dir_run_i,wrk = workin_on_it)
    
        #############

        # Model
        ######
        model_lens(lens,kw_model_EPL,
                   n_it   = n_it,
                   n_part = n_part,
                   n_burn = n_burn,
                   n_run  = n_run,
                   mask_center=mask_center,              
                   gauss_tE_prior=gauss_tE_prior)
    print("Success")
"""
        
        # impractical but oh well
        emcee_path = f'{lens.model_res_dir}/emcee_chain.dll'
        emcee = load_whatever(emcee_path)
        
        sampler_type, mc_sample, param_mcmc, mc_logL   = emcee

        indexes_gLOS = param_mcmc.index("gamma1_los_lens1"),param_mcmc.index("gamma2_los_lens1")
        distr_gLOS  =  np.asarray(mc_sample)[:,indexes_gLOS].T
        true_value_list_gLOS = [kw_gamma_los_true["gamma1_los"],kw_gamma_los_true["gamma2_los"]]
        gamma_los_tension = tension_multidim(distr_gLOS,true_value_list_gLOS)
        print("Tension :",gamma_los_tension)
        result_tension.append([i,pos_x_source_i,gamma_los_tension])


        
    nm_results_tension = f'{Path(model_res_dir_run_i).parent}/result_tension.dll'
    with open(nm_results_tension,"wb") as f:
        dill.dump(result_tension,f)
    print(f"Saved {nm_results_tension}")
"""