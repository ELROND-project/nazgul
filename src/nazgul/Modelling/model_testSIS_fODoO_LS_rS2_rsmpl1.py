"""
Simulate an image with SIS and try to model it - leave gamma OD and omega LOS free

-> assume optimistic HST observations
-> now introduce a new source pos and fixed, large LOS values 

-> running source, equivalent to model_testSIS_fODoO_hack21_LG_runningSource
-> using kw_model used in model_testSIS_fODoO_mvS_LS, as that was kind of working -> it should change very little and not affect it
-> change value of gamma los to see how that changes the bias (additional or multiplicative?)
-> resample each time
    -> the prev. method was moving once! the source at each it., here we consider for each that for each sampling we move it 30 times 
"""
import sys,os
import argparse
import numpy as np
from pathlib import Path
from warnings import warn

from python_tools.tools import mkdir
from python_tools.get_res import load_whatever

from nazgul.MountDoom.lens_system import LensSystem
from nazgul.Modelling.pathfinder import model_res_base
from nazgul.particle_lenses import default_kwlens_part_ASTA

# LOS simulated as dependent on gal name (not z)
from nazgul.lib_stat import tension_multidim
from nazgul.Translator.translator import PartGal
from nazgul.MountDoom.generate_gal_lens import GalLens
from nazgul.MountDoom.cracks_of_doom import kwargs_source_default

n_resample = 30

reload_SIS = True
mask_center = True
gauss_tE_prior = True
overwrite_results = False
check_if_workin_on_it = True

res_dir_base      = model_res_base/"testSIS_fODoO_LS_rS2_rsmpl1/"
mkdir(res_dir_base)

description_model = "Try to model a single SIS w LOS, and model the lens with EPL +LOS minimal (with free gamma OD and omega LOS), and an elliptical sersic source - now with fixed lens pos - and Optimistic Observation (def. lnstr. HST band) - now with a moved source and a larger LOS - 'running source' method, see model_testSIS_fODoO_hack21_LG_runningSource - slight change to kw_model - use different LOS values, and resample each time the SIS"

from nazgul.ObsData.band import band_obs_optimistic
from nazgul.MountDoom.lib_LensFuel import LensFuel

kw_los_gal_invert = {"lens_model_list": ["LOS"],
            "kwargs_lens": [{'kappa_od': 0, 'kappa_os': 0, 'kappa_ds': 0,
                      'omega_od': 0, 'omega_os': 0, 'omega_ds': 0,
                      'gamma1_od':  -0.01, 'gamma2_od': -0.02,
                      'gamma1_os':  -0.0, 'gamma2_os': -0.01,
                      'gamma1_ds':  -0.04, 'gamma2_ds': +0.01}] }

kw_gamma_los_true = {"gamma1_los": kw_los_gal_invert["kwargs_lens"][0]["gamma1_od"] +kw_los_gal_invert["kwargs_lens"][0]["gamma1_os"] - kw_los_gal_invert["kwargs_lens"][0]["gamma1_ds"]    ,
                     "gamma2_los": kw_los_gal_invert["kwargs_lens"][0]["gamma2_od"] +kw_los_gal_invert["kwargs_lens"][0]["gamma2_os"] - kw_los_gal_invert["kwargs_lens"][0]["gamma2_ds"]}


lensfuel_los_gal_optimistic_band_largeLOS = LensFuel("LOSGal_optimisticObs_largeLOS2",
                                            band_obs = band_obs_optimistic,
                                            kwargs_add_lenses=kw_los_gal_invert)

from nazgul.Modelling.model_testSIS import n_smpl,tE_in
from nazgul.Modelling.model_testSIS_fODoO_mvS_LS import kw_model

z_source = 1.2
z_lens   = 0.2
def create_SIS_gallens_rsmpl(rnd_seed,
                         n_smpl=n_smpl,
                        kwlens_part_AS=default_kwlens_part_ASTA,
                       tE_in=tE_in,
                       z_lens=z_lens,
                       z_source=z_source,
                       reload=reload_SIS):
    SISGal = PartGal({"n_smpl":n_smpl,
                      "theta_E":tE_in,
                      "z_lens":z_lens,
                      'z_source':z_source,
                      'rnd_seed':rnd_seed},
                     sim="SIS",simsuite="ANL_TEST") 
    
    SISGal.run(reload=reload) 
    SISGal.store_gal()
    lensgal = GalLens(SISGal,0,
                      kwlens_part=kwlens_part_AS,
                      kw_prior_z_source={"fixed_z_source":z_source,"z_source_max":10})
    lensgal.run(read_prev=reload)
    lensgal.store()
    return lensgal



pos_x_source_ratio_tE = np.linspace(0,0.3,30)
pos_x_source = pos_x_source_ratio_tE * tE_in

if __name__=="__main__":
    print("STARTING MAIN")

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

    for j in range(n_resample):
        print("resampling ",j)         
        lens_sys = create_SIS_gallens_rsmpl(rnd_seed=j,n_smpl=n_smpl_SIS,reload=reload_SIS)
        lens_sys.unpack()
        lens2model = LensSystem.from_GalLens(lens_sys,lensFuel=lensfuel_los_gal_optimistic_band_largeLOS)
        for i,pos_x_source_i in enumerate(pos_x_source):
            print("pos source ",i)         

            # the SIS has no radial CC, so the sampling of the source pos fails
            # we can trick it by defining it a priori
            # can't be 0,0 exactly as it would trigger an error :
            kwargs_source_pos = {"center_x":pos_x_source_i,
                                 "center_y":1e-9} 
            lens2model.kwargs_source = kwargs_source_default|kwargs_source_pos

            warn("VERY CASE SPECIFIC SOLUTION - BE CAREFUL!")
            print("we delete the kwargs_truth in order to avoid issues when re-defining the lens_system")
            os.remove(lens2model.path_kw_truths)
            
            lens2model.setup(reload=False)

            lens = setup_lens(lens=lens2model,
                              res_dir=res_dir,
                              overwrite=overwrite_results,
                              check_if_workin_on_it=check_if_workin_on_it)   
            if lens is None:
                # skipping lenses that are been worked on
                continue
            # create subdir where to store the runs
            model_res_dir_run_i = f"{lens.model_res_dir}/runs_{i}/"
            if os.path.isfile(model_res_dir_run_i+"/emcee_chain.dll"):
                print("result exists, skipping")
                continue
            mkdir(model_res_dir_run_i)
            lens.model_res_dir = model_res_dir_run_i
            model_lens(lens,kw_model,
                       n_it   = n_it,
                       n_part = n_part,
                       n_burn = n_burn,
                       n_run  = n_run,
                       mask_center=mask_center,              
                       gauss_tE_prior=gauss_tE_prior)

            warn("VERY CASE SPECIFIC SOLUTION - BE CAREFUL!")
            print("we delete the kwargs_truth in order to avoid issues when re-defining the lens_system")
            os.remove(lens.path_kw_truths)
            
"""
        sampler_type, mc_sample, param_mcmc, mc_logL   = emcee

        indexes_gLOS = param_mcmc.index("gamma1_los_lens1"),param_mcmc.index("gamma2_los_lens1")
        distr_gLOS  =  np.asarray(mc_sample)[:,indexes_gLOS].T
        true_value_list_gLOS = [kw_gamma_los_true["gamma1_los"],kw_gamma_los_true["gamma2_los"]]
        gamma_los_tension = tension_multidim(distr_gLOS,true_value_list_gLOS)
        print("Tension :",gamma_los_tension)
        result_tension.append([i,pos_x_source_i,gamma_los_tension])

        warn("VERY CASE SPECIFIC SOLUTION - BE CAREFUL!")
        print("we delete the kwargs_truth in order to avoid issues when re-defining the lens_system")
        os.remove(lens.path_kw_truths)
        
        
    nm_results_tension = f'{Path(model_res_dir_run_i).parent}/result_tension.dll'
    with open(nm_results_tension,"wb") as f:
        dill.dump(result_tension,f)
    print(f"Saved {nm_results_tension}")

        
"""
