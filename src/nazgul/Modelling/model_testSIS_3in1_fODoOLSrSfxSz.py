"""
Simulate an image with SIS and try to model it - leave gamma OD and omega LOS free

-> assume optimistic HST observations
-> now introduce a new source pos and fixed, large LOS values 

-> running source, equivalent to model_testSIS_fODoO_hack21_LG_runningSource
-> using kw_model used in model_testSIS_fODoO_mvS_LS, as that was kind of working -> it should change very little and not affect it
-> change value of gamma los to see how that changes the bias (additional or multiplicative?)
-> fix source redshift to 1.2
-> rerun now once more with new lens_system alpha map interpolation (higher order)

-> now for each position of the source, we run 
    - analytical lenstronomy 
    - hacked gal
    - nazgul sampled particle SIS
"""
import sys,os
import dill
import argparse
import warnings
import numpy as np
from pathlib import Path
from warnings import warn
from copy import deepcopy
import matplotlib.pyplot as plt
from python_tools.tools import mkdir

from nazgul.MountDoom.lens_system import LensSystem
from nazgul.Modelling.pathfinder import model_res_base

# LOS simulated as dependent on gal name (not z)
from nazgul.MountDoom.cracks_of_doom import kwargs_source_default

# useful prms
from nazgul.Modelling.model_testSIS import n_smpl,tE_in

z_source_fix = 1.2
kw_prior_z_source_fixed = {"fixed_z_source":z_source_fix,"z_source_max":10} # should be given st it doesn't matter 

reload_SIS = True
mask_center = True
gauss_tE_prior = True
overwrite_results = True
check_if_workin_on_it = True

res_dir_base      = model_res_base/"testSIS_3in1_fODoOLSrSfxSz/"
mkdir(res_dir_base)

description_model = "Try to model a single SIS w LOS, and model the lens with SIS +LOS minimal (with free gamma OD and omega LOS), and an elliptical sersic source - now with fixed lens pos - and Optimistic Observation (def. lnstr. HST band) - now with a moved source and a larger LOS - 'running source' method, see model_testSIS_fODoO_hack21_LG_runningSource - slight change to kw_model. Fix source redshift to 1.2 -higher order interpolation. Now in parallel the 3 methods: lenstronomy, hacked, nazgul"


from nazgul.ObsData.band import band_obs_optimistic
from nazgul.MountDoom.lib_LensFuel import LensFuel
from nazgul.lens_part_LOS import get_kw_LOS_minimal

# Source Setup
pos_source_ratio_tE = np.linspace(1e-9,0.3,30)
pos_source = pos_source_ratio_tE * tE_in
angle = 20 * np.pi/180 # angle in radians
pos_x_source= pos_source*np.cos(angle)
pos_y_source= pos_source*np.sin(angle)

# Lensing Setup
kw_los = {'kappa_od': 0, 'kappa_os': 0, 'kappa_ds': 0,
          'omega_od': 0, 'omega_os': 0, 'omega_ds': 0,
          'gamma1_od':  -0.01, 'gamma2_od': -0.02,
          'gamma1_os':  -0.0, 'gamma2_os': -0.01,
          'gamma1_ds':  -0.04, 'gamma2_ds': +0.01}

kw_gamma_los_true = get_kw_LOS_minimal(kw_los) # gamma1_los,gamma2_los

kw_los_gal_invert = {"lens_model_list": ["LOS"],"kwargs_lens":[kw_los]}

lensfuel_los_gal_optimistic_band_largeLOS = LensFuel("LOSGal_optimisticObs_largeLOS",
                                            band_obs = band_obs_optimistic,
                                            kwargs_add_lenses=kw_los_gal_invert)
# SIS + LOS true params
kw_lens_true = [{"theta_E":tE_in,
                 "center_x":0,
                 "center_y":0},
                  kw_los]

from nazgul.Modelling.model_testSIS_fODoO_mvS_LS import kw_model

# Lens models:
#############

# Nazgul 
from nazgul.Modelling.model_testSIS import create_SIS_gallens

lens_sys = create_SIS_gallens(n_smpl=n_smpl,
                              reload=reload_SIS,
                              kw_prior_z_source=kw_prior_z_source_fixed)
lens_sys.unpack()
lens2model_nazgul = LensSystem.from_GalLens(lens_sys,
                                     lensFuel=lensfuel_los_gal_optimistic_band_largeLOS)
print("We ignore the kwargs_truth in order to avoid issues when re-defining the lens_system")        
lens2model_nazgul._ignore_truth = True 

# source pos to implement for each iteation of source

# some parameter to spread to the other lensmodel
z_lens = lens2model_nazgul.gallens.z_lens
cosmo = lens2model_nazgul.gallens.cosmo
SimObs = lensfuel_los_gal_optimistic_band_largeLOS.SimObs
kwargs_source_init = lensfuel_los_gal_optimistic_band_largeLOS.kwargs_source_init


# Hacked 1
from nazgul.Modelling.lib_testSIS_hack1 import Hack_Gallens_from_gallens
from nazgul.MountDoom.cracks_of_doom import _get_kwargs_sourceSim
lens_sys_hack = Hack_Gallens_from_gallens(gallens=lens_sys)
lens_sys_hack.unpack()
lens2model_hacked = LensSystem.from_GalLens(lens_sys_hack,
                                     lensFuel=lensfuel_los_gal_optimistic_band_largeLOS)
print("We ignore the kwargs_truth in order to avoid issues when re-defining the lens_system")        
lens2model_hacked._ignore_truth = True 

# Lenstronomy

from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel

kwargs_lensmodel = {"cosmo":cosmo,
                    "z_lens":z_lens,
                    "z_source":z_source_fix}

lensModel = LensModel(["SIS","LOS"],
                      **kwargs_lensmodel)
lightModel_source = LightModel(light_model_list=["SERSIC_ELLIPSE"])

data_class = SimObs.data_class
kwargs_data = SimObs.kwargs_data
psf = SimObs.psf_class
kwargs_numerics = {'supersampling_factor': 1, 
                  'supersampling_convolution': False}

imageModel = ImageModel(data_class=data_class, 
                        psf_class=psf, 
                        lens_model_class=lensModel,
                        source_model_class=lightModel_source,
                        lens_light_model_class=None,
                        point_source_class=None,
                        kwargs_numerics=kwargs_numerics)


def get_multi_band_list_lenstronomy(kwargs_source_pos):
    kwargs_source = deepcopy(kwargs_source_init) | kwargs_source_pos

    # computes amplitude
    kwargs_source = _get_kwargs_sourceSim(Sim=SimObs,z_source=z_source_fix,
                                          cosmo=cosmo,kwargs_source=kwargs_source)

    image_lnstr       = imageModel.image(kwargs_lens=kw_lens_true, 
                                   kwargs_source=[kwargs_source])
    image_lnstrnoisy  = image_lnstr + SimObs.noise_for_model(model=image_lnstr)
    error_image       = SimObs.estimate_noise(image_lnstrnoisy) 
    
    # update kwargs_data
    kwargs_data["image_data"] = image_lnstrnoisy
    kwargs_data["noise_map"]  = error_image
    
    kw_numerics     = {'point_source_supersampling_factor':1}
    kwargs_psf      = SimObs.kwargs_psf
    image_band      = [kwargs_data, kwargs_psf, kw_numerics]
    multi_band_list = [image_band]
    
    return multi_band_list

#### Def model without the lens input

from nazgul.Modelling.model_testSIS_fODoO_mvS_LS import lens_model_list,source_model_list
from python_tools.tools_WOI import workin_on_it, set_workin_on_it, is_someone_workin_on_it


from nazgul.Modelling.lib_models import setup_lens,get_res_dir,_add_gaussian_tE_prior,save_data,plot_model_plot,get_kwargs_likelihood
from nazgul.Modelling.lib_models import n_it_std as n_it
from nazgul.Modelling.lib_models import n_part_std as n_part

# we consider marginally shorter runs 
n_burn = 500 
n_run  = n_burn*10

fitting_kwargs_list_def = [['PSO', {'sigma_scale': 1., 
                                'n_particles': n_part, 
                                'n_iterations':n_it}],
                       ['MCMC', {'n_burn': n_burn, 
                                 'n_run': n_run, 
                                 'walkerRatio': 5, 
                                 'sigma_scale': .1}]]

# Params are the same for each run, each model
from nazgul.Modelling.model_testSIS_fODoO_mvS_LS import get_kwargs_params
kwargs_params = get_kwargs_params(lens=None)


# adapt model_lens for this setup
import gc
from corner import corner
from lenstronomy.Workflow.fitting_sequence import FittingSequence

def model_lens(model_res_dir,
               multi_band_list,
               kwargs_likelihood, 
               profile_kwargs_list=None,
               kwargs_params =deepcopy(kwargs_params),
               lens_model_list=lens_model_list,
               source_model_list=source_model_list,
               fitting_kwargs_list=fitting_kwargs_list_def,
               check_if_workin_on_it=check_if_workin_on_it,
              name=""):
    if check_if_workin_on_it:
        if is_someone_workin_on_it(model_res_dir):
            warnings.warn(f"This lens, {name} is being worked on, skipping - if not, delete the WOI.dll file:\n{model_res_dir}/WOI.dll") 
            return None        
    set_workin_on_it(model_res_dir,wrk=workin_on_it)

    print(f"\nModelling lens {name}\n###############################")   
    image_obs = multi_band_list[0][0]["image_data"]
    
    # models
    kwargs_model = {'lens_model_list': lens_model_list,
                    'source_light_model_list': source_model_list}
    
    if profile_kwargs_list:
        kwargs_model["lens_profile_kwargs_list"] = profile_kwargs_list
    
    kwargs_data_joint = {'multi_band_list': multi_band_list, 
                         'multi_band_type': 'multi-linear'}

    kwargs_constraints = { 'solver_type':'NONE'}

    
    # actual fit:
    fitting_seq = FittingSequence(kwargs_data_joint, kwargs_model, 
                                  kwargs_constraints, kwargs_likelihood, 
                                  kwargs_params)
    
    kw_input = {"kwargs_data_joint":   kwargs_data_joint,
                "kwargs_model":        kwargs_model, 
                "kwargs_constraints":  kwargs_constraints, 
                "kwargs_likelihood":   kwargs_likelihood, 
                "kwargs_params":       kwargs_params,
                "fitting_kwargs_list": fitting_kwargs_list
               }
    nm_input = f"{model_res_dir}/kw_input.dll"
    save_data(kw_input,nm_input,"input")
    
    chain_list = fitting_seq.fit_sequence(fitting_kwargs_list)
    kwargs_result = fitting_seq.best_fit()
    print("kwargs_result",kwargs_result)
    nm_res = f"{model_res_dir}/kw_res.dll"
    save_data(kwargs_result,nm_res,"result output")
    
    
    # we need to extract the updated multi_band_list object since the coordinate shifts were updated in the kwargs_data portions of it
    multi_band_list_out = fitting_seq.multi_band_list
    nm_mblo = f"{model_res_dir}/multi_band_list_out.dll"
    save_data(multi_band_list_out,nm_mblo,"output multiband list")
    
    plot_model_plot(multi_band_list_out,kwargs_model,
                    kwargs_result,kwargs_likelihood,res_dir=model_res_dir)
    # don't store pso results
    emcee = chain_list[-1]
    sampler_type, mc_sample, param_mcmc, mc_logL   = emcee
    emcee_path = f'{model_res_dir}/emcee_chain.dll'
    save_data(emcee,emcee_path,"emcee chain")

    corner(mc_sample,labels=param_mcmc,show_titles=True,
           plot_datapoints=False,hist_kwargs= {"density":True})
    nm = f'{model_res_dir}/mcmc_post.pdf'
    plt.savefig(nm)
    print(f"Saving {nm}")
    plt.close()
    
    # reset flag to false
    set_workin_on_it(model_res_dir,wrk = False)

    # Cleanup to save memory
    plt.close("all")
    del chain_list
    del kw_input
    del multi_band_list
    gc.collect()
    return None 
    
if __name__=="__main__":
    print("STARTING MAIN")

    parser = argparse.ArgumentParser(prog=sys.argv[0],description=description_model)
    parser.add_argument('-rt','--run_type',type=int,dest="run_type",default=0,help= f"""Type of run:
        0 = standard, PSO_it = {n_it} PSO_prt = {n_part} MCMCb = {n_burn} MCMCr = {n_run}  
        1 = test run  PSO_it = 3      PSO_prt = 3      MCMCb = 1     MCMCr = 2 
        2 = test run (longer)  PSO_it = 100      PSO_prt = 20      MCMCb = 100     MCMCr = 200 
        (PSO_it: PSO iterations, PSO_prt: PSO particles, MCMCr: MCMC run steps, MCMCb: MCMC burn in steps)\n""")
    
    args     = parser.parse_args()
    run_type = args.run_type 

    # run_type == 0 is already the default
    if run_type == 0:
        res_dir = res_dir_base
        fitting_kwargs_list = fitting_kwargs_list_def
    elif run_type == 1:
        n_it   = 3
        n_part = 3
        n_burn = 1
        n_run  = 2
        res_dir = res_dir_base/"test/"
        mkdir(res_dir)
        fitting_kwargs_list = [['PSO', {'sigma_scale': 1., 
                                'n_particles': n_part, 
                                'n_iterations':n_it}],
                       ['MCMC', {'n_burn': n_burn, 
                                 'n_run': n_run, 
                                 'walkerRatio': 5, 
                                 'sigma_scale': .1}]]
        
        check_if_workin_on_it= False
    elif run_type==2:
        n_it   = 100
        n_part = 20
        n_burn = 100
        n_run  = 200
        check_if_workin_on_it = False
    else:
        raise ValueError(f"run_type must be 0,1 or 2, not {run_type}")

    
    for i,(pos_x_source_i,pos_y_source_i) in enumerate(zip(pos_x_source,pos_y_source)):
        print("Iteration source pos",i)
        # create subdir where to store the runs
        model_res_dir_run_i = f"{res_dir}/runs_{i}/"
        mkdir(model_res_dir_run_i)
        
        # define source pos
        kwargs_source_pos = {"center_x":pos_x_source_i,
                             "center_y":pos_y_source_i} 
        
        # Setup Nazgul model
        lens2model_nazgul.kwargs_source = deepcopy(kwargs_source_default|kwargs_source_pos)
        lens2model_nazgul.setup(reload=False)
    
        # specific subdir for nazgul
        model_res_dir_run_nazgul_i = f"{model_res_dir_run_i}/nazgul/"
        mkdir(model_res_dir_run_nazgul_i)
        
        multi_band_list_nazgul = lens2model_nazgul.sim_multi_band_list()

        # define a unique kwargs_likelihood for the 3 models runs
        image_obs_nzg = lens2model_nazgul.obs_image()[0]
        # for the masking:
        lens2model_nazgul.deltaPix  = lens2model_nazgul.gallens.deltaPix
        lens2model_nazgul.pixel_num = lens2model_nazgul.gallens.pixel_num
        lens2model_nazgul.model_res_dir = model_res_dir_run_nazgul_i
        # kwargs_likelihood is defined on the nazgul image, but it should be similar enough not to matter
        # and allow for comparing same masking
        kwargs_likelihood_i = get_kwargs_likelihood(lens2model_nazgul,image_obs=image_obs_nzg,
                                                    mask_center=mask_center)
        if gauss_tE_prior:
            kwargs_likelihood_i = _add_gaussian_tE_prior(tE_in,kwargs_likelihood_i)
        
        # Model nazgul
        model_lens(model_res_dir = model_res_dir_run_nazgul_i,
               multi_band_list= multi_band_list_nazgul,
               kwargs_likelihood = deepcopy(kwargs_likelihood_i),
                   fitting_kwargs_list = fitting_kwargs_list,
                   check_if_workin_on_it=check_if_workin_on_it,
                name="Nazgul") 
        # Setup Hacked
        lens2model_hacked.kwargs_source = deepcopy(kwargs_source_default|kwargs_source_pos)
        lens2model_hacked.setup(reload=False)
        multi_band_list_hacked = lens2model_hacked.sim_multi_band_list()
        # specific subdir for hacked
        model_res_dir_run_hacked_i = f"{model_res_dir_run_i}/hacked/"
        mkdir(model_res_dir_run_hacked_i)
        # Model Hacked
        model_lens(model_res_dir = model_res_dir_run_hacked_i,
               multi_band_list= multi_band_list_hacked,
               kwargs_likelihood = deepcopy(kwargs_likelihood_i),
                fitting_kwargs_list = fitting_kwargs_list,
                   check_if_workin_on_it=check_if_workin_on_it,
                name="Hacked")
        # Setup Lenstronomy
        multi_band_list_lenstronomy =  get_multi_band_list_lenstronomy(deepcopy(kwargs_source_pos))
        # specific subdir for hacked
        model_res_dir_run_lenstronomy_i = f"{model_res_dir_run_i}/lenstronomy/"
        mkdir(model_res_dir_run_lenstronomy_i)

        # Model lenstronomy
        model_lens(model_res_dir = model_res_dir_run_lenstronomy_i,
               multi_band_list= multi_band_list_lenstronomy,
               kwargs_likelihood = deepcopy(kwargs_likelihood_i),
                   fitting_kwargs_list = fitting_kwargs_list,
                   check_if_workin_on_it=check_if_workin_on_it,
                name="lenstronomy")
    print("Success!")
