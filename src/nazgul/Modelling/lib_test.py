import numpy as np
from nazgul.ObsData.band import band_obs_optimistic
from nazgul.MountDoom.lib_LensFuel import LensFuel
from nazgul.lens_part_LOS import get_kw_LOS_minimal

n_smpl = int(1e7)
tE_in = 1.5 # arcsec
z_lens = 0.2

z_source_fix = 1.2
kw_prior_z_source_fixed = {"fixed_z_source":z_source_fix,"z_source_max":10} # should be given st it doesn't matter 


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


lensfuel_los_gal_optimistic_band_noLOS = LensFuel("LOSGal_optimisticObs_noLOS",
                                            band_obs = band_obs_optimistic,
                                            kwargs_add_lenses=None)


def get_kwargs_params(*args,**kwargs):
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
