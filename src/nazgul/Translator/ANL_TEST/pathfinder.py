from python_tools.tools import short_SciNot,to_uid_base64

def get_galname(kw_gal,**kwargs):
    theta_E = kw_gal["theta_E"]
    n_smpl  = short_SciNot(kw_gal["n_smpl"])
    prof    = kw_gal["profile"]
    galname =  f"TEST_GAL_{prof}_tE{theta_E}_nS{n_smpl}"
    
    # additional kwargs are read as hash
    kw_add= {} | kwargs
    for k in kw_gal:
        if not k in ["theta_E","profile","n_smpl","e1","e2","gamma"]:
            kw_add[k] = kw_gal[k]

    hash_kwg = "_"+to_uid_base64(kw_add)
    
    if prof == "SIS" or prof=="PM":
        return galname+hash_kwg
    elif prof == "SIE":
        galname += f"_e1{kw_gal['e1']}_e2{kw_gal['e2']}"
        return galname+hash_kwg
    elif prof == "EPL":
        galname += f"_gamma{kw_gal['gamma']}_e1{kw_gal['e1']}_e2{kw_gal['e2']}"
        return galname+hash_kwg
    else:
        raise ValueError("kw_gal['profile'] either SIS, SIE or EPL, not "+prof)

def get_kwGal(name,*args,**kwargs):
    kw_Gal = {} | kwargs
    tE,nS_ = name.split("_tE")[1].split("_nS")
    nS = nS_.split("_")[0]
    kw_Gal["theta_E"] = float(tE) 
    kw_Gal["n_smpl"]  = int(float(nS))
    
    if "SIS" in name:
        kw_Gal["profile"] = "SIS"
    elif 'SIE' in name or 'EPL' in name: 
        e1e2_ = nS_.split("e1")[1]
        kw_Gal["e1"] =  float(e1e2_.split("_e2")[0])
        kw_Gal["e2"] =  float(e1e2_.split("_e2")[1].split("_")[0])
        if 'SIE' in name:
            kw_Gal["profile"] = "SIE"
        elif "EPL" in name:
            kw_Gal["gamma"] = float(nS_.split("_gamma")[1].split("_e1")[0])
            kw_Gal["profile"] = "EPL"
    else:
        raise RuntimeError(f"Unknown profile {name}")  
    return kw_Gal
