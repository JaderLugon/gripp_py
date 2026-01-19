# sensitivity.py
import os
import numpy as np
from read_write import change_parm

def _run_and_read(config, parm):
    change_parm(config, parm)
    if not config.isitPy:
        folder = config.command_folder if config.command_folder != 'wd' else os.getcwd()
        original_wd = os.getcwd()
        os.chdir(folder)
        os.system(config.command)
        os.chdir(original_wd)
    result_folder = config.result_folder if config.result_folder != 'wd' else os.getcwd()
    return np.loadtxt(os.path.join(result_folder, config.result))

def sensitivity(config, parm_s):
    nn = len(config.file_name)
    parm_s = np.array(parm_s, dtype=float)
    
    if config.isitPy:
        from read_write import read_files
        read_files(config)
    
    # Referência para obter m
    result_ref = _run_and_read(config, parm_s)
    mm = len(result_ref)
    
    S = np.zeros((mm, nn))
    parm_dif = np.array(config.parm_max) - np.array(config.parm_min)
    delta = (config.ppdif / 100.0) * parm_dif
    parm_max1 = np.minimum(parm_s + delta, config.parm_max)
    parm_min1 = np.maximum(parm_s - delta, config.parm_min)
    
    for i in range(nn):
        aux = parm_s.copy()
        aux[i] = parm_max1[i]
        res_plus = _run_and_read(config, aux)
        aux[i] = parm_min1[i]
        res_minus = _run_and_read(config, aux)
        denom = config.parm_max[i] - config.parm_min[i]
        S[:, i] = (res_plus - res_minus) / denom
    
    return S