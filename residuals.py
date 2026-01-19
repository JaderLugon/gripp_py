# residuals.py
import os
import numpy as np
from read_write import change_parm

def residuals(parm, config):
    """Retorna o vetor de resíduos (observado - simulado)."""
    change_parm(config, parm)
    
    if not config.isitPy:
        folder = config.command_folder if config.command_folder != 'wd' else os.getcwd()
        original_wd = os.getcwd()
        os.chdir(folder)
        os.system(config.command)
        os.chdir(original_wd)
    
    result_folder = config.result_folder if config.result_folder != 'wd' else os.getcwd()
    target_folder = config.target_folder if config.target_folder != 'wd' else os.getcwd()
    
    result = np.loadtxt(os.path.join(result_folder, config.result))
    target = np.loadtxt(os.path.join(target_folder, config.target))
    
    return target - result  # observado - simulado