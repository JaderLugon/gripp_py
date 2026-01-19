# synthetic.py
import os
import numpy as np
from read_write import change_parm

def synthetic(config, parm, sigma):
    change_parm(config, parm)
    
    if not config.isitPy:
        folder = config.command_folder if config.command_folder != 'wd' else os.getcwd()
        original_wd = os.getcwd()
        os.chdir(folder)
        os.system(config.command)
        os.chdir(original_wd)
    
    result_folder = config.result_folder if config.result_folder != 'wd' else os.getcwd()
    result = np.loadtxt(os.path.join(result_folder, config.result))
    
    noise = np.random.normal(0, sigma, size=result.shape)
    return result * (1 + noise)