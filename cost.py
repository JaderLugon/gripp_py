# cost.py (versão com diagnóstico)
import os
import numpy as np
from read_write import change_parm

# Contador global (só para debug!)
call_counter = 0

def cost(parm, config):
    global call_counter
    call_counter += 1
    print(f"[{call_counter}] Avaliando custo para parâmetros: A={parm[0]:.3f}, B={parm[1]:.3f}, C={parm[2]:.3f}")
    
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
    
    valor_custo = np.sum((result - target) ** 2)
    print(f"    → Custo = {valor_custo:.2e}")
    return valor_custo