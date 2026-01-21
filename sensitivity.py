# sensitivity.py
import os
import numpy as np
from read_write import change_parm

def _run_model(config):
    """Executa apenas o modelo direto."""
    if not config.isitPy:
        folder = config.command_folder if config.command_folder != 'wd' else os.getcwd()
        original_wd = os.getcwd()
        try:
            os.chdir(folder)
            os.system(config.command)
        finally:
            os.chdir(original_wd)

def _read_result(config):
    """Lê apenas o arquivo de resultado."""
    result_folder = config.result_folder if config.result_folder != 'wd' else os.getcwd()
    return np.loadtxt(os.path.join(result_folder, config.result))

def sensitivity(config, parm_s):
    """
    Calcula matriz de sensibilidade.
    parm_s: lista de valores atuais dos parâmetros (na mesma ordem de config.file_name)
    """
    nn = len(config.file_name)
    parm_s = np.array(parm_s, dtype=float)
    
    # Executa uma vez para obter m
    change_parm(config, parm_s.tolist())
    _run_model(config)
    result_ref = _read_result(config)
    mm = len(result_ref)
    
    S = np.zeros((mm, nn))
    parm_dif = np.array(config.parm_max) - np.array(config.parm_min)
    delta = (config.ppdif / 100.0) * parm_dif
    parm_max1 = np.minimum(parm_s + delta, config.parm_max)
    parm_min1 = np.maximum(parm_s - delta, config.parm_min)
    
    for i in range(nn):
        # Perturbação positiva
        aux_plus = parm_s.copy()
        aux_plus[i] = parm_max1[i]
        change_parm(config, aux_plus.tolist())
        _run_model(config)
        res_plus = _read_result(config)
        
        # Perturbação negativa
        aux_minus = parm_s.copy()
        aux_minus[i] = parm_min1[i]
        change_parm(config, aux_minus.tolist())
        _run_model(config)
        res_minus = _read_result(config)
        
        # Restaura valor original
        change_parm(config, parm_s.tolist())
        _run_model(config)
        
        denom = config.parm_max[i] - config.parm_min[i]
        if denom == 0:
            raise ValueError(f"Parâmetro {config.parm_name[i]} tem min == max.")
        S[:, i] = (res_plus - res_minus) / denom
    
    return S