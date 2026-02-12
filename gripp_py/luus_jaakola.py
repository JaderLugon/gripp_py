# luus_jaakola.py
import numpy as np
from typing import Callable

def luus_jaakola(
    func: Callable,
    bounds: list,
    x0: list = None,
    max_iter: int = 1000,
    reduction_factor: float = 0.95,
    seed: int = None
):
    """
    Implementação simples do método Luus-Jaakola (otimização por amostragem).
    
    Parâmetros:
    - func: função objetivo (minimizar)
    - bounds: lista de tuplas [(min1, max1), (min2, max2), ...]
    - x0: ponto inicial (opcional)
    - max_iter: número máximo de iterações
    - reduction_factor: fator de redução da região de busca
    - seed: semente para reprodutibilidade
    
    Retorna:
    - dicionário com 'x' (melhor solução) e 'fun' (valor da função)
    """
    if seed is not None:
        np.random.seed(seed)
    
    n = len(bounds)
    low = np.array([b[0] for b in bounds])
    high = np.array([b[1] for b in bounds])
    
    if x0 is None:
        x_best = np.random.uniform(low, high)
    else:
        x_best = np.array(x0)
    
    f_best = func(x_best)
    region = high - low  # tamanho inicial da região de busca

    for i in range(max_iter):
        # Gera novo ponto dentro da região atual
        x_new = x_best + np.random.uniform(-region, region)
        # Garante que esteja dentro dos limites
        x_new = np.clip(x_new, low, high)
        f_new = func(x_new)

        if f_new < f_best:
            x_best = x_new
            f_best = f_new

        # Reduz a região de busca
        region *= reduction_factor

    return {'x': x_best, 'fun': f_best}