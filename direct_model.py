# direct_model.py
import numpy as np

# Lê input.txt
params = {}
with open('input.txt', 'r') as f:
    for line in f:
        if '=' in line:
            k, v = line.split('=')
            params[k.strip()] = float(v.strip())

A = params['A']
B = params['B']
C = params['C']

t_vals = np.arange(0, 101, 5)  # 0 a 100, passo 5 → 21 pontos
f_vals = A * t_vals**2 + B * t_vals + C

np.savetxt('result.dat', f_vals, fmt='%.10g')