# direct_model_1.py
import numpy as np

# Lê A e B do input_1.txt (uma linha por parâmetro)
params_1 = []
with open('input_1.txt', 'r') as f:
    for line in f:
        params_1.append(float(line.strip()))

A = params_1[0]  # primeira linha
B = params_1[1]  # segunda linha

# Lê C do input_2.txt
with open('input_2.txt', 'r') as f:
    C = float(f.readline().strip())

t_vals = np.arange(0, 101, 5)  # 0 a 100, passo 5 → 21 pontos
f_vals = A * t_vals**2 + B * t_vals + C
np.savetxt('result.dat', f_vals, fmt='%.10g')