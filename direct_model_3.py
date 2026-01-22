# direct_model_3.py
import numpy as np

# Lê o arquivo input_3.txt
with open('input_3.txt', 'r') as f:
    line = f.readline().strip()

# Extrai os valores após o sinal de atribuição
if '=' in line:
    _, values_str = line.split('=', 1)
    # Remove espaços e separa pelos vírgulas
    values_list = [v.strip() for v in values_str.split(',')]
    # Converte para float
    coeficientes = [float(v) for v in values_list]
else:
    raise ValueError("Formato inválido no input_3.txt")

# Atribui os coeficientes
A, B, C = coeficientes

print(f"A = {A}, B = {B}, C = {C}")

# Calcula a parábola: f(t) = A*t² + B*t + C
t_vals = np.arange(0, 101, 5)  # t = 0, 5, 10, ..., 100 → 21 pontos
f_vals = A * t_vals**2 + B * t_vals + C

# Salva resultado em result.dat
np.savetxt('result.dat', f_vals, fmt='%.10g')

