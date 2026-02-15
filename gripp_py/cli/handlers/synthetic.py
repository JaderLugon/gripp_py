"""Synthetic data handler."""

from __future__ import annotations

import numpy as np

from ...synthetic import synthetic


def run_synthetic(config, true_vals, sigma, output_file: str = "alvo_sintetico.txt") -> None:
    """Gera dados sintéticos e salva resultado."""
    print("Gerando dados sintéticos...")
    synth = synthetic(config, true_vals, sigma)
    np.savetxt(output_file, synth, fmt="%.6f")

    # Salva metadados
    with open("dados_sinteticos_info.txt", "w", encoding="utf-8") as f:
        f.write("DADOS SINTÉTICOS\n")
        f.write(f"Parâmetros verdadeiros: {true_vals}\n")
        f.write(f"Desvio do ruído: {sigma*100:.2f}%\n")
        f.write(f"Arquivo de dados: {output_file}\n")
        f.write(f"Primeiros valores: {synth[:5]}\n")

    print(f"Dados sintéticos salvos em: {output_file}")
    print(f"Primeiros valores: {synth[:5]}")
    print("Metadados salvos em: dados_sinteticos_info.txt")
