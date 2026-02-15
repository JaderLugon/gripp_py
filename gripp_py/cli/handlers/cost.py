"""Cost handler."""

from __future__ import annotations

from ...cost import cost


def run_cost(config, init_vals) -> None:
    """Calcula função de custo e salva resultado."""
    print("Calculando função de custo...")
    c = cost(init_vals, config)

    # Salva em arquivo
    with open("custo.txt", "w", encoding="utf-8") as f:
        f.write("FUNÇÃO DE CUSTO\n")
        f.write(f"Valor: {c:.6e}\n")
        f.write(f"Parâmetros usados: {init_vals}\n")

    print(f"Custo = {c:.6e}")
    print(f"Parâmetros usados: {init_vals}")
    print("Resultado salvo em: custo.txt")
