"""Argument parsing for gripp_py CLI."""

from __future__ import annotations
from .epilog import EPILOG

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="gripp_py - Plataforma para Problemas Inversos (CLI)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG,
    )

    # Seções
    group_geral = parser.add_argument_group("Geral")
    group_modos = parser.add_argument_group("Modos")
    group_params = parser.add_argument_group("Parâmetros básicos")
    group_arquivos = parser.add_argument_group("Arquivos")
    group_vetor = parser.add_argument_group("Vetor")
    group_sens = parser.add_argument_group("Sensibilidade")
    group_solver = parser.add_argument_group("Solver")

    # GERAL
    group_geral.add_argument(
        "--setup-examples",
        action="store_true",
        help="Cria uma pasta com arquivos de exemplo no diretório atual",
    )
    group_geral.add_argument("--config", help="Arquivo JSON com configuração completa (opcional)")
    group_geral.add_argument(
        "--command",
        default="python direct_model_1.py",
        help="Comando do modelo direto",
    )

    # MODOS
    group_modos.add_argument(
        "--mode",
        choices=["synthetic", "cost", "sensitivity", "inverse"],
        help="Modo de operação",
    )

    # PARÂMETROS BÁSICOS
    group_params.add_argument("--n-params", type=int, help="Número de parâmetros")
    group_params.add_argument("--files", nargs="+", help="Arquivos de entrada")
    group_params.add_argument("--names", nargs="+", help="Nomes dos parâmetros")
    group_params.add_argument("--init-vals", nargs="+", help="Valores iniciais")
    group_params.add_argument("--min-vals", nargs="+", help="Limites mínimos")
    group_params.add_argument("--max-vals", nargs="+", help="Limites máximos")
    group_params.add_argument(
        "--modes",
        nargs="+",
        choices=["Palavra-chave", "Número da linha"],
        help="Modos de atribuição",
    )
    group_params.add_argument("--lines", nargs="+", help="Números de linha (1-based)")

    # ARQUIVOS
    group_arquivos.add_argument("--result", default="result.dat", help="Arquivo de resultado")
    group_arquivos.add_argument("--target", default="alvo_sintetico.txt", help="Arquivo alvo")

    # VETOR
    group_vetor.add_argument("--is-vector", nargs="+", help="Indicador se é vetor (true/false)")
    group_vetor.add_argument("--assign-separators", nargs="+", help="Separadores de atribuição")
    group_vetor.add_argument("--vector-separators", nargs="+", help="Separadores de vetor")
    group_vetor.add_argument("--vector-indices", nargs="+", help="Índices de elementos vetoriais")

    # SENSIBILIDADE
    group_sens.add_argument("--ppdif", type=float, default=1.0, help="Perturbação para sensibilidade (%%)")
    group_sens.add_argument(
        "--sens-method",
        dest="sens_method",
        default="central",
        choices=["central", "forward", "backward", "GRIPP_R_METHOD", "gripp_r_method"],
        help="Método de diferenças finitas para o Jacobiano (dy/dθ)",
    )
    group_sens.add_argument(
        "--sens-scale",
        dest="sens_scale",
        default="jacobian",
        choices=["jacobian", "raw", "range", "dimensionless"],
        help=(
            "Matriz a salvar em 'coeficientes_sensibilidade.txt': "
            "jacobian (dy/dθ), range (Δy/(max-min)), dimensionless ((θ/y)·dy/dθ). "
            "'raw' é alias de 'jacobian'."
        ),
    )

    # SOLVER
    group_solver.add_argument("--true-vals", nargs="+", help="Valores verdadeiros (para dados sintéticos)")
    group_solver.add_argument(
        "--sigma",
        type=float,
        default=0.02,
        help="Desvio do ruído (para dados sintéticos)",
    )
    group_solver.add_argument(
        "--solver",
        default="L-BFGS-B",
        choices=["L-BFGS-B", "Dual Annealing", "CMA-ES", "Differential Evolution", "Luus-Jaakola"],
        help="Método de otimização (para problema inverso)",
    )
    group_solver.add_argument("--solver-config", help="Configuração do solver (JSON)")

    return parser
