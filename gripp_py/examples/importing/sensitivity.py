"""

EXEMPLO DE IMPORTAÇÃO: Coeficientes de Sensibilidade com gripp_py

Este script demonstra como usar a biblioteca gripp_py para calcular coeficientes
sensibilidade por meio de importação. É um exemplo didático que mostra:

    1. Como carregar configuração de um arquivo JSON
    2. Como criar um objeto GRIPPConfig
    3. Como calcular Jacobiano, gradiente e sensibilidades
    4. Como salvar os resultados em arquivos

CONCEITOS PRINCIPAIS:
    - GRIPPConfig: Objeto que armazena toda configuração do modelo
    - Configuração JSON: Define parâmetros, limites, comando do modelo, etc.
    - jacobian_y(): Jacobiano dy/dθ
    - gradient_cost(): Gradiente do custo
    - dimensionless_sensitivity(): Sensibilidade adimensional
    - sensitivity(): Matriz de sensibilidade (conforme config)

USO:
    python sensitivity.py
"""

import os
import sys
import json
import numpy as np
from pathlib import Path

from gripp_py.config import GRIPPConfig
from gripp_py.sensitivity import (
    jacobian_y,
    gradient_cost,
    dimensionless_sensitivity,
    sensitivity,
    normalize_sensitivity_method,
)


def main():
    """
    Função principal que demonstra o fluxo completo de cálculo de sensibilidade.

    FLUXO:
     1. Encontrar arquivos de configuração e modelos
     2. Carregar configuração do JSON
     3. Definir parâmetros para avaliação
     4. Calcular Jacobiano, gradiente e sensibilidades
     5. Salvar resultados em arquivos
    """

    # 1: Identificar diretórios importantes

    # Diretório onde este script está localizado
    script_dir = Path(__file__).parent

    # Diretório com os exemplos CLI (contém arquivos de entrada e configuração)
    cli_examples_dir = script_dir.parent / "cli"

    # Diretório onde os resultados serão salvos (diretório onde este script está)
    importing_dir = script_dir

    # Diretório de trabalho original (será restaurado ao final)
    original_dir = os.getcwd()

    # Mudar para o diretório CLI (porque o modelo direto e arquivos de entrada estão lá)
    os.chdir(cli_examples_dir)

    try:
        # 2: Carregar arquivo de configuração JSON

        config_file = "gripp_config_teste_1.json"

        # Verificar se o arquivo existe
        if not os.path.exists(config_file):
            print(
                f"❌ Erro: Arquivo de configuração não encontrado: {config_file}"
            )
            print(f"   Diretório atual: {os.getcwd()}")
            sys.exit(1)

        # Carregar e processar a configuração
        config = GRIPPConfig.from_json(config_file)

        # Exibir resumo da configuração carregada
        # print(config.summary())

        # 3: Obter parâmetros para a simulação a partir do JSON
        with open(config_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        param_list = data.get("param_list", [])
        init_vals = [p.get("init", 0.0) for p in param_list]

        # 4: Exibir resumo da configuração

        method = getattr(config, "sensitivity_method", "central")
        scale = getattr(config, "sensitivity_scale", "jacobian")
        ppdif = float(getattr(config, "ppdif", 1.0))

        print("\n" + "=" * 70)
        print(" " * 12 + "CALCULANDO COEFICIENTES DE SENSIBILIDADE")
        print("=" * 70)
        print("\n---INFORMAÇÕES DA AVALIAÇÃO---")
        print(f"   • Arquivo de configuração: {config_file}")
        print(f"   • Parâmetros a avaliar: {init_vals}")
        print(f"   • Método: {method}")
        print(f"   • Matriz: {scale}")
        print(f"   • PPDIF: {ppdif}%")
        print(f"   • Comando do modelo direto: {config.command}")
        print(f"   • Arquivo de resultado do modelo: {config.result}")
        print(f"   • Arquivo alvo: {config.target}")
        print(f"   • Nomes dos parâmetros: {config.parm_name}")
        print("-" * 70)

        # Verificar se arquivo alvo existe (necessário para gradient_cost)
        if not os.path.exists(config.target):
            print(f"\n❌ Erro: Arquivo alvo não encontrado: {config.target}")
            print("   Para calcular sensibilidade completa, é necessário um arquivo alvo.")
            sys.exit(1)

        # 5: Calcular sensibilidade

        method_norm = normalize_sensitivity_method(method)
        jac_method = "central" if method_norm == "gripp_r_method" else method_norm

        print(f"\nCalculando sensibilidade: method={method} | matriz={scale} | ppdif={ppdif}%")

        J, y_ref = jacobian_y(
            config,
            init_vals,
            method=jac_method,
            step_percent=ppdif,
            return_y_ref=True,
        )
        g = gradient_cost(config, init_vals, jac=J, y=y_ref)
        S_dim = dimensionless_sensitivity(config, init_vals, jac=J, y=y_ref)
        S = sensitivity(config, init_vals)

        norms = np.linalg.norm(S, axis=0)
        theta0 = np.asarray(init_vals, dtype=float).reshape(-1)
        JTJ = S.T @ S
        sens_diag = np.diag(JTJ)
        sens_mod = theta0 * norms

        # 6: Salvar resultados em arquivos

        out_jac = importing_dir / "jacobian_y.txt"
        out_grad = importing_dir / "gradient_cost.txt"
        out_dim = importing_dir / "sens_dimensionless.txt"
        out_coef = importing_dir / "coeficientes_sensibilidade.txt"
        out_info = importing_dir / "sensibilidade_info.txt"

        np.savetxt(out_jac, J)
        np.savetxt(out_grad, g)
        np.savetxt(out_dim, S_dim)
        np.savetxt(out_coef, S)

        with open(out_info, "w", encoding="utf-8") as f:
            f.write("SENSIBILIDADE (resumo)\n")
            f.write(f"method={method} | scale={scale} | ppdif={ppdif}%\n")
            f.write(f"Dimensões (y): {J.shape[0]} observações | Parâmetros: {J.shape[1]}\n")
            f.write("Normas das colunas (importância relativa):\n")
            names = list(getattr(config, "parm_name", []))
            for i, name in enumerate(names):
                f.write(f"  ||∂f/∂{name}|| = {norms[i]:.6e}\n")

            f.write("\nCoeficientes modificados de sensibilidade:\n")
            for i, name in enumerate(names):
                f.write(f"  {name}·||∂f/∂{name}|| = {sens_mod[i]:.6e}\n")

            f.write("\nDiagonal de SᵀS (coeficientes c_i):\n")
            for i, name in enumerate(names):
                f.write(f"  (SᵀS)_{{{name},{name}}} = {sens_diag[i]:.6e}\n")
            f.write("\nArquivos gerados:\n")
            f.write(f"  {out_jac.name}\n")
            f.write(f"  {out_grad.name}\n")
            f.write(f"  {out_dim.name}\n")
            f.write(f"  {out_coef.name}\n")
            f.write(f"  {out_info.name}\n")

        # 7: Apresentar dados no console

        print("\n📊 COEFICIENTES DE SENSIBILIDADE")
        print(f"   Dimensões: {S.shape[0]} observações × {S.shape[1]} parâmetros estimáveis")
        print("   Normas das colunas (importância relativa):")
        for i, name in enumerate(getattr(config, "parm_name", [])):
            print(f"   ‖∂f/∂{name}‖ = {norms[i]:.6e}")
        print("   Coeficientes Modificados de Sensibilidade:")
        for i, name in enumerate(getattr(config, "parm_name", [])):
            print(f"   {name}.‖∂f/∂{name}‖ = {sens_mod[i]:.6e}")

        print("\nArquivos gerados:")
        print(f"  - {out_jac}")
        print(f"  - {out_grad}")
        print(f"  - {out_dim}")
        print(f"  - {out_coef}")
        print(f"  - {out_info}")

    finally:
        # Restaurar diretório original
        os.chdir(original_dir)


if __name__ == "__main__":
    """
    Este é o ponto de entrada do script.

    Ao executar:
        python sensitivity.py

    ou

        python -m gripp_py.examples.importing.sensitivity

    A função main() será executada, disparando todo o processo de cálculo
    dos coeficientes de sensibilidade.
    """
    main()
