"""

EXEMPLO DE IMPORTAÇÃO: Calculando Função de Custo com gripp_py

Este script demonstra como usar a biblioteca gripp_py para calcular a função de custo
por meio de importação. É um exemplo didático que mostra:

    1. Como carregar configuração de um arquivo JSON
    2. Como criar um objeto GRIPPConfig
    3. Como executar a função 'cost' para avaliar parâmetros
    4. Como salvar os resultados em arquivos

CONCEITOS PRINCIPAIS:
    - GRIPPConfig: Objeto que armazena toda configuração do modelo
    - Configuração JSON: Define parâmetros, limites, comando do modelo, etc.
    - cost(): Função que calcula a soma dos quadrados dos resíduos

USO:
    python cost.py
"""

import os
import sys
import json
import numpy as np
from pathlib import Path

# Função de custo
from gripp_py.cost import cost

# Classe que armazena toda a configuração do problema
from gripp_py.config import GRIPPConfig


def main():
    """
    Função principal que demonstra o fluxo completo de cálculo da função de custo.

    FLUXO:
     1. Encontrar arquivos de configuração e modelos
     2. Carregar configuração do JSON
     3. Definir parâmetros para avaliação
     4. Chamar função 'cost' para calcular o custo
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

        print("\n" + "=" * 70)
        print(" " * 15 + "CALCULANDO FUNÇÃO DE CUSTO VIA IMPORTAÇÃO")
        print("=" * 70)
        print("\n---INFORMAÇÕES DA AVALIAÇÃO---")
        print(f"   • Arquivo de configuração: {config_file}")
        print(f"   • Parâmetros a avaliar: {init_vals}")
        print(f"   • Comando do modelo direto: {config.command}")
        print(f"   • Arquivo de resultado do modelo: {config.result}")
        print(f"   • Arquivo alvo: {config.target}")
        print(f"   • Nomes dos parâmetros: {config.parm_name}")
        print("-" * 70)

        # Verificar se arquivo alvo existe
        if not os.path.exists(config.target):
            print(f"\n❌ Erro: Arquivo alvo não encontrado: {config.target}")
            print("   Para calcular o custo, é necessário um arquivo alvo.")
            print("   Sugestão: gere o alvo com o synthetic.py e copie para este diretório.")
            sys.exit(1)

        # 5: Calcular a função de custo

        print("\nCalculando função de custo...\n")

        # Desabilitar verbose para não poluir a saída
        config.verbose = False

        # A função cost faz:
        #   1. Muda os parâmetros do modelo para init_vals
        #   2. Executa o modelo direto (comando especificado em config.command)
        #   3. Lê o resultado do modelo (arquivo especificado em config.result)
        #   4. Lê o alvo (arquivo especificado em config.target)
        #   5. Calcula soma dos quadrados dos resíduos
        cost_value = cost(init_vals, config)

        # 6: Apresentar resultados

        print("\nRESULTADO DO CÁLCULO")
        print(f"   • Custo: {cost_value:.6e}")
        print(f"   • Parâmetros usados: {init_vals}")

        # 7: Salvar resultado em arquivo

        output_filename = "custo_importacao.txt"
        output_file = importing_dir / output_filename

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("RESULTADO DO CÁLCULO DA FUNÇÃO DE CUSTO\n\n")
            f.write(f"Arquivo de configuração: {config_file}\n")
            f.write(f"Comando do modelo direto: {config.command}\n")
            f.write(f"Arquivo de resultado: {config.result}\n")
            f.write(f"Arquivo alvo: {config.target}\n\n")
            f.write(f"Parâmetros usados: {init_vals}\n")
            f.write(f"Custo: {cost_value:.6e}\n")

        print("\nRESULTADO SALVO EM:")
        print(f"   → {output_file}")
        print("\nPROCESSO CONCLUÍDO COM SUCESSO!")

    finally:
        # Restaurar diretório original
        os.chdir(original_dir)


if __name__ == "__main__":
    """
    Este é o ponto de entrada do script.

    Ao executar:
        python cost.py

    ou

        python -m gripp_py.examples.importing.cost

    A função main() será executada, disparando todo o processo de cálculo
    da função de custo.
    """
    main()
