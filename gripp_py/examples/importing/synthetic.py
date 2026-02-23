"""

EXEMPLO DE IMPORTAÇÃO: Gerando Dados Sintéticos com gripp_py

Este script demonstra como usar a biblioteca gripp_py para gerar dados sintéticos
por meio de importação. É um exemplo didático que mostra:

    1. Como carregar configuração de um arquivo JSON
    2. Como criar um objeto GRIPPConfig
    3. Como executar a função 'synthetic' para gerar dados com ruído
    4. Como salvar os resultados em arquivos

CONCEITOS PRINCIPAIS:
    - GRIPPConfig: Objeto que armazena toda configuração do modelo
    - Configuração JSON: Define parâmetros, limites, comando do modelo, etc.
    - synthetic(): Função que gera dados sintéticos aplicando ruído gaussiano

USO:
    python synthetic.py
"""

import os
import sys
import numpy as np
from pathlib import Path

# Função principal que gera dados sintéticos
from gripp_py.synthetic import synthetic

# Classe que armazena toda a configuração do problema
from gripp_py.config import GRIPPConfig


def main():
    """
    Função principal que demonstra o fluxo completo de geração de dados sintéticos.

    FLUXO:
     1. Encontrar arquivos de configuração e modelos
     2. Carregar configuração do JSON
     3. Definir parâmetros verdadeiros e desvio de ruído
     4. Chamar função 'synthetic' para gerar dados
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

        config_file_external = "gripp_config_teste_2.json"
        config_file = config_file_external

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

        # 3: Obter parâmetros para a simulação a partir da configuração

        # Valores "verdadeiros" dos parâmetros (carregados do JSON)
        # Esses valores serão usados para gerar dados sintéticos realistas
        true_vals = config.true_params

        # Nível de ruído (carregado do JSON e já convertido para decimal)
        # O ruído será aleatório, com distribuição normal N(0, sigma)
        sigma = config.sigma

        # 4: Exibir resumo da configuração

        print("\n" + "=" * 70)
        print(" " * 15 + "GERANDO DADOS SINTÉTICOS VIA IMPORTAÇÃO")
        print("=" * 70)
        print("\n---INFORMAÇÕES DA SIMULAÇÃO---")
        print(f"   • Arquivo de configuração: {config_file}")
        print(f"   • Parâmetros verdadeiros: {true_vals}")
        print(f"   • Nível de ruído: {sigma * 100:.1f}%")
        print(f"   • Comando do modelo direto: {config.command}")
        print(f"   • Arquivo de resultado do modelo: {config.result}")
        print(f"   • Nomes dos parâmetros: {config.parm_name}")
        print("-" * 70)

        # 5: Executar a função synthetic para gerar dados

        print("\nGerando dados sintéticos...\n")

        # A função synthetic faz:
        #   1. Muda os parâmetros do modelo para true_vals
        #   2. Executa o modelo direto (comando especificado em config.command)
        #   3. Lê o resultado do modelo (arquivo especificado em config.result)
        #   4. Adiciona ruído gaussiano com desvio padrão sigma
        synthetic_data = synthetic(config, true_vals, sigma)

        # 6: Apresentar estatísticas dos dados gerados

        print("\nDados sintéticos gerados com sucesso!")
        print("\nESTATÍSTICAS DOS DADOS:")
        print(f"   • Número de observações: {len(synthetic_data)}")
        print(f"   • Forma dos dados: {synthetic_data.shape}")
        print(f"   • Primeiros 5 valores: {synthetic_data[:5]}")
        print(f"   • Últimos 5 valores: {synthetic_data[-5:]}")
        print(f"   • Média: {np.mean(synthetic_data):.4f}")
        print(f"   • Desvio padrão: {np.std(synthetic_data):.4f}")
        print(f"   • Mínimo: {np.min(synthetic_data):.4f}")
        print(f"   • Máximo: {np.max(synthetic_data):.4f}")

        # 7: Salvar dados sintéticos em arquivo

        # Caminho completo do arquivo de saída
        synthetic_filename = "alvo_sintetico_importacao.txt"
        output_file = importing_dir / synthetic_filename

        # Salvar dados em formato texto
        np.savetxt(output_file, synthetic_data, fmt="%.6f")
        print("\nDADOS SALVOS EM:")
        print(f"   → {output_file}")

        # 8: Salvar metadados em arquivo de informações

        # Caminho do arquivo de metadados
        synthetic_info_filename = "dados_sinteticos_importacao_info.txt"
        info_file = importing_dir / synthetic_info_filename

        # Escrever informações detalhadas sobre a geração dos dados
        with open(info_file, "w", encoding="utf-8") as f:
            f.write("---DADOS SINTÉTICOS---\n\n")

            f.write("---CONFIGURAÇÃO DA SIMULAÇÃO---\n")
            f.write(f"   • Arquivo de configuração: {config_file}\n")
            f.write(f"   • Parâmetros verdadeiros: {true_vals}\n")
            f.write(f"   • Desvio do ruído: {sigma * 100:.2f}%\n")
            f.write(f"   • Comando do modelo direto: {config.command}\n")
            f.write(f"   • Arquivo de resultado do modelo: {config.result}\n\n")

            f.write("---INFORMAÇÕES SOBRE OS DADOS---\n")
            f.write(f"   • Nomes dos parâmetros: {config.parm_name}\n")
            f.write(f"   • Número de observações: {len(synthetic_data)}\n")
            f.write(f"   • Forma dos dados: {synthetic_data.shape}\n\n")

            f.write("---ESTATÍSTICAS---\n")
            f.write(f"   • Primeiros valores: {synthetic_data[:5]}\n")
            f.write(f"   • Últimos valores: {synthetic_data[-5:]}\n")
            f.write(f"   • Média dos dados: {np.mean(synthetic_data):.6f}\n")
            f.write(f"   • Desvio padrão: {np.std(synthetic_data):.6f}\n")
            f.write(f"   • Mínimo: {np.min(synthetic_data):.6f}\n")
            f.write(f"   • Máximo: {np.max(synthetic_data):.6f}\n\n")

            f.write("---ARQUIVOS GERADOS---\n")
            f.write(f"   • Dados: {output_file.name}\n")
            f.write(f"   • Metadados: {info_file.name}\n")

        print(f"   → {info_file}")
        print("\nPROCESSO CONCLUÍDO COM SUCESSO!")

    finally:
        # Restaurar diretório original
        os.chdir(original_dir)


if __name__ == "__main__":
    """
    Este é o ponto de entrada do script.

    Ao executar:
        python synthetic.py

    ou

        python -m gripp_py.examples.importing.synthetic

    A função main() será executada, disparando todo o processo de geração
    de dados sintéticos.
    """
    main()
