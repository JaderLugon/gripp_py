# config.py
import json
from typing import List, Dict, Any


class GRIPPConfig:
    """
    Configuração centralizada para o GRIPP (General Inverse Problem Platform).

    Esta classe armazena toda a informação necessária para executar problemas inversos:
    - Dados dos parâmetros a estimar (nomes, limites, arquivos, índices)
    - Configuração de execução (comando do modelo, arquivos de entrada/saída)
    - Controles do solver e sensibilidade

    INVARIANTES (devem ser mantidos):
    - len(file_name) == len(parm_name) == len(parm_min) == len(parm_max) == n_params
    - Todas as listas de parâmetros devem ter o mesmo comprimento
    - command, result, target não devem estar vazios durante execução

    ATRIBUTOS DE PARÂMETROS (arrays com 1 entrada por parâmetro):
        file_name: nomes dos arquivos de entrada (ex: ["input.txt", "input.txt"])
        folder_name: pastas onde os arquivos estão (ex: ["wd", "wd"])
        parm_name: identificadores dos parâmetros (ex: ["A", "B"])
        line_number: número da linha no arquivo (1-based)
        parm_type: tipo de parâmetro (1=palavra-chave, 2=número de linha)
        is_vector: bool - se é um vetor ou escalar
        attrib_str: separador de atribuição (ex: " = ")
        vector_sep: separador de elementos em vetores (ex: ";", ",")
        parm_vector: índice do elemento no vetor (1-based)
        parm_min: valor mínimo permitido para cada parâmetro
        parm_max: valor máximo permitido para cada parâmetro

    ATRIBUTOS DE EXECUÇÃO:
        command: comando para executar modelo direto (ex: "python direct_model.py")
        result: arquivo com saída do modelo direto (ex: "result.dat")
        target: arquivo com dados observados/alvo (ex: "alvo.txt")
        command_folder, result_folder, target_folder: pastas para esses arquivos

    ATRIBUTOS DE SOLVER/CONTROLE:
        solver: tipo de solver ("scipy", "cmaes", etc)
        control: dicionário com parâmetros específicos do solver
        ppdif: perturbação em % para calcular sensibilidade (ex: 1.0 = 1%)
        sensitivity_method: "central", "forward", "backward", "gripp_r_method"
        sensitivity_scale: "jacobian", "range", "dimensionless"
        verbose: bool - exibir mensagens de debug
        preserve_originals: bool - manter backup dos arquivos originais
    """

    def __init__(self):
        # Parameter-to-file mapping (same length lists)
        self.file_name: List[str] = []
        self.folder_name: List[str] = []
        self.parm_name: List[str] = []
        self.line_number: List[int] = []
        self.parm_type: List[int] = []  # 1 = palavra-chave, 2 = linha
        self.is_vector: List[bool] = []  # bool per parameter
        self.attrib_str: List[str] = (
            []
        )  # assignment separator per parameter (e.g. " = ")
        self.vector_sep: List[str] = (
            []
        )  # vector separator per parameter (e.g. ";", ",")
        self.parm_vector: List[int] = []  # 1-based vector index per parameter
        self.parm_min: List[float] = []
        self.parm_max: List[float] = []

        # Execution / IO
        self.isitPy: bool = False  # keep naming used across the project
        self.command: str = ""
        self.command_folder: str = "wd"
        self.result: str = ""
        self.result_folder: str = "wd"
        self.target: str = ""
        self.target_folder: str = "wd"

        # Solver / controls
        self.solver: str = "scipy"
        self.control: Dict[str, Any] = {}
        self.ppdif: float = 1.0

        # Sensibilidade (matriz/Jacobiano)
        # method: 'central' | 'forward' | 'backward'
        # scale : 'raw' | 'range' | 'dimensionless'
        self.sensitivity_method: str = "central"
        # Nome correto: Jacobiano dy/dθ (dividido pelo passo real). Mantém compatibilidade com 'raw'.
        self.sensitivity_scale: str = "jacobian"

        # Quality of life
        self.verbose: bool = True
        self.preserve_originals: bool = True

        # Synthetic data generation (opcional)
        self.true_params: List[float] = (
            []
        )  # Parâmetros verdadeiros para geração de dados sintéticos
        self.sigma: float = (
            0.0  # Nível de ruído para geração de dados sintéticos
        )

    @classmethod
    def from_json(cls, config_file: str) -> "GRIPPConfig":
        """
        Cria uma instância de GRIPPConfig a partir de um arquivo JSON.

        Este arquivo JSON contém todas as informações necessárias para executar
        o modelo, incluindo: nomes dos parâmetros, limites, arquivos de entrada,
        comando para executar o modelo direto, etc.

        Estrutura esperada do JSON:
        {
            "param_list": [
                {"file": "input.txt", "name": "A", "min": 0.0, "max": 2.0, ...},
                ...
            ],
            "main_values": {
                "-COMMAND-": "python direct_model_1.py",
                "-RESULT-": "result.dat",
                "-TARGET-": "alvo.txt",
                ...
            }
        }

        Args:
            config_file (str): Caminho para o arquivo JSON com a configuração

        Returns:
            GRIPPConfig: Objeto completamente configurado e pronto para uso

        Raises:
            FileNotFoundError: Se o arquivo JSON não existir
            json.JSONDecodeError: Se o arquivo JSON for inválido

        Exemplo:
            config = GRIPPConfig.from_json("config.json")
            print(config.summary())
        """
        # Lê o arquivo JSON
        with open(config_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        config = cls()
        param_list = data.get("param_list", [])

        # --- Preenche os atributos de parâmetros da configuração ---

        # Nome do arquivo onde cada parâmetro será modificado
        config.file_name = [p["file"] for p in param_list]

        # Pasta onde os arquivos estão (usa "wd" = working directory)
        config.folder_name = ["wd"] * len(param_list)

        # Nome identificador de cada parâmetro (ex: "A", "B", "C")
        config.parm_name = [p["name"] for p in param_list]

        # Número da linha do arquivo onde cada parâmetro será modificado
        config.line_number = [p.get("line", 1) for p in param_list]

        # Tipo de parâmetro: 1 = Palavra-chave, 2 = Linha específica
        config.parm_type = [
            1 if p.get("mode", "Palavra-chave") == "Palavra-chave" else 2
            for p in param_list
        ]

        # Se o parâmetro é um vetor (True) ou escalar (False)
        config.is_vector = [p.get("is_vector", False) for p in param_list]

        # Separador de atribuição (ex: " = ", " = ", etc)
        config.attrib_str = [
            p.get("assign_separator", " = ") for p in param_list
        ]

        # Separador para elementos de vetores (ex: ";", ",")
        config.vector_sep = [p.get("vector_separator", ";") for p in param_list]

        # Índice do parâmetro se for vetor (1-based)
        config.parm_vector = [p.get("vector_index", 1) for p in param_list]

        # Valor mínimo permitido para cada parâmetro
        config.parm_min = [p.get("min", 0.0) for p in param_list]

        # Valor máximo permitido para cada parâmetro
        config.parm_max = [p.get("max", 1.0) for p in param_list]

        # --- Preenche valores principais da configuração ---

        main_values = data.get("main_values", {})

        # Comando para executar o modelo direto (ex: "python direct_model.py")
        config.command = main_values.get(
            "-COMMAND-", "python direct_model_1.py"
        )

        # Nome do arquivo onde o modelo salva os resultados
        config.result = main_values.get("-RESULT-", "result.dat")

        # Nome do arquivo com os dados observados (alvo)
        config.target = main_values.get("-TARGET-", "alvo.txt")

        # Perturbação percentual para calcular a sensibilidade
        config.ppdif = float(main_values.get("-PPDIF-", 1.0))

        # Solver e configuração
        config.solver = main_values.get("-SOLVER-", "scipy")

        # Configuração do solver (JSON string que será parseado)
        solver_config_str = main_values.get("-SOLVER_CONFIG-", "")
        if solver_config_str:
            try:
                import json as _json

                config.control = _json.loads(solver_config_str)
            except:
                config.control = {}

        # Parâmetros verdadeiros para geração de dados sintéticos (opcional)
        true_parms_str = main_values.get("-TRUE_PARMS-", "")
        if true_parms_str:
            config.true_params = [
                float(x.strip()) for x in true_parms_str.split(",")
            ]

        # Nível de ruído para geração de dados sintéticos (opcional)
        sigma_str = main_values.get("-SIGMA-", "")
        if sigma_str:
            config.sigma = (
                float(sigma_str) / 100.0
            )  # Converte de % para decimal

        # Modo verbose: exibe mensagens de debug durante execução
        config.verbose = True

        return config

    def summary(self) -> str:
        """
        Retorna um resumo textual da configuração (para logs/debug).

        Retorna:
            str: Texto formatado com as principais informações

        Exemplo:
            print(config.summary())
        """
        lines = []
        lines.append("=" * 70)
        lines.append("CONFIGURAÇÃO DO GRIPP")
        lines.append("=" * 70)

        lines.append("\nPARÂMETROS:")
        for i, name in enumerate(self.parm_name):
            lines.append(
                f"  {i+1}. {name}: [{self.parm_min[i]}, {self.parm_max[i]}] "
                f"(arquivo: {self.file_name[i]})"
            )

        lines.append("\nEXECUÇÃO:")
        lines.append(f"  Comando: {self.command}")
        lines.append(f"  Resultado: {self.result}")
        lines.append(f"  Alvo: {self.target}")

        lines.append("\nSOLVER:")
        lines.append(f"  Tipo: {self.solver}")
        lines.append(f"  Controle: {self.control}")

        lines.append("\nSENSIBILIDADE:")
        lines.append(f"  Método: {self.sensitivity_method}")
        lines.append(f"  Escala: {self.sensitivity_scale}")
        lines.append(f"  PPDIF: {self.ppdif}%")

        lines.append("=" * 70)

        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """
        Converte a configuração para um dicionário (útil para JSON).

        Retorna:
            dict: Dicionário com todos os atributos públicos
        """
        return {
            "file_name": self.file_name,
            "folder_name": self.folder_name,
            "parm_name": self.parm_name,
            "line_number": self.line_number,
            "parm_type": self.parm_type,
            "is_vector": self.is_vector,
            "attrib_str": self.attrib_str,
            "vector_sep": self.vector_sep,
            "parm_vector": self.parm_vector,
            "parm_min": self.parm_min,
            "parm_max": self.parm_max,
            "command": self.command,
            "command_folder": self.command_folder,
            "result": self.result,
            "result_folder": self.result_folder,
            "target": self.target,
            "target_folder": self.target_folder,
            "solver": self.solver,
            "control": self.control,
            "ppdif": self.ppdif,
            "sensitivity_method": self.sensitivity_method,
            "sensitivity_scale": self.sensitivity_scale,
            "verbose": self.verbose,
            "preserve_originals": self.preserve_originals,
        }
