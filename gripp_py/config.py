# config.py
import os

class GRIPPConfig:
    def __init__(self):
        # Parameter-to-file mapping (same length lists)
        self.file_name = []
        self.folder_name = []
        self.parm_name = []
        self.line_number = []
        self.parm_type = []          # 1 = palavra-chave, 2 = linha
        self.is_vector = []          # bool per parameter
        self.attrib_str = []         # assignment separator per parameter (e.g. " = ")
        self.vector_sep = []         # vector separator per parameter (e.g. ";", ",")
        self.parm_vector = []        # 1-based vector index per parameter
        self.parm_min = []
        self.parm_max = []

        # Execution / IO
        self.isitPy = False          # keep naming used across the project
        self.command = ""
        self.command_folder = "wd"
        self.result = ""
        self.result_folder = "wd"
        self.target = ""
        self.target_folder = "wd"

        # Solver / controls
        self.solver = "scipy"
        self.control = {}
        self.ppdif = 1.0

        # Sensibilidade (matriz/Jacobiano)
        # method: 'central' | 'forward' | 'backward'
        # scale : 'raw' | 'range' | 'dimensionless'
        self.sensitivity_method = 'central'
        # Nome correto: Jacobiano dy/dθ (dividido pelo passo real). Mantém compatibilidade com 'raw'.
        self.sensitivity_scale = 'jacobian'

        # Quality of life
        self.verbose = True
        self.preserve_originals = True