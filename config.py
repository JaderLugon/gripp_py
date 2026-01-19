# config.py
import os

class GRIPPConfig:
    def __init__(self):
        self.file_name = []
        self.folder_name = []
        self.parm_name = []
        self.line_number = []
        self.parm_type = []
        self.parm_vector = []
        self.parm_min = []
        self.parm_max = []
        self.attrib_str = " = "
        self.isitPy = False      # ← agora é isitPy!
        self.command = ""
        self.command_folder = "wd"
        self.result = ""
        self.result_folder = "wd"
        self.target = ""
        self.target_folder = "wd"
        self.solver = "scipy"
        self.control = {}
        self.ppdif = 1.0