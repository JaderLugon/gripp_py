# gripp_py - General Inverse Problem Platform (Python)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-%20%20GNU%20GPLv3%20-green?style=plastic)]([https://www.python.org/](https://www.gnu.org/licenses/gpl-3.0.en.html))

Uma implementação em Python da plataforma **GRIPP** (General Inverse Problem Platform), originalmente desenvolvida em R por **Jader Lugon Junior** e **Antônio José Silva Neto**.
Agora oferece uma interface gráfica e diferentes métodos para solução de problemas inversos.

## 📌 Descrição

O `gripp_py` é uma **plataforma genérica para resolver problemas inversos** que permite:

- Estimar parâmetros de **qualquer modelo direto** (escrito em qualquer linguagem)
- Comparar diferentes **algoritmos de otimização avançados**
- Gerar **dados sintéticos** com ruído controlado
- Calcular a **matriz de sensibilidade**
- Garantir **reprodutibilidade** através de arquivos de configuração JSON

## 🚀 Funcionalidades

- **Interface gráfica intuitiva** com FreeSimpleGUI
- **Múltiplos solvers**: L-BFGS-B, Dual Annealing, Levenberg-Marquardt, CMA-ES, Differential Evolution, PSO, Luus-Jaakola
- **Configuração avançada** por solver através de parâmetros JSON
- **Carregamento/Salvamento** de configurações completas
- **Compatibilidade total** com modelos externos via arquivos ASCII
- **Navegação não destrutiva** entre telas de configuração

## License
This project is open source. Please check with the authors for specific license terms.

## 📦 Instalação

```bash
# Clonar o repositório
git clone https://github.com/jaderlugon/gripp_py.git
cd gripp_py

# Instalar dependências

pip install FreeSimpleGUI cma pyswarm scipy numpy


