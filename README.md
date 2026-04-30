# gripp_py - General Inverse Problem Platform (Python)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-GPLv3-green)](LICENSE)

O **gripp_py** é uma implementação em Python da plataforma GRIPP (General Inverse Problem Platform), originalmente desenvolvida na linguagem R e que está disponível no CRAN (https://cran.r-project.org/web/packages/gripp/index.html).
Esta versão foi desenvolvida e aperfeiçoada por **Jader Lugon Junior**, **Rogério
Atem de Carvalho**, **Nikolas Gomes Silveira de Souza** e **Antônio José Silva Neto**, para ampliar a funcionalidade original oferecendo múltiplos métodos avançados para solução de problemas inversos, incluindo algoritmos evolucionários, métodos estocásticos e otimização global, mantendo a filosofia de interoperabilidade com modelos diretos externos através de arquivos ASCII. Agora oferece uma interface gráfica e diferentes métodos para solução de problemas inversos.

## 📌 Descrição

O `gripp_py` é uma **plataforma genérica para resolver problemas inversos** que permite:

- Estimar parâmetros de **qualquer modelo direto** (escrito em qualquer linguagem)
- Comparar diferentes **algoritmos de otimização avançados**
- Gerar **dados sintéticos** com ruído controlado
- Calcular os **coeficientes de sensibilidade**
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

## User Guide


### Build
To build the `gripp_py` package from source, you can use the following command:

```bash
python -m build
```

### Installation
To install the `gripp_py` package, you can use pip:

```bash
pip install gripp_py
```

### CLI
You can run the CLI version of the platform using the following command:

```bash
# Shows the help message with available options
gripp --help
```
```bash
# Create a folder (/examples) with example configuration files
gripp --setup-examples
```
⚠️ IMPORTANT: The example commands below assume you are running them from the `examples` folder created by the `--setup-examples` command. To navigate to the examples folder, use:
```bash
cd examples
```
#### Generate synthetic data with specific parameters and run the direct model
```bash
gripp --mode synthetic \
        --n-params 3 \
        --files input.txt input.txt input.txt \
        --names A B C \
        --init-vals 0.5 1.0 40.0 \
        --min-vals 0.0 0.0 0.0 \
        --max-vals 2.0 5.0 100.0 \
        --true-vals 1.0 3.0 50.0 \
        --sigma 2.0 \
        --command "python direct_model_1.py"
```
#### Calculate cost
```bash
gripp --mode cost \
        --n-params 3 \
        --files input.txt input.txt input.txt \
        --names A B C \
        --init-vals 0.5 1.0 40.0 \
        --min-vals 0.0 0.0 0.0 \
        --max-vals 2.0 5.0 100.0 \
        --command "python direct_model_1.py"
```
#### Calculate sensitivity coefficients
```bash
gripp --mode sensitivity \
        --n-params 3 \
        --files input.txt input.txt input.txt \
        --names A B C \
        --init-vals 0.5 1.0 40.0 \
        --min-vals 0.0 0.0 0.0 \
        --max-vals 2.0 5.0 100.0 \
        --command "python direct_model_1.py"
```
#### Solve inverse problem
```bash
gripp --mode inverse \
        --n-params 3 \
        --files input.txt input.txt input.txt \
        --names A B C \
        --init-vals 0.5 1.0 40.0 \
        --min-vals 0.0 0.0 0.0 \
        --max-vals 2.0 5.0 100.0 \
        --command "python direct_model_1.py" \
        --solver "CMA-ES" \
        --solver-config '{"maxfevals":500}'
```
### GUI
You can run the GUI version of the platform using the following command:

```bash
gripp-gui
```
## Development