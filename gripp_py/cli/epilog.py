EPILOG = """

Parâmetros obrigatórios por modo:
  synthetic  : --n-params --files --init-vals --min-vals --max-vals --true-vals --sigma --command
  cost       : --n-params --files --init-vals --min-vals --max-vals --command
  sensitivity: --n-params --files --init-vals --min-vals --max-vals --command
  inverse    : --n-params --files --init-vals --min-vals --max-vals --command --solver

Exemplos rápidos (⚠️ execute dentro da pasta 'examples'. Se não tiver os arquivos, use --setup-examples):

1) Gerar dados sintéticos:
   gripp --mode synthetic --n-params 3 --files input.txt input.txt input.txt \
        --names A B C --init-vals 0.5 1.0 40.0 --min-vals 0.0 0.0 0.0 \
        --max-vals 2.0 5.0 100.0 --true-vals 1.0 3.0 50.0 --sigma 2.0 \
        --command "python direct_model_1.py"

2) Calcular custo:
   gripp --mode cost --n-params 3 --files input.txt input.txt input.txt \
        --names A B C --init-vals 0.5 1.0 40.0 --min-vals 0.0 0.0 0.0 \
        --max-vals 2.0 5.0 100.0 --command "python direct_model_1.py"

3) Coeficientes de sensibilidade:
   gripp --mode sensitivity --n-params 3 --files input.txt input.txt input.txt \
        --names A B C --init-vals 0.5 1.0 40.0 --min-vals 0.0 0.0 0.0 \
        --max-vals 2.0 5.0 100.0 --command "python direct_model_1.py"

4) Resolver problema inverso:
   gripp --mode inverse --n-params 3 --files input.txt input.txt input.txt \
        --names A B C --init-vals 0.5 1.0 40.0 --min-vals 0.0 0.0 0.0 \
        --max-vals 2.0 5.0 100.0 --command "python direct_model_1.py" \
        --solver "CMA-ES" --solver-config '{"maxfevals":500}'

5) Parâmetro vetorial (ex: coeficientes = 0.1, 7.0, 50.0):
   gripp --mode inverse --n-params 3 --files input_3.txt input_3.txt input_3.txt \
        --names coeficientes coeficientes coeficientes \
        --modes "Palavra-chave" "Palavra-chave" "Palavra-chave" \
        --is-vector true true true --assign-separators "=" "=" "=" \
        --vector-separators "," "," "," --vector-indices 1 2 3 \
        --init-vals 0.1 7.0 50.0 --min-vals 0.0 0.0 0.0 \
        --max-vals 1.0 10.0 100.0 --command "python direct_model_3.py"
"""