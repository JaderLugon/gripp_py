@echo off
python gripp_cli.py --mode cost ^
       --n-params 3 ^
       --files input.txt input.txt input.txt ^
       --names A B C ^
       --init-vals 0.5 1.0 40.0 ^
       --min-vals 0.0 0.0 0.0 ^
       --max-vals 2.0 5.0 100.0 ^
       --command "python direct_model_1.py" > log_custo.txt

echo.
echo Script finalizado.
echo Arquivos gerados:
echo   - custo.txt
echo   - log_custo.txt
echo.
pause