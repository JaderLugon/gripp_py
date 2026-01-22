@echo off
python gripp_cli.py --mode synthetic ^
                    --n-params 3 ^
                    --files input.txt input.txt input.txt ^
                    --names A B C ^
                    --init-vals 0.5 1.0 40.0 ^
                    --min-vals 0.0 0.0 0.0 ^
                    --max-vals 2.0 5.0 100.0 ^
                    --true-vals 1.0 3.0 50.0 ^
                    --sigma 0.02 ^
                    --command "python direct_model_1.py" > log_sintetico.txt

echo.
echo Script finalizado.
echo Arquivos gerados:
echo   - alvo_sintetico.txt
echo   - dados_sinteticos_info.txt  
echo   - log_sintetico.txt
echo.
pause