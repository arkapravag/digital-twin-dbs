python3 scripts/05_validate.py noise0
python3 scripts/07_dbs.py cma
python3 scripts/05_validate.py main
python3 scripts/04_fit.py nomed --nomed --rounds 4 && python3 scripts/05_validate.py nomed
echo ALLDONE
