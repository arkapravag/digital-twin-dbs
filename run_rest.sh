export OMP_NUM_THREADS=1
python3 scripts/06_fit_cma.py cma --gens 30 && python3 scripts/05_validate.py cma
unset OMP_NUM_THREADS
python3 scripts/04_fit.py noise0 --noise0 --rounds 5 && python3 scripts/05_validate.py noise0
python3 scripts/04_fit.py nomed --nomed --rounds 5 && python3 scripts/05_validate.py nomed
echo ALLDONE
