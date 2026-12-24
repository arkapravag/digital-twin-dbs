until [ $(grep -c loss results/rest.log) -ge 20 ]; do sleep 5; done
pkill -f run_rest.sh; pkill -f 06_fit_cma.py; sleep 2
python3 scripts/05_validate.py cma
python3 scripts/06_fit_cma.py polished --gens 14 --warm main && python3 scripts/05_validate.py polished && python3 scripts/07_dbs.py polished
python3 scripts/04_fit.py noise0 --noise0 --rounds 5 && python3 scripts/05_validate.py noise0
python3 scripts/04_fit.py nomed --nomed --rounds 5 && python3 scripts/05_validate.py nomed
echo ALLDONE
