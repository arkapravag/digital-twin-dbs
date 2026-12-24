until grep -q ALLDONE results/rest2.log; do sleep 5; done
python3 scripts/07_dbs.py cma; python3 scripts/08_closed_loop_demo.py polished
echo ALLDONE3
