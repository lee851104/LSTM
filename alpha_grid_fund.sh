#!/bin/bash
# 加入財報因子的網格（設定和原網格相同；lrank 之前無效，不再跑）
PY=.venv/Scripts/python
C="--trees 300 --leaves 15 --min-leaf 5000"
for H in 5 20 60; do
  for F in allf factorf fund; do
    for T in rank cls radj sect; do
      $PY alpha_experiment.py --features $F --target $T --model lgbm --horizon $H $C
    done
  done
  for F in allf factorf; do
    $PY alpha_experiment.py --features $F --target rank --model ridge --horizon $H
  done
done
$PY alpha_experiment.py --features allf --target rank --model lgbm --horizon 5 $C --shuffle
$PY alpha_experiment.py --summary
echo GRID_FUND_DONE
