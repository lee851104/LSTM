#!/bin/sh
# 第一輪網格：特徵 × 目標 × 週期（LightGBM）＋ ridge 線性對照。挑選只看開發期（2010–2017）。
cd "$(dirname "$0")"
PY=".venv/Scripts/python -X utf8 -u alpha_experiment.py"
for H in 20 5 60; do
  for F in all factor kline; do
    for T in rank cls radj sect lrank; do
      [ -f reports/alpha/${F}_${T}_lgbm_h${H}/result.json ] || $PY --features $F --target $T --model lgbm --horizon $H --trees 300 --leaves 15 --min-leaf 5000
    done
    [ -f reports/alpha/${F}_rank_ridge_h${H}/result.json ] || $PY --features $F --target rank --model ridge --horizon $H
  done
done
$PY --features all --target rank --model lgbm --horizon 20 --trees 300 --leaves 15 --min-leaf 5000 --shuffle
$PY --summary
echo GRID_DONE
