#!/bin/bash
# seed bagging：每個週期開發期 IC 前 3 名，各再跑 4 個種子（只依開發期排名挑選）
PY=.venv/Scripts/python
run() { $PY alpha_experiment.py --features $1 --target $2 --model lgbm --horizon $3 --trees 300 --leaves 15 --min-leaf 5000 --seed $4; }
for S in 1 2 3 4; do
  for c in "kline cls 60" "kline sect 60" "all cls 60" "factor rank 5" "factor sect 5" "factor cls 5" "factor rank 20" "factor cls 20" "factor sect 20"; do
    run $c $S
  done
done
echo SEEDS_DONE
