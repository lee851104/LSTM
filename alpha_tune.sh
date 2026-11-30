#!/bin/sh
# 開發期調參（2010–2017 的 4 個 fold）：樹數 / 葉數 / 正則化 / 大盤特徵。保留期不碰。
cd "$(dirname "$0")"
PY=".venv/Scripts/python -X utf8 -u alpha_experiment.py --dev-only --features all --target rank --horizon 20"
$PY --model ridge --tag _r
$PY --trees 300  --leaves 15 --min-leaf 5000 --tag _t300l15
$PY --trees 1000 --leaves 15 --min-leaf 5000 --tag _t1000l15
$PY --trees 300  --leaves 63 --min-leaf 2000 --tag _t300l63
$PY --trees 300  --leaves 15 --min-leaf 5000 --no-mkt --tag _t300l15nomkt
$PY --trees 1000 --leaves 7  --min-leaf 10000 --no-mkt --tag _t1000l7nomkt
$PY --trees 300  --leaves 15 --min-leaf 5000 --no-mkt --lr 0.05 --tag _t300l15nomkt_lr05
echo TUNE_DONE
