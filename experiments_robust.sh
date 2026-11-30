#!/bin/sh
# 防漏檢查（第一組）＋第二組變化版，全部在 S&P 500 上跑，最後做多重檢定與總比較。
cd "$(dirname "$0")"
PY=.venv/Scripts/python
O=reports/robust
mkdir -p $O
C="-u run.py --market us --universe sp500 --xs-rank --perm 20"
run() { name=$1; shift; echo "== $name $(date +%H:%M)"; $PY $C "$@" --out $O/$name > $O/$name.log 2>&1 || echo "!! $name 失敗"; }

run leak_placebo --models lgbm --target rel --placebo
run leak_lag1    --models lgbm --target rel --feat-shift 1
run leak_lead1   --models lgbm --target rel --feat-shift -1
run g_rank       --models lgbrank --target rel
run g_relsec     --models logreg,lgbm --target relsec
run g_peer       --models logreg,lgbm --target rel --peer-feats
run g_h20        --models logreg,lgbm --target rel --horizon 20

echo "== 多重檢定 $(date +%H:%M)"
$PY -u robustness.py mt > $O/mt.log 2>&1 || echo "!! 多重檢定失敗"
echo "== 總比較 $(date +%H:%M)"
$PY -u compare_variants.py > $O/compare.log 2>&1 || echo "!! 總比較失敗"
echo ALL_DONE $(date +%H:%M)
