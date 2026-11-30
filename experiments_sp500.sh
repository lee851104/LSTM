#!/bin/sh
# 擴大股票池 + PCA 對照實驗（LightGBM / Logistic；神經網路在 CPU 上跑 300 萬筆太慢）
cd "$(dirname "$0")"
PY=.venv/Scripts/python
C="-u run.py --market us --models logreg,lgbm --perm 100 --horizon 5 --xs-rank"
$PY $C --target pca                          --out reports/us/e7_pca5_xs            > reports/us/e7.log 2>&1
$PY $C --target rel --universe sp500         --out reports/sp500/s1_rel5_xs         > reports/sp500_s1.log 2>&1
$PY $C --target pca --universe sp500         --out reports/sp500/s2_pca5_xs         > reports/sp500_s2.log 2>&1
$PY $C --target rel --universe sp500 --pca-feats 20 --out reports/sp500/s3_rel5_xs_pcafeat > reports/sp500_s3.log 2>&1
$PY -u research_existing.py reports/sp500/s1_rel5_xs > reports/sp500_research_s1.log 2>&1
cp reports/us/research/report.md reports/sp500/research_s1.md
$PY -u research_existing.py reports/sp500/s2_pca5_xs > reports/sp500_research_s2.log 2>&1
cp reports/us/research/report.md reports/sp500/research_s2.md
$PY -u research_existing.py reports/us/e4_rel5_xs reports/us/e4_rel5_xs_nn > /dev/null 2>&1
echo ALL_DONE
