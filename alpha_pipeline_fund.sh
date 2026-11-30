#!/bin/bash
# 修正多類股市值後：重建財報因子 → 重跑財報網格 → 組合模型（含雜訊基準）→ 組合方式 → 最終報告
set -e
PY=.venv/Scripts/python
$PY -m kline.fund_factors
./alpha_grid_fund.sh
$PY alpha_ensemble.py --null 200
EN=$($PY -c "import pandas as pd; t=pd.read_csv('reports/alpha/_ensemble/ensembles.csv'); print(t.sort_values('dev_ic_t',ascending=False).iloc[0]['組合'])")
echo "選定組合 $EN"
$PY alpha_portfolio.py --pred reports/alpha/_ensemble/pred_$EN.parquet
$PY alpha_final.py > reports/alpha/_ensemble/final.log
echo PIPELINE_DONE
