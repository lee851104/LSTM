"""把 reports/<資料夾>/ 底下各實驗的 summary.csv 併成一張比較表。用法：python compare.py reports/us"""
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/us")
rows = []
for d in sorted(p for p in root.iterdir() if (p / "summary.csv").exists()):
    s = pd.read_csv(d / "summary.csv", index_col=0)
    bh = s.iloc[0]["timing_sharpe"]
    for m, r in s.iloc[1:].iterrows():
        rows.append({"實驗": d.name, "模型": m, "AUC": r.auc, "準確率": r.accuracy,
                     "多數類": r.acc_majority, "LogLoss差": r.logloss - r.logloss_const,
                     "跨股IC": r.ic_mean, "IC_t": r.ic_t_nw, "時序IC": r.ts_ic_mean,
                     "擇時Sharpe": r.timing_sharpe, "B&H Sharpe": bh, "隨機p": r.perm_p,
                     "多空Sharpe": r.ls_sharpe, "多空未扣成本": r.ls_gross_sharpe})
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t.round(4).to_string(index=False))
t.to_csv(root / "comparison.csv", index=False, encoding="utf-8-sig")
