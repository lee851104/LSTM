"""重建「最佳模型」：加入財報前的 E_h5_top5（事先固定規則挑出、保留期最好的組合）。

規則：週期 5 日的 LightGBM 設定中，特徵不含財報（排除 allf/factorf/fund），開發期 IC 前 5 名；
有 seed bagging 的設定先平均各種子，再把 5 個設定的每日跨股百分位等權平均。
輸出 reports/alpha/_best/pred.parquet、members.json、result.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from alpha_ensemble import config_signal, load_runs
from alpha_experiment import evaluate

ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "alpha" / "_best"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    base = runs[~runs["seed"]]
    fund = base["base"].str.split("_").str[0].isin(["allf", "factorf", "fund"])
    lg = base[(base["model"] == "lgbm") & (base["horizon"] == 5) & ~fund]
    members = lg.nlargest(5, "dev_ic")["base"].tolist()
    s = pd.concat([config_signal(m, runs, True) for m in members], axis=1).mean(axis=1).dropna()
    p = pd.read_parquet(ROOT / "data" / "alpha_panel.parquet", columns=["fwd_5", "fwd_20", "fwd_60", "trade_ret"])
    r, ic = evaluate(s, p, 5)
    s.rename("score").to_frame().to_parquet(OUT / "pred.parquet")
    ic.rename("ic").to_frame().to_parquet(OUT / "ic.parquet")
    json.dump(members, open(OUT / "members.json", "w"), indent=1)
    json.dump(r, open(OUT / "result.json", "w"), indent=1, default=float)
    print("成員：", members)
    print({k: round(v, 4) for k, v in r.items() if k != "yearly_ic"})
