"""用已經跑好的樣本外預測（e4：美股 5 日相對強弱）做兩件事：
1. 已知因子檢查  2. 降低成本的調倉方式
用法：.venv\\Scripts\\python research_existing.py [報告資料夾...]
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from kline.data import load_universe
from kline.research import FACTOR_NAMES, buffered_long_short, factor_neutrality, known_factors

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = Path(os.environ.get("RESEARCH_OUT", ROOT / "reports" / "us" / "research"))
COST = 0.0005


def load_preds(dirs):
    parts = []
    for d in dirs:
        p = pd.read_csv(ROOT / d / "predictions.csv", parse_dates=["date"]).set_index(["date", "ticker"])
        parts.append(p.drop(columns=["y"], errors="ignore"))
    df = parts[0]
    for p in parts[1:]:
        df = df.join(p.drop(columns=["fwd_ret"]), how="outer")
    return df.sort_index()


def md(df, fmt="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r.values) + " |")
    return "\n".join(out)


def main():
    dirs = sys.argv[1:] or ["reports/us/e4_rel5_xs", "reports/us/e4_rel5_xs_nn"]
    OUT.mkdir(parents=True, exist_ok=True)
    pred = load_preds(dirs)
    models = [c for c in pred.columns if c != "fwd_ret"]
    tickers = sorted(pred.index.get_level_values("ticker").unique())
    raw = load_universe(tickers, "2000-01-01", ROOT / "data" / "raw")
    print("計算已知因子…", flush=True)
    fac = known_factors(raw)
    df = pred.join(fac[list(FACTOR_NAMES)], how="left")

    L = ["# 進階驗證：已知因子檢查與降低成本\n",
         f"資料：{', '.join(dirs)}；模型：{', '.join(models)}；單邊成本 {COST * 100:.2f}%\n",
         "## 1. 訊號是不是只是已知因子？\n",
         "做法：每天把模型分數對 6 個已知因子做迴歸，取殘差（＝已知因子解釋不了的部分），"
         "再看殘差還有沒有預測力。t 值用 Newey-West 修正（5 日報酬重疊）。\n"]
    for m in models:
        print(f"因子檢查 {m}…", flush=True)
        r = factor_neutrality(df, m, 5)
        L += [f"### {m}\n", "**預測力（IC）**\n", md(r["ic"]), "",
              "**與已知因子的相關**（越接近 ±1 越像是同一個東西）\n", md(r["corr"], "{:+.3f}"), "",
              "**Fama-MacBeth 迴歸**（同時放入模型分數和 6 個因子，看模型分數的係數還顯不顯著）\n",
              md(r["fama_macbeth"]), ""]

    print("降低成本測試…", flush=True)
    opens = pd.DataFrame({t: d["Open"] for t, d in raw.items()})
    ret = (opens.shift(-2) / opens.shift(-1) - 1)
    rows = []
    for m in models:
        S = df[m].unstack("ticker").reindex(columns=opens.columns)
        R = ret.reindex(S.index)
        for lo in (False, True):
            for every in (5, 10, 20):
                for smooth in (1, 5, 10):
                    for buf in (0.0, 0.2):
                        x = buffered_long_short(S, R, COST, every, smooth, 0.2, buf, lo)
                        rows.append({"模型": m, "型式": "只做多(超額)" if lo else "多空",
                                     "調倉天數": every, "平滑": smooth, "緩衝帶": buf,
                                     "未扣成本Sharpe": x["gross_sharpe"], "扣成本Sharpe": x["net_sharpe"],
                                     "扣成本年化": x["net_cagr"], "最大回撤": x["net_mdd"],
                                     "年換手倍數": x["turnover_yr"]})
    cost = pd.DataFrame(rows)
    cost.to_csv(OUT / "cost_grid.csv", index=False, encoding="utf-8-sig")
    base = cost[(cost["調倉天數"] == 5) & (cost["平滑"] == 1) & (cost["緩衝帶"] == 0)]
    best = cost.sort_values("扣成本Sharpe", ascending=False).groupby(["模型", "型式"]).head(1)
    L += ["## 2. 降低成本\n",
          "比較調倉頻率（5/10/20 天）、分數平滑（EMA 1/5/10 天）、緩衝帶（0 或 0.2：已持有的股票"
          "要掉出前 40% 才賣）。\n",
          "**原始做法（每 5 天、不平滑、無緩衝）**\n", md(base.drop(columns=["調倉天數", "平滑", "緩衝帶"])), "",
          "**各模型最好的組合**（注意：這是在測試期挑的，有偷看答案的成分，只能當方向參考）\n",
          md(best), "",
          "全部組合見 `cost_grid.csv`。"]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print((OUT / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
