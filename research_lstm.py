"""S&P 500 LSTM 的已知因子檢查，並看它對合併模型（LightGBM＋Logistic）有沒有「增量」資訊。
用法：.venv\\Scripts\\python research_lstm.py
輸出：reports/sp500/research_s4_lstm.md
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from kline.data import load_universe
from kline.evaluate import newey_west_t
from kline.research import FACTOR_NAMES, factor_neutrality, known_factors

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "sp500" / "research_s4_lstm.md"
H = 5


def read(d, cols):
    p = pd.read_csv(ROOT / d / "predictions.csv", parse_dates=["date"], usecols=["date", "ticker"] + cols)
    return p.set_index(["date", "ticker"])


def md(df, fmt="{:.4f}"):
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r.values) + " |")
    return "\n".join(out)


def main():
    s1 = read("reports/sp500/s1_rel5_xs", ["logreg", "lgbm", "fwd_ret"])
    s4 = read("reports/sp500/s4_rel5_xs_lstm", ["lstm"])
    df = s1.join(s4, how="inner").dropna(subset=["logreg", "lgbm", "lstm", "fwd_ret"])
    rk = lambda c: df.groupby(level="date")[c].rank(pct=True)
    df["合併"] = (rk("logreg") + rk("lgbm")) / 2
    df["合併＋LSTM"] = (rk("logreg") + rk("lgbm") + rk("lstm")) / 3
    print(f"共同樣本 {len(df):,} 列", flush=True)

    raw = load_universe(sorted(df.index.get_level_values("ticker").unique()), "2000-01-01",
                        ROOT / "data" / "raw")
    print("計算已知因子…", flush=True)
    fac = known_factors(raw)
    del raw
    df = df.join(fac[list(FACTOR_NAMES)], how="left")
    del fac

    L = ["# S&P 500 LSTM：已知因子檢查與增量檢查\n",
         f"樣本：S&P 500 的 LSTM（s4）與合併模型（s1）都有預測的日子，共 {len(df):,} 列，2010 年起樣本外。"
         "t 值用 Newey-West 修正（5 日報酬重疊）。\n"]
    summary = []
    for m in ("lstm", "合併", "合併＋LSTM"):
        print(f"因子檢查 {m}…", flush=True)
        r = factor_neutrality(df, m, H)
        ic = r["ic"]
        summary.append({"模型": m, "IC": ic.iloc[0]["IC"], "t": ic.iloc[0]["t"],
                        "扣因子後IC": ic.iloc[1]["IC"], "扣因子後t": ic.iloc[1]["t"],
                        "Fama-MacBeth t": r["fama_macbeth"].iloc[0]["t"]})
        L += [f"## {m}\n", "**預測力（IC）**\n", md(ic), "",
              "**與已知因子的相關**\n", md(r["corr"], "{:+.3f}"), "",
              "**Fama-MacBeth 迴歸**\n", md(r["fama_macbeth"]), ""]

    # 增量：LSTM 扣掉「合併模型＋6 個因子」後，剩下的部分還能不能預測
    print("增量檢查…", flush=True)
    facs = list(FACTOR_NAMES)
    d = df.dropna(subset=facs)
    R = d[["lstm", "合併", "fwd_ret"] + facs].groupby(level="date").rank(pct=True) - 0.5
    inc, inc2, corr = [], [], []
    for _, g in R.groupby(level="date"):
        if len(g) < 50:
            continue
        s, y, e = g["lstm"].values, g["fwd_ret"].values, g["合併"].values
        corr.append(np.corrcoef(s, e)[0, 1])
        for X, acc in ((np.column_stack([np.ones(len(g)), e]), inc),
                       (np.column_stack([np.ones(len(g)), e, g[facs].values]), inc2)):
            b, *_ = np.linalg.lstsq(X, s, rcond=None)
            res = s - X @ b
            acc.append(np.corrcoef(res, y)[0, 1] if res.std() > 1e-9 else np.nan)
    inc, inc2 = np.array(inc), np.array(inc2)
    inc_tab = pd.DataFrame([
        {"項目": "LSTM 與合併模型的平均相關", "值": np.mean(corr), "t": np.nan},
        {"項目": "LSTM 扣掉合併模型後的 IC", "值": np.nanmean(inc), "t": newey_west_t(inc, H)},
        {"項目": "LSTM 扣掉合併模型＋6 個因子後的 IC", "值": np.nanmean(inc2), "t": newey_west_t(inc2, H)},
    ])
    S = pd.DataFrame(summary)
    L = L[:2] + ["## 總覽\n", md(S), "",
                 "## LSTM 有沒有合併模型沒抓到的東西？\n", md(inc_tab), ""] + L[2:]
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(S.round(4).to_string(index=False))
    print(inc_tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
