"""組合建構：把同一個訊號用不同方式變成部位，看哪種最不浪費訊號（只用開發期挑選）。

前 20% 等權（之前的做法）會把訊號的大部分資訊丟掉，而且多空兩邊的產業／beta／波動曝險
不一樣，帶進很多和訊號無關的雜訊。這裡試：
  rank   ：權重 ∝ (分數百分位 − 0.5)，所有股票都用上
  neut   ：每天先把分數對「產業虛擬變數 + beta + 波動 + 成交金額(規模)」做橫斷面迴歸取殘差，
           再依殘差給權重 → 產業中性、beta／波動／規模大致中性
  smooth ：分數先做 EMA 平滑（降換手）
多空：多方總權重 1、空方總權重 1；只做多版：只取多方，報酬扣等權平均。
每 every 天換倉，單邊成本 0.05%。

用法：.venv\\Scripts\\python alpha_portfolio.py --pred reports/alpha/_ensemble/pred_E_h5_top5.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kline.evaluate import perf_stats

ROOT = Path(__file__).parent
DEV_END = pd.Timestamp("2018-01-01")
COST = 0.0005
RISK = ["beta_252", "vol_60", "dvol_21"]


def neutralize(s: pd.Series, p: pd.DataFrame) -> pd.Series:
    """每天：分數 ~ 產業 + beta + 波動 + 規模，取殘差。"""
    df = pd.DataFrame({"s": s}).join(p[RISK + ["sector"]])
    out = []
    for d, g in df.groupby(level="date"):
        g = g.dropna(subset=["s"])
        if len(g) < 50:
            continue
        X = np.column_stack([pd.get_dummies(g["sector"]).to_numpy(float),
                             g[RISK].fillna(0).to_numpy(float)])
        coef, *_ = np.linalg.lstsq(X, g["s"].to_numpy(float), rcond=None)
        out.append(pd.Series(g["s"].to_numpy() - X @ coef, index=g.index))
    return pd.concat(out)


def weights(S: pd.DataFrame, long_only: bool) -> pd.DataFrame:
    x = S.sub(S.mean(axis=1), axis=0)
    pos, neg = x.clip(lower=0), (-x).clip(lower=0)
    wl = pos.div(pos.sum(axis=1), axis=0)
    if long_only:
        return wl.fillna(0)
    return (wl - neg.div(neg.sum(axis=1), axis=0)).fillna(0)


def backtest(S: pd.DataFrame, R: pd.DataFrame, every: int, long_only: bool) -> pd.Series:
    W = weights(S, long_only)
    keep = np.zeros(len(W), bool)
    keep[::every] = True
    Wh = W.where(pd.Series(keep, index=W.index), np.nan, axis=0).ffill()
    Wh = Wh.where(R.notna(), 0.0)                      # 被移出指數／沒報酬的股票部位歸零
    if long_only:
        Wh = Wh.div(Wh.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    turn = Wh.diff().abs().sum(axis=1).fillna(Wh.abs().sum(axis=1))
    Rf = R.fillna(0)
    g = (Wh * Rf).sum(axis=1)
    if long_only:
        g = g - R.mean(axis=1).fillna(0)
    return g - turn * COST, turn


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--pred", required=True)
    a.add_argument("--out", default=None)
    args = a.parse_args()
    s = pd.read_parquet(args.pred)["score"]
    p = pd.read_parquet(ROOT / "data" / "alpha_panel.parquet",
                        columns=["trade_ret", "sector"] + RISK).loc[s.index]
    R = p["trade_ret"].unstack("ticker")
    rk = s.groupby(level="date").rank(pct=True) - 0.5
    print("  中性化…", flush=True)
    nt = neutralize(rk, p)
    raw = {"rank": rk.unstack("ticker").reindex_like(R),
           "neut": nt.unstack("ticker").reindex_like(R)}
    # 前 20% 對照（不中性）：分數只留前後 20%
    top = rk.where(rk.abs() > 0.3, 0.0)
    raw["top20"] = top.unstack("ticker").reindex_like(R)

    rows = []
    for kind, S0 in raw.items():
        for smooth in (1, 5, 10, 20):
            S = S0.ewm(span=smooth, min_periods=1).mean().where(S0.notna()) if smooth > 1 else S0
            for every in (1, 5, 10, 20):
                for lo in (False, True):
                    net, turn = backtest(S, R, every, lo)
                    row = {"做法": kind, "平滑": smooth, "每幾天換倉": every,
                           "部位": "只做多超額" if lo else "多空", "年換手": turn.mean() * 252}
                    for per, sel in (("dev", net.index < DEV_END), ("hold", net.index >= DEV_END)):
                        st = perf_stats(net[sel])
                        row[f"{per}_SR"] = st["sharpe"]
                        row[f"{per}_年化"] = st["cagr"]
                        row[f"{per}_MDD"] = st["mdd"]
                    rows.append(row)
        print(f"  {kind} 完成", flush=True)
    t = pd.DataFrame(rows)
    out = Path(args.out) if args.out else Path(args.pred).with_name(Path(args.pred).stem + "_portfolio.csv")
    t.to_csv(out, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    for lo in ("多空", "只做多超額"):
        x = t[t["部位"] == lo].sort_values("dev_SR", ascending=False)
        print(f"\n=== {lo}（依開發期 Sharpe 排序，前 12）===")
        print(x.head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
