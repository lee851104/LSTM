"""彙整 reports/alpha/ 所有設定 → 選出最佳（只看開發期）→ 多重比較校正 → 保留期報告。

用法：.venv\\Scripts\\python alpha_report.py [--pick 設定名稱 ...]
  - 不給 --pick：每個預測週期，各挑「開發期 IC 最高」的設定
  - Deflated Sharpe Ratio（Bailey & López de Prado 2014）：試了 N 組，最好那組的 Sharpe 要扣掉
    「純靠運氣也會出現的最大值」才算數
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from kline.evaluate import perf_stats
from kline.research import buffered_long_short

ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "alpha"
DEV_END = pd.Timestamp("2018-01-01")
COST = 0.0005
EULER = 0.5772156649


def md(df: pd.DataFrame, index: bool = False) -> str:
    """不依賴 tabulate 的 markdown 表格。"""
    d = df.reset_index() if index else df
    f = lambda v: "—" if isinstance(v, float) and np.isnan(v) else (f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v))
    out = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    out += ["| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(out)


def load_results() -> pd.DataFrame:
    rows = []
    for f in sorted(OUT.glob("*/result.json")):
        r = json.load(open(f, encoding="utf-8")); r["name"] = f.parent.name
        r["dir"] = f.parent
        if "SHUFFLED" not in r["name"]:          # 洩漏檢查不算在試驗次數裡
            rows.append(r)
    return pd.DataFrame(rows)


def net_series(d: Path, p: pd.DataFrame, h: int, long_only=True) -> pd.Series:
    s = pd.read_parquet(d / "pred.parquet")["score"]
    S = s.unstack("ticker")
    R = p.loc[s.index, "trade_ret"].unstack("ticker").reindex_like(S)
    return buffered_long_short(S, R, COST, max(5, min(h, 20)), 1, 0.2, 0.2, long_only)["net"]


def deflated_sharpe(r: pd.Series, sr_trials: np.ndarray, n: int | None = None) -> dict:
    """r：被選中策略的日報酬；sr_trials：所有試過設定的（日）Sharpe。"""
    r = r.dropna()
    T, sr = len(r), r.mean() / r.std()
    n = n or len(sr_trials)               # 試驗次數可以比有 Sharpe 的設定多（例如調參試過的）
    v = np.var(sr_trials, ddof=1)
    sr0 = np.sqrt(v) * ((1 - EULER) * norm.ppf(1 - 1 / n) + EULER * norm.ppf(1 - 1 / (n * np.e)))
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return {"N": n, "SR年化": sr * np.sqrt(252), "運氣門檻SR年化": sr0 * np.sqrt(252),
            "DSR": norm.cdf(z)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--pick", nargs="*", default=None)
    args = a.parse_args()
    res = load_results()
    p = pd.read_parquet(ROOT / "data" / "alpha_panel.parquet", columns=["trade_ret"])

    cols = ["name", "dev_ic", "dev_ic_t", "dev_lo_sharpe", "dev_ls_sharpe",
            "hold_ic", "hold_ic_t", "hold_ic_hit", "hold_lo_sharpe", "hold_lo_cagr",
            "hold_ls_sharpe", "lo_turnover"]
    tab = res[cols + ["horizon", "dir"]].sort_values("dev_ic", ascending=False)
    L = ["# S&P 500 選股預測：完整實驗報告\n",
         f"- 股票池：S&P 500 歷史成分股（每天只用當天的成分股），共 {res.shape[0]} 組設定",
         "- 開發期 2010–2017（挑設定只看這段）；保留期 2018–2026（最後才看）",
         "- 組合：只做多前 20%（扣等權平均＝超額）／多空；每 min(h,20) 天調倉、緩衝 0.2、單邊成本 0.05%\n",
         "## 1. 全部設定（依開發期 IC 排序）\n",
         md(tab[cols]), ""]

    # 每個週期挑開發期 IC 最高的
    picks = args.pick or tab.groupby("horizon").head(1)["name"].tolist()
    L.append("## 2. 選中的設定：多重比較校正\n")
    dsr_rows = []
    for nm in picks:
        r = res[res["name"] == nm].iloc[0]
        h = int(r["horizon"])
        same_h = res[res["horizon"] == h]
        nets = {x["name"]: net_series(x["dir"], p, h) for _, x in same_h.iterrows()}
        sr_dev = np.array([n[n.index < DEV_END].mean() / n[n.index < DEV_END].std()
                           for n in nets.values()])
        n_sel = nets[nm]
        dev = deflated_sharpe(n_sel[n_sel.index < DEV_END], sr_dev)
        hold = perf_stats(n_sel[n_sel.index >= DEV_END])
        dsr_rows.append({"設定": nm, "週期": h, "試過幾組": dev["N"],
                         "開發期SR": dev["SR年化"], "運氣門檻SR": dev["運氣門檻SR年化"],
                         "DSR(開發期)": dev["DSR"], "保留期SR": hold["sharpe"],
                         "保留期年化超額": hold["cagr"], "保留期最大回撤": hold["mdd"]})
    L += [md(pd.DataFrame(dsr_rows)), "",
          "DSR > 0.95 才代表「扣掉試很多次的運氣後」開發期的 Sharpe 仍顯著。"
          "保留期是唯一沒被拿來挑設定的資料。\n"]

    # 逐年 IC
    L.append("## 3. 選中設定的逐年 IC\n")
    yr = pd.DataFrame({nm: res[res["name"] == nm].iloc[0]["yearly_ic"] for nm in picks})
    L += [md(yr, index=True), ""]

    # 特徵重要度
    for nm in picks:
        f = OUT / nm / "importance.csv"
        if f.exists():
            imp = pd.read_csv(f, index_col=0).iloc[:, 0]
            imp = (imp / imp.sum()).head(15)
            L += [f"### {nm} 特徵重要度前 15（gain 佔比）\n", md(imp.to_frame("gain"), index=True), ""]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
