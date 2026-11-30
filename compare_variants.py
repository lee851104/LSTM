"""防漏檢查與第二組變化版的總比較（S&P 500）。
用法：.venv\\Scripts\\python compare_variants.py
輸出：reports/robustness/variants.md
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from kline.data import load_universe
from kline.research import FACTOR_NAMES, buffered_long_short, factor_neutrality, known_factors

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "robustness"
R_ = "reports/robust"
COST = 0.0005

LEAK = [("原始設定（s1）", "reports/sp500/s1_rel5_xs", "lgbm"),
        ("標籤同日打亂（應≈0.5）", f"{R_}/leak_placebo", "lgbm"),
        ("特徵延後 1 天（應略降）", f"{R_}/leak_lag1", "lgbm"),
        ("故意偷看隔天特徵（127 檔、2018 年起；應暴增）", f"{R_}/leak_lead1_us", "lgbm")]
VARIANTS = [("原始：贏過全體中位數，5 日", "reports/sp500/s1_rel5_xs"),
            ("排序目標 LambdaRank", f"{R_}/g_rank"),
            ("目標改成贏過同產業中位數", f"{R_}/g_relsec"),
            ("加同產業／相對產業特徵", f"{R_}/g_peer"),
            ("預測 20 日", f"{R_}/g_h20")]
NAMES = {"logreg": "Logistic", "lgbm": "LightGBM", "lgbrank": "LambdaRank", "ens": "合併"}


def md(df, fmt="{:.4f}"):
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(("—" if pd.isna(v) else fmt.format(v))
                                     if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r.values) + " |")
    return "\n".join(out)


def load(d):
    p = pd.read_csv(ROOT / d / "predictions.csv", parse_dates=["date"]).set_index(["date", "ticker"])
    models = [c for c in p.columns if c not in ("fwd_ret", "y")]
    if {"logreg", "lgbm"} <= set(models):
        p["ens"] = p.groupby(level="date")[["logreg", "lgbm"]].rank(pct=True).mean(axis=1)
        models.append("ens")
    cfg = json.load(open(ROOT / d / "config.json", encoding="utf-8"))
    return p, models, cfg


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# 防漏檢查與第二組變化版（S&P 500，樣本外 2010 年起）\n"]

    rows = []
    for name, d, m in LEAK:
        if not (ROOT / d / "summary.csv").exists():
            rows.append({"檢查": name, "AUC": np.nan, "IC": np.nan, "IC t": np.nan})
            continue
        s = pd.read_csv(ROOT / d / "summary.csv").set_index("model").loc[m]
        rows.append({"檢查": name, "AUC": s.auc, "IC": s.ic_mean, "IC t": s.ic_t_nw})
    L += ["## 1. 防漏檢查（LightGBM）\n",
          "- 標籤同日打亂：訓練時把同一天各股的答案洗牌，特徵和報酬的關係被切斷。如果 AUC 還明顯 >0.5，"
          "代表流程某處偷看到未來。\n"
          "- 特徵延後 1 天：訊號主要是短期反轉，晚一天用應該變差但不歸零。\n"
          "- 故意偷看隔天特徵（正向對照）：確認這套流程「有能力」抓到洩漏；如果這個沒暴增，"
          "前兩個檢查就沒有意義。偷看的特徵會讓模型一直進步、樹越長越多，在 S&P 500 上太慢，"
          "所以改在 127 檔、2018 年起跑。\n", md(pd.DataFrame(rows)), ""]

    first = load(VARIANTS[0][1])[0]
    tickers = sorted(first.index.get_level_values("ticker").unique())
    del first
    raw = load_universe(tickers, "2000-01-01", ROOT / "data" / "raw")
    print("計算已知因子…", flush=True)
    fac = known_factors(raw)[list(FACTOR_NAMES)]
    opens = pd.DataFrame({t: x["Open"] for t, x in raw.items()})
    ret = opens.shift(-2) / opens.shift(-1) - 1
    del raw

    rows = []
    for name, d in VARIANTS:
        if not (ROOT / d / "predictions.csv").exists():
            rows.append({"變化版": name, "模型": "（還沒跑完）"})
            continue
        p, models, cfg = load(d)
        h = cfg["horizon"]
        df = p.join(fac, how="left")
        for m in models:
            print(f"{name} / {m}…", flush=True)
            ok = df[m].notna() & df["y"].notna()
            r = factor_neutrality(df, m, h)["ic"]
            S = p[m].unstack("ticker").reindex(columns=opens.columns)
            R = ret.reindex(S.index)
            te = S.index >= "2018-01-01"
            lo = buffered_long_short(S[te], R[te], COST, h, 1, 0.2, 0.0, True)
            rows.append({"變化版": name, "模型": NAMES.get(m, m),
                         "AUC": roc_auc_score(df.loc[ok, "y"], df.loc[ok, m]),
                         "IC": r.iloc[0]["IC"], "IC t": r.iloc[0]["t"],
                         "扣因子後IC": r.iloc[1]["IC"], "扣因子後t": r.iloc[1]["t"],
                         "只做多超額Sharpe（2018+，扣成本）": lo["net_sharpe"],
                         "年換手": lo["turnover_yr"]})
        del p, df
    V = pd.DataFrame(rows)
    L += ["## 2. 第二組：換目標、換特徵、換期間\n",
          "- IC 一律對「全體股票的未來報酬」計算（同產業目標也一樣），方便互相比較。\n"
          "- 扣因子後＝每天把分數對 6 個已知因子（1週／1個月反轉、動能、低波動、規模、低 Beta）迴歸後的殘差 IC。\n"
          "- 只做多＝每期買分數前 20%，報酬扣掉等權平均；調倉天數＝預測天數（5 或 20），單邊成本 0.05%。"
          "這是在測試期直接算，沒有挑參數。\n"
          "- 20 日版的 IC t 值用 20 日重疊修正，和 5 日版不能只看 IC 大小直接比。\n",
          md(V), ""]
    (OUT / "variants.md").write_text("\n".join(L), encoding="utf-8")
    print((OUT / "variants.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
