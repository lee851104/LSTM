"""第二輪：降低成本 + 波動率預測的實際用途。全部用已經跑好的樣本外預測，不重新訓練。

A. 降低換手（誠實版）
   之前 research_existing.py 的「最好組合」是在整段測試期挑的（偷看答案）。
   這裡改成：只用 2010–2017 挑參數（調倉天數 / 平滑 / 緩衝帶），再看 2018 以後的表現。
   納入 e4（5 日，logreg/lgbm/lstm/cnn）、e8（dlinear/patchtst/tft）、e5（20 日目標）、
   以及多模型排名平均（ensemble）。

B. 波動率預測
   e6 模型預測「未來 20 日波動會不會比過去 20 日大」（AUC 0.78）。這裡把它變成波動率數值：
   - 基準 1：過去 20 日波動（什麼都不做）
   - 基準 2：HAR 式線性模型（log 未來波動 ~ log vol5 + log vol20 + log vol60），學界標準做法
   - 模型：HAR + e6 模型的 logit(p)
   迴歸係數只用 2010–2017 估計，2018 以後樣本外評估。
   再拿這些預測做三種組合：反波動加權、低波動選股、整體曝險的波動目標。

用法：.venv\\Scripts\\python cost_vol_experiment.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from kline.data import load_universe
from kline.evaluate import perf_stats
from kline.research import buffered_long_short

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "us" / "cost_vol"
COST = 0.0005
SPLIT = pd.Timestamp("2018-01-01")          # 之前挑參數 / 估計係數，之後樣本外
TD = 252


def load_preds(d, cols=None):
    p = pd.read_csv(ROOT / "reports" / "us" / d / "predictions.csv", parse_dates=["date"])
    p = p.set_index(["date", "ticker"]).sort_index()
    return p if cols is None else p[cols]


def stats(r: pd.Series) -> dict:
    s = perf_stats(r.dropna())
    t = s["sharpe"] * np.sqrt(len(r.dropna()) / TD)       # Sharpe 的 t 值 ≈ SR × √年數
    return {"Sharpe": s["sharpe"], "t": t, "年化": s["cagr"], "波動": s["vol"], "最大回撤": s["mdd"]}


def md(df: pd.DataFrame, idx=True) -> str:
    d = df.reset_index() if idx else df
    out = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    for _, r in d.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, (float, np.floating)):
                cells.append("—" if np.isnan(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# =========================================================================== A. 降低換手
def part_a(opens: pd.DataFrame) -> list[str]:
    R = opens.shift(-2) / opens.shift(-1) - 1
    e4 = load_preds("e4_rel5_xs", ["logreg", "lgbm"]).join(
        load_preds("e4_rel5_xs_nn", ["lstm", "cnn"]), how="outer")
    e8 = load_preds("e8_rel5_xs_tsf", ["dlinear", "patchtst", "tft"])
    e5 = load_preds("e5_rel20_xs", ["logreg", "lgbm"]).add_suffix("_h20")
    P = e4.join(e8, how="outer").join(e5, how="outer")
    rank = P.groupby(level="date").rank(pct=True)
    P["ensemble"] = rank[["logreg", "lgbm", "lstm", "dlinear"]].mean(axis=1)
    models = list(P.columns)

    grid = [(e, s, b) for e in (5, 10, 20) for s in (1, 5, 10, 20) for b in (0.0, 0.2)]
    rows = []
    for m in models:
        S = P[m].unstack("ticker").reindex(columns=opens.columns)
        Rm = R.reindex(S.index)
        for lo in (False, True):
            for e, s, b in grid:
                net = buffered_long_short(S, Rm, COST, e, s, 0.2, b, lo)
                gross = buffered_long_short(S, Rm, 0.0, e, s, 0.2, b, lo)["net"]
                n = net["net"]
                pre, post = n[n.index < SPLIT], n[n.index >= SPLIT]
                rows.append({"模型": m, "型式": "只做多(超額)" if lo else "多空",
                             "調倉": e, "平滑": s, "緩衝": b,
                             "前期Sharpe": perf_stats(pre)["sharpe"],
                             "後期Sharpe": perf_stats(post)["sharpe"],
                             "後期t": perf_stats(post)["sharpe"] * np.sqrt(len(post) / TD),
                             "後期年化": perf_stats(post)["cagr"],
                             "後期未扣成本Sharpe": perf_stats(gross[gross.index >= SPLIT])["sharpe"],
                             "年換手": net["turnover_yr"]})
        print(f"  A {m} 完成", flush=True)
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "turnover_grid.csv", index=False, encoding="utf-8-sig")

    base = g[(g["調倉"] == 5) & (g["平滑"] == 1) & (g["緩衝"] == 0)]
    pick = g.loc[g.groupby(["模型", "型式"])["前期Sharpe"].idxmax()]
    cheat = g.loc[g.groupby(["模型", "型式"])["後期Sharpe"].idxmax()]
    cols = ["模型", "型式", "調倉", "平滑", "緩衝", "前期Sharpe", "後期Sharpe", "後期t",
            "後期年化", "後期未扣成本Sharpe", "年換手"]
    comp = base[["模型", "型式", "後期Sharpe"]].rename(columns={"後期Sharpe": "原始做法"}) \
        .merge(pick[["模型", "型式", "後期Sharpe"]].rename(columns={"後期Sharpe": "前期挑的參數"})) \
        .merge(cheat[["模型", "型式", "後期Sharpe"]].rename(columns={"後期Sharpe": "偷看答案的上限"}))
    return ["## A. 降低換手：前期（2010–2017）挑參數，後期（2018–）驗證\n",
            "參數網格：調倉 5/10/20 天 × 分數 EMA 平滑 1/5/10/20 天 × 緩衝帶 0/0.2；單邊成本 0.05%。"
            "「只做多(超額)」= 做多前 20%，報酬扣掉等權平均。\n",
            "### 後期扣成本 Sharpe 比較\n",
            md(comp.sort_values(["型式", "前期挑的參數"], ascending=[True, False]), idx=False), "",
            "### 前期挑出的參數明細\n",
            md(pick[cols].sort_values(["型式", "後期Sharpe"], ascending=[True, False]), idx=False), "",
            "後期 t 值 ≈ Sharpe × √年數（約 9 年）；|t| > 2 才算顯著。全部組合見 `turnover_grid.csv`。\n"]


# =========================================================================== B. 波動率
def part_b(raw: dict, opens: pd.DataFrame) -> list[str]:
    closes = pd.DataFrame({t: d["Close"] for t, d in raw.items()}).sort_index()
    lr = np.log(closes / closes.shift(1))
    vol = {n: lr.rolling(n).std() for n in (5, 20, 60)}
    e6 = load_preds("e6_vol20")                         # fwd_ret = log(未來20日波動 / vol20)
    df = e6.copy()
    for n, v in vol.items():
        st = v.stack()
        st.index.names = ["date", "ticker"]
        df[f"lv{n}"] = np.log(st.reindex(df.index).values + 1e-6)
    df["lfut"] = df["lv20"] + df["fwd_ret"]             # log 未來實現波動
    for m in ("logreg", "lgbm"):
        p = df[m].clip(1e-4, 1 - 1e-4)
        df[f"z_{m}"] = np.log(p / (1 - p))
    df = df.dropna(subset=["lfut", "lv5", "lv20", "lv60"])
    dates = df.index.get_level_values("date")
    pre = dates < SPLIT

    specs = {"過去20日波動": None,
             "HAR(5/20/60)": ["lv5", "lv20", "lv60"],
             "HAR + logreg": ["lv5", "lv20", "lv60", "z_logreg"],
             "HAR + lgbm": ["lv5", "lv20", "lv60", "z_lgbm"]}
    fc, acc = {}, []
    for name, xs in specs.items():
        if xs is None:
            f = df["lv20"]
        else:
            X = np.c_[np.ones(len(df)), df[xs].values]
            beta = np.linalg.lstsq(X[pre], df["lfut"].values[pre], rcond=None)[0]
            f = pd.Series(X @ beta, index=df.index)
        fc[name] = f
        e = (df["lfut"] - f)[~pre]
        xs_corr = pd.DataFrame({"f": f[~pre], "y": df["lfut"][~pre]}).groupby(level="date") \
            .apply(lambda g: g["f"].corr(g["y"], method="spearman")).mean()
        acc.append({"預測方法": name, "後期RMSE(log)": np.sqrt(((e - e.mean()) ** 2).mean()),
                    "後期偏誤": e.mean(),
                    "後期相關": np.corrcoef(f[~pre], df["lfut"][~pre])[0, 1],
                    "跨股排序相關": xs_corr})
    acc = pd.DataFrame(acc).set_index("預測方法")
    print("  B 預測準度完成", flush=True)

    # ---- 組合回測（只做多、每 20 天調倉、扣成本）
    R = (opens.shift(-2) / opens.shift(-1) - 1)
    days = np.sort(df.index.get_level_values("date").unique())
    R = R.reindex(days)
    avail = df["lv20"].unstack("ticker").reindex(index=days, columns=R.columns).notna()

    def run(W: pd.DataFrame, every=20) -> pd.Series:
        W = W.reindex(index=days, columns=R.columns).fillna(0)
        keep = np.zeros(len(days), bool); keep[::every] = True
        W = W.where(pd.Series(keep, index=days), np.nan, axis=0).ffill().fillna(0)
        turn = W.diff().abs().sum(axis=1).fillna(W.abs().sum(axis=1))
        return (W * R.fillna(0)).sum(axis=1) - turn * COST

    ew = avail.astype(float).div(avail.sum(axis=1), axis=0)
    rows = {"等權（基準）": run(ew)}
    for name, f in fc.items():
        sig = np.exp(f.unstack("ticker").reindex(index=days, columns=R.columns))
        inv = (1 / sig).where(avail)
        rows[f"反波動加權｜{name}"] = run(inv.div(inv.sum(axis=1), axis=0))
        rk = sig.where(avail).rank(axis=1, pct=True)
        low = (rk <= 0.3).astype(float)
        rows[f"低波動30%｜{name}"] = run(low.div(low.sum(axis=1), axis=0))
    print("  B 加權策略完成", flush=True)

    # ---- 波動目標：等權組合，依預測的平均個股波動調整整體曝險（每 5 天調一次，上限 1.5 倍）
    ew_net = rows["等權（基準）"]
    tgt = {}
    for name, f in {"過去20日波動": fc["過去20日波動"], "HAR(5/20/60)": fc["HAR(5/20/60)"],
                    "HAR + lgbm": fc["HAR + lgbm"]}.items():
        sv = np.exp(f).groupby(level="date").mean().reindex(days)
        c = 1 / (1 / sv[sv.index < SPLIT]).mean()          # 讓前期平均曝險 = 1（只用前期資料）
        ex = (c / sv).clip(upper=1.5)
        ex = ex.where(pd.Series(np.arange(len(days)) % 5 == 0, index=days)).ffill()
        # 等權組合本身的調倉成本已含在 ew_net；另外扣整體曝險變動的成本
        tgt[f"波動目標｜{name}"] = ex * ew_net - ex.diff().abs().fillna(ex) * COST
    rows.update(tgt)

    res = []
    for k, r in rows.items():
        post, full = r[r.index >= SPLIT], r
        sp, sf = stats(post), stats(full)
        res.append({"策略": k, "後期Sharpe": sp["Sharpe"], "後期年化": sp["年化"], "後期波動": sp["波動"],
                    "後期最大回撤": sp["最大回撤"], "全期Sharpe": sf["Sharpe"], "全期最大回撤": sf["最大回撤"]})
    res = pd.DataFrame(res).set_index("策略")
    res.to_csv(OUT / "vol_strategies.csv", encoding="utf-8-sig")
    acc.to_csv(OUT / "vol_forecast_accuracy.csv", encoding="utf-8-sig")
    return ["## B. 波動率預測\n",
            "### 1. 預測準度（2018– 樣本外；係數只用 2010–2017 估計）\n",
            "目標：未來 20 日實現波動的 log 值。RMSE 越低越好、相關越高越好。"
            "關鍵是 **HAR + 模型** 有沒有比 **HAR** 好；HAR 只用過去波動，是學界的標準基準。\n",
            md(acc), "",
            "### 2. 拿預測做組合（只做多、每 20 天調倉、單邊成本 0.05%）\n",
            "- 反波動加權：權重 ∝ 1 / 預測波動\n- 低波動 30%：只持有預測波動最低的 30%\n"
            "- 波動目標：等權組合，預測波動高時降低整體曝險（每 5 天調整，上限 1.5 倍；"
            "常數只用前期資料校準）\n",
            md(res), ""]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tick = sorted(load_preds("e4_rel5_xs", ["logreg"]).index.get_level_values("ticker").unique())
    raw = load_universe(tick, "2000-01-01", ROOT / "data" / "raw")
    opens = pd.DataFrame({t: d["Open"] for t, d in raw.items()}).sort_index()
    print("A. 降低換手…", flush=True)
    L = ["# 第二輪：降低成本 + 波動率預測（不重新訓練，用既有樣本外預測）\n",
         f"切分：{SPLIT.year} 年以前只用來挑參數 / 估係數，之後當樣本外驗證。\n"]
    L += part_a(opens)
    print("B. 波動率…", flush=True)
    L += part_b(raw, opens)
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"報告：{OUT / 'report.md'}")


if __name__ == "__main__":
    main()
