"""最終報告：網格 → seed bagging → 組合模型 → 選定（只看開發期）→ 多重比較校正 → 保留期。

輸出 reports/alpha/FINAL_REPORT.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_experiment import DEV_END, daily_ic
from alpha_report import deflated_sharpe, md
from kline.evaluate import newey_west_t, perf_stats
from kline.research import buffered_long_short

ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "alpha"
EOUT = OUT / "_ensemble"
COST = 0.0005


def lo_net(score: pd.Series, R: pd.DataFrame, h: int) -> pd.Series:
    S = score.unstack("ticker").reindex(columns=R.columns)
    Rr = R.reindex(index=S.index)
    return buffered_long_short(S, Rr, COST, max(5, min(h, 20)), 1, 0.2, 0.2, True)["net"]


def main():
    p = pd.read_parquet(ROOT / "data" / "alpha_panel.parquet", columns=["fwd_5", "fwd_20", "fwd_60", "trade_ret"])
    R = p["trade_ret"].unstack("ticker")
    summ = pd.read_csv(OUT / "summary.csv")
    is_seed = summ["name"].str.contains(r"_s\d$")
    base = summ[~is_seed & ~summ["name"].str.contains("SHUFFLED")].copy()
    base["週期"] = base["name"].str.extract(r"_h(\d+)").astype(int)
    shuf = summ[summ["name"].str.contains("SHUFFLED")].iloc[0]
    ens = pd.read_csv(EOUT / "ensembles.csv")
    members = json.load(open(EOUT / "members.json", encoding="utf-8"))

    L = ["# S&P 500 選股預測：最終報告\n",
         "## 0. 設定與誠實規則\n",
         "- 股票池：S&P 500 **歷史成分股**（每天只用當天在指數裡的股票，修正倖存者偏差），2010–2026",
         "- Walk-forward：每 2 年重訓，只用過去資料，訓練尾端 purge h+1 天",
         "- **開發期 2010–2017**：所有選擇（特徵、目標、超參數、組合成員、組合方式）只看這段",
         "- **保留期 2018–2026**：最後才打開，用來回報",
         "- IC＝每日跨股 Spearman 相關；t 值用 Newey-West（扣掉標籤重疊）",
         f"- 洩漏檢查：訓練標籤同日打亂 → 開發期 IC {shuf['dev_ic']:.4f}（t={shuf['dev_ic_t']:.2f}）、"
         f"保留期 IC {shuf['hold_ic']:.4f}（t={shuf['hold_ic_t']:.2f}）→ 沒有洩漏\n"]

    # 1. 網格
    L.append("## 1. 網格：每個週期開發期 IC 前 5 名（共 %d 組設定）\n" % len(base))
    cols = ["name", "dev_ic", "dev_ic_t", "hold_ic", "hold_ic_t", "dev_lo_sharpe", "hold_lo_sharpe", "lo_turnover"]
    for h in (5, 20, 60):
        L += [f"### 週期 {h} 日\n", md(base[base["週期"] == h].nlargest(5, "dev_ic")[cols]), ""]
    agg = base.assign(特徵=base["name"].str.split("_").str[0], 目標=base["name"].str.split("_").str[1],
                      模型=base["name"].str.split("_").str[2])
    L += ["### 各維度平均（開發期 IC）\n",
          md(agg.groupby("特徵")[["dev_ic", "hold_ic"]].mean(), index=True), "",
          md(agg.groupby("目標")[["dev_ic", "hold_ic"]].mean(), index=True), "",
          md(agg.groupby("模型")[["dev_ic", "hold_ic"]].mean(), index=True), ""]

    # 2. seed bagging
    L.append("## 2. Seed bagging（5 個種子平均 vs 單一種子）\n")
    rows = []
    for b in sorted({n.rsplit("_s", 1)[0] for n in summ.loc[is_seed, "name"]}):
        h = int(b.split("_h")[-1])
        names = [b] + [f"{b}_s{k}" for k in range(1, 5)]
        sc = pd.concat([pd.read_parquet(OUT / n / "pred.parquet")["score"].groupby(level="date").rank(pct=True)
                        for n in names], axis=1)
        ic = daily_ic(sc.mean(axis=1), p.loc[sc.index, f"fwd_{h}"]).dropna()
        one = summ.set_index("name").loc[names]
        rows.append({"設定": b, "單種子開發IC(平均)": one["dev_ic"].mean(),
                     "單種子保留IC(平均)": one["hold_ic"].mean(),
                     "5種子平均 開發IC": ic[ic.index < DEV_END].mean(),
                     "5種子平均 保留IC": ic[ic.index >= DEV_END].mean(),
                     "保留IC t": newey_west_t(ic[ic.index >= DEV_END].values, h)})
    L += [md(pd.DataFrame(rows)), ""]

    # 3. 組合模型
    L.append("## 3. 組合模型（依開發期 IC t 值排序）\n")
    ecols = ["組合", "評估週期", "成員數", "dev_ic", "dev_ic_t", "hold_ic", "hold_ic_t", "dev_lo_sharpe",
             "hold_lo_sharpe", "hold_ls_sharpe", "lo_turnover"]
    et = ens.sort_values("dev_ic_t", ascending=False)
    L += [md(et[ecols].head(15)), ""]
    pick = et.iloc[0]
    en, h = pick["組合"], int(pick["評估週期"])
    L += [f"**選定：`{en}`、評估週期 {h} 日**（開發期 IC t 值最高；成員：{', '.join(members[en])}）\n"]

    # 4. 多重比較校正
    L.append("## 4. 多重比較校正（Deflated Sharpe Ratio）\n")
    s_pick = pd.read_parquet(EOUT / f"pred_{en}.parquet")["score"]
    n_pick = lo_net(s_pick, R, h)
    trials = []
    for nm in base["name"]:
        hh = int(nm.split("_h")[-1])
        s = pd.read_parquet(OUT / nm / "pred.parquet")["score"]
        n = lo_net(s, R, hh)
        n = n[n.index < DEV_END]
        trials.append(n.mean() / n.std())
    for e2 in ens["組合"].unique():
        s = pd.read_parquet(EOUT / f"pred_{e2}.parquet")["score"]
        n = lo_net(s, R, h)
        n = n[n.index < DEV_END]
        trials.append(n.mean() / n.std())
    n_extra = 7 + 36                              # 調參 7 組 + seed 執行（保守起見也算進去）
    tr = np.array(trials)
    dsr = deflated_sharpe(n_pick[n_pick.index < DEV_END], tr, len(tr) + n_extra)
    hold = perf_stats(n_pick[n_pick.index >= DEV_END])
    devs = perf_stats(n_pick[n_pick.index < DEV_END])
    L += [md(pd.DataFrame([{"試驗次數 N": dsr["N"], "開發期 SR": dsr["SR年化"],
                            "運氣門檻 SR": dsr["運氣門檻SR年化"], "DSR": dsr["DSR"],
                            "保留期 SR": hold["sharpe"], "保留期年化超額": hold["cagr"],
                            "保留期最大回撤": hold["mdd"], "開發期年化超額": devs["cagr"]}])), "",
          "組合：只做多前 20%、每 5 天檢查、緩衝 0.2、單邊成本 0.05%，報酬扣掉成分股等權平均。"
          "DSR > 0.95 才代表扣掉「試很多組」的運氣後仍顯著。\n"]

    # 5. 雜訊基準
    nb_p = EOUT / "null_band.csv"
    if nb_p.exists():
        nb = pd.read_csv(nb_p)
        col = "hold_lo_e5" if h <= 5 else "hold_lo_e20"
        q = (nb[col] < hold["sharpe"]).mean()
        L += ["## 5. 雜訊基準：隨機分數走同一套組合規則\n",
              f"隨機分數（每檔一條持續性 0.98 的 AR(1)）模擬 {len(nb)} 次：\n",
              md(nb.describe(percentiles=[0.05, 0.5, 0.95]).T[["mean", "std", "5%", "50%", "95%"]], index=True), "",
              f"選定組合的保留期只做多 Sharpe {hold['sharpe']:.2f}，在隨機分布中贏過 **{q:.0%}** 的隨機組合。\n"]

    # 6. 組合方式
    pf = EOUT / f"pred_{en}_portfolio.csv"
    if pf.exists():
        t = pd.read_csv(pf)
        L.append("## 6. 組合建構方式（依開發期 Sharpe 挑；成本後）\n")
        for lo in ("多空", "只做多超額"):
            x = t[t["部位"] == lo].sort_values("dev_SR", ascending=False).head(6)
            L += [f"### {lo}\n", md(x), ""]

    # 7. 逐年 IC
    yr = json.load(open(EOUT / f"yearly_{en}_h{h}.json"))
    L += ["## 7. 選定組合的逐年 IC\n",
          md(pd.Series(yr, name="IC").to_frame(), index=True), ""]

    # 8. 特徵重要度
    top = members[en][0]
    f = OUT / top / "importance.csv"
    if f.exists():
        imp = pd.read_csv(f, index_col=0).iloc[:, 0]
        L += [f"## 8. 第一名成員 `{top}` 特徵重要度前 15（gain 佔比）\n",
              md((imp / imp.sum()).head(15).to_frame("gain"), index=True), ""]
    notes = OUT / "FINAL_NOTES.md"                 # 手寫的結論與限制（不會被覆蓋）
    if notes.exists():
        L += [notes.read_text(encoding="utf-8")]
    (OUT / "FINAL_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
