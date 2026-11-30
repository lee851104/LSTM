"""滾動挑選組合模型（rolling selection）：每年重新挑成員，取代「只用 2010–2017 挑一次」。

事先固定的規則（2026-11-29 寫定，結果出來後不改）
------------------------------------------------------------
候選池
  - reports/alpha/ 底下全部基本設定（有 result.json 的資料夾；排除 _s<數字> 結尾的 seed、
    名稱含 SHUFFLED、_DEV 結尾、底線開頭的資料夾）。只用基本設定本身，不做 seed 平均。
  - 每組 pred.parquet 的 score 先轉成每日跨股百分位 − 0.5（同 alpha_ensemble.ranked）。
挑選
  - 每年 1/1 重選一次，2013–2026；選出的成員用在當年所有交易日。
  - 在日期 T 只用 [T − L, T − 90 天) 的每日 IC（daily_ic，對 fwd_{eh}）；
    90 天間隔涵蓋最長 60 日標籤重疊與 purge，保證挑選時不知道未來。
  - 排序指標：newey_west_t(每日 IC, eh)；視窗內有效天數不到 250 天的設定不列入。
變體（全部回報；主規則事先指定為 R_main、eh=5）
  - R_main ：L = 3 年，t 值前 5 名，等權
  - R_top10：L = 3 年，前 10 名，等權
  - R_exp  ：擴張視窗（從 2010 起所有資料），前 5 名，等權
  - R_mix  ：L = 3 年，LightGBM 前 3 名 ＋ 線性（ridge）前 3 名，等權（強迫樹＋線性）
  - R_w    ：L = 3 年，所有 t > 0 的設定，權重 ∝ t
  - 評估週期 eh = 5（主）與 eh = 20（敏感度）→ 共 10 個試驗
組合分數
  - 成員百分位的加權平均（缺值的成員不計，權重重新正規化）。
比較基準
  - 靜態 E_h5_top5（加入財報前版本）：h=5 的 LightGBM、特徵不含 allf/factorf/fund，
    依 2010–2017 開發期 IC 前 5 名；成員有 seed 執行的照原流程先做 seed 平均（重現原結果）。
  - 全部候選等權平均（1/N）。
評估（和 alpha_experiment.evaluate 同一套規則）
  - IC：每日跨股 Spearman；t 值 Newey-West（lag = eh）
  - 組合：buffered_long_short，前 20%、緩衝 0.2、每 max(5, min(eh, 20)) 天檢查、單邊成本 0.05%；
    只做多（扣成分股等權平均＝超額）與多空
  - 期間：2013–2017、2018–2026、2013–2026
多重比較
  - Deflated Sharpe：trial SR = 全部候選設定（各自的 h）＋ 10 個變體在 2013–2026 的只做多日 Sharpe；
    試驗次數 N = 148（先前所有試驗）+ 10。
  - 雜訊基準：reports/alpha/_ensemble/null_band.csv 的 hold_lo_e5 / hold_lo_e20（對 2018–2026）。
注意：2018–2026 已經被看過很多次，所有結果都偏樂觀；唯一乾淨的驗證是從現在開始紙上交易。

輸出 reports/alpha/_rolling/：ic_cache_h{eh}.parquet、members_{變體}_h{eh}.json、
results.csv、yearly_ic.csv、ROLLING_REPORT.md（若有 ROLLING_NOTES.md 會接在最後）
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_experiment import daily_ic
from alpha_report import deflated_sharpe, md
from kline.evaluate import newey_west_t, perf_stats
from kline.research import buffered_long_short

ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "alpha"
ROUT = OUT / "_rolling"
COST = 0.0005
START = pd.Timestamp("2010-01-01")
YEARS = range(2013, 2027)
GAP = pd.Timedelta(days=90)
MIN_DAYS = 250
N_PRIOR = 148
PERIODS = {"2013–2017": ("2013-01-01", "2018-01-01"), "2018–2026": ("2018-01-01", "2027-01-01"),
           "2013–2026": ("2013-01-01", "2027-01-01")}
VARIANTS = ["R_main", "R_top10", "R_exp", "R_mix", "R_w"]


def candidates() -> pd.DataFrame:
    rows = []
    for f in sorted(OUT.glob("*/result.json")):
        nm = f.parent.name
        if nm.startswith("_") or "SHUFFLED" in nm or nm.endswith("_DEV") or re.search(r"_s\d+$", nm):
            continue
        r = json.load(open(f, encoding="utf-8"))
        rows.append({"name": nm, "feat": nm.split("_")[0], "model": r["model"],
                     "h": int(r["horizon"]), "dev_ic": r["dev_ic"]})
    return pd.DataFrame(rows)


def ranked(name: str) -> pd.Series:
    s = pd.read_parquet(OUT / name / "pred.parquet")["score"]
    return s.groupby(level="date").rank(pct=True) - 0.5


def build_matrix(names, idx: pd.MultiIndex) -> np.ndarray:
    """所有候選的百分位，對齊到同一個索引（float16 省記憶體，百分位精度足夠排序）。"""
    M = np.full((len(idx), len(names)), np.nan, dtype=np.float16)
    for j, nm in enumerate(names):
        M[:, j] = ranked(nm).reindex(idx).values.astype(np.float16)
        if (j + 1) % 20 == 0:
            print(f"  載入 {j + 1}/{len(names)}", flush=True)
    return M


def ic_cache(names, M, idx, p, eh) -> pd.DataFrame:
    f = ROUT / f"ic_cache_h{eh}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    fwd = p[f"fwd_{eh}"].reindex(idx)
    cols = {}
    for j, nm in enumerate(names):
        s = pd.Series(M[:, j].astype(np.float32), index=idx).dropna()
        cols[nm] = daily_ic(s, fwd.loc[s.index])
        if (j + 1) % 10 == 0:
            print(f"  IC h{eh} {j + 1}/{len(names)}", flush=True)
    D = pd.DataFrame(cols).sort_index()
    D.to_parquet(f)
    return D


def select(variant: str, IC: pd.DataFrame, cand: pd.DataFrame, T: pd.Timestamp, eh: int) -> dict:
    lo = START if variant == "R_exp" else T - pd.DateOffset(years=3)
    win = IC[(IC.index >= lo) & (IC.index < T - GAP)]
    ok = win.notna().sum() >= MIN_DAYS
    t = pd.Series({c: newey_west_t(win[c].values, eh) for c in win.columns[ok]}).dropna()
    t = t.sort_values(ascending=False)
    if variant in ("R_main", "R_exp"):
        return {c: 1.0 for c in t.index[:5]}
    if variant == "R_top10":
        return {c: 1.0 for c in t.index[:10]}
    if variant == "R_mix":
        model = cand.set_index("name")["model"]
        lg = [c for c in t.index if model[c] == "lgbm"][:3]
        li = [c for c in t.index if model[c] != "lgbm"][:3]
        return {c: 1.0 for c in lg + li}
    if variant == "R_w":
        pos = t[t > 0]
        return {c: float(v) for c, v in pos.items()}
    raise ValueError(variant)


def composite(sel_by_year: dict, names, M, idx) -> pd.Series:
    col = {n: j for j, n in enumerate(names)}
    d = idx.get_level_values("date")
    out = np.full(len(idx), np.nan, dtype=np.float32)
    for y, sel in sel_by_year.items():
        rows = np.where(d.year == y)[0]
        if not sel:
            continue
        js = [col[c] for c in sel]
        w = np.array(list(sel.values()), dtype=np.float32)
        X = M[rows][:, js].astype(np.float32)
        W = np.where(np.isnan(X), 0, w)
        num = np.nansum(X * w, axis=1)
        den = W.sum(axis=1)
        out[rows] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return pd.Series(out, index=idx).dropna()


def evaluate3(score: pd.Series, p: pd.DataFrame, eh: int) -> tuple[dict, pd.Series, pd.Series]:
    """IC、只做多／多空 Sharpe、年化、換手；三個期間。回傳 (結果, 每日 IC, 只做多日報酬)。"""
    score = score[score.index.get_level_values("date") >= PERIODS["2013–2026"][0]]
    ic = daily_ic(score, p.loc[score.index, f"fwd_{eh}"]).dropna()
    S = score.unstack("ticker")
    R = p.loc[score.index, "trade_ret"].unstack("ticker").reindex_like(S)
    every = max(5, min(eh, 20))
    res, nets = {}, {}
    for lo, tag in ((True, "lo"), (False, "ls")):
        b = buffered_long_short(S, R, COST, every, 1, 0.2, 0.2, lo)
        nets[tag] = b["net"]
        res[f"{tag}_turnover"] = b["turnover_yr"]
    for per, (a, z) in PERIODS.items():
        x = ic[(ic.index >= a) & (ic.index < z)]
        res[f"{per}|IC"] = x.mean()
        res[f"{per}|IC_t"] = newey_west_t(x.values, eh)
        for tag in ("lo", "ls"):
            n = nets[tag]
            st = perf_stats(n[(n.index >= a) & (n.index < z)])
            res[f"{per}|{tag}_SR"] = st["sharpe"]
            res[f"{per}|{tag}_年化"] = st["cagr"]
            if tag == "lo":
                res[f"{per}|lo_MDD"] = st["mdd"]
    return res, ic, nets["lo"]


def static_e5(cand: pd.DataFrame, idx) -> tuple[pd.Series, list]:
    """加入財報前的 E_h5_top5：重建成員，有 seed 的先做 seed 平均（照原流程）。"""
    c = cand[(cand["h"] == 5) & (cand["model"] == "lgbm") & ~cand["feat"].isin(["allf", "factorf", "fund"])]
    mem = c.nlargest(5, "dev_ic")["name"].tolist()
    parts = []
    for m in mem:
        runs = [m] + [f"{m}_s{k}" for k in range(1, 10) if (OUT / f"{m}_s{k}" / "pred.parquet").exists()]
        parts.append(pd.concat([ranked(r) for r in runs], axis=1).mean(axis=1))
    s = pd.concat(parts, axis=1).mean(axis=1).dropna()
    return s[s.index.isin(idx)], mem


def main():
    ROUT.mkdir(parents=True, exist_ok=True)
    cand = candidates()
    names = cand["name"].tolist()
    print(f"候選設定 {len(names)} 組", flush=True)
    p = pd.read_parquet(ROOT / "data" / "alpha_panel.parquet", columns=["fwd_5", "fwd_20", "trade_ret"])
    idx = p.index[p.index.get_level_values("date") >= START]
    M = build_matrix(names, idx)

    rows, yearly, lo_nets = [], {}, {}
    for eh in (5, 20):
        IC = ic_cache(names, M, idx, p, eh)
        for v in VARIANTS:
            sel = {y: select(v, IC, cand, pd.Timestamp(f"{y}-01-01"), eh) for y in YEARS}
            json.dump({y: s for y, s in sel.items()}, open(ROUT / f"members_{v}_h{eh}.json", "w"),
                      indent=1, ensure_ascii=False)
            s = composite(sel, names, M, idx)
            r, ic, nlo = evaluate3(s, p, eh)
            key = f"{v}_h{eh}"
            rows.append({"方案": key, "類型": "滾動", "平均成員數": np.mean([len(x) for x in sel.values()]), **r})
            yearly[key] = ic.groupby(ic.index.year).mean()
            lo_nets[key] = nlo
            print(f"  {key}: 2018–2026 IC {r['2018–2026|IC']:.4f} 只做多 SR {r['2018–2026|lo_SR']:.2f}", flush=True)
        # 基準
        s_st, mem = static_e5(cand, idx)
        r, ic, nlo = evaluate3(s_st, p, eh)
        rows.append({"方案": f"靜態E_h5_top5_h{eh}", "類型": "基準", "平均成員數": 5, **r})
        yearly[f"靜態E_h5_top5_h{eh}"] = ic.groupby(ic.index.year).mean()
        s_ew = pd.Series(np.nanmean(M.astype(np.float32), axis=1), index=idx).dropna()
        r, ic, nlo = evaluate3(s_ew, p, eh)
        rows.append({"方案": f"全部等權_h{eh}", "類型": "基準", "平均成員數": len(names), **r})
        yearly[f"全部等權_h{eh}"] = ic.groupby(ic.index.year).mean()
        print(f"  基準 h{eh} 完成", flush=True)
    json.dump(mem, open(ROUT / "static_E_h5_top5_members.json", "w"), ensure_ascii=False)
    tab = pd.DataFrame(rows)
    tab.to_csv(ROUT / "results.csv", index=False, encoding="utf-8-sig")
    yr = pd.DataFrame(yearly).round(4)
    yr.to_csv(ROUT / "yearly_ic.csv", encoding="utf-8-sig")

    # 多重比較：候選設定各自 h 的只做多日 Sharpe（2013–2026）＋ 10 個變體
    print("計算候選設定的只做多 Sharpe（DSR 用）…", flush=True)
    sr = []
    for j, nm in enumerate(names):
        s = pd.Series(M[:, j].astype(np.float32), index=idx).dropna()
        s = s[s.index.get_level_values("date") >= "2013-01-01"]
        S = s.unstack("ticker")
        R = p.loc[s.index, "trade_ret"].unstack("ticker").reindex_like(S)
        h = int(cand.loc[j, "h"])
        n = buffered_long_short(S, R, COST, max(5, min(h, 20)), 1, 0.2, 0.2, True)["net"]
        sr.append(n.mean() / n.std())
    sr += [lo_nets[k].mean() / lo_nets[k].std() for k in lo_nets]
    dsr = deflated_sharpe(lo_nets["R_main_h5"], np.array(sr), N_PRIOR + len(lo_nets))
    json.dump({k: float(v) for k, v in dsr.items()}, open(ROUT / "dsr.json", "w"), ensure_ascii=False)

    nb = pd.read_csv(OUT / "_ensemble" / "null_band.csv")
    pct = {}
    for _, r in tab.iterrows():
        eh = int(r["方案"].rsplit("_h", 1)[1])
        col = "hold_lo_e5" if eh <= 5 else "hold_lo_e20"
        pct[r["方案"]] = (nb[col] < r["2018–2026|lo_SR"]).mean()
    tab["雜訊百分位(2018–2026只做多)"] = tab["方案"].map(pct)
    tab.to_csv(ROUT / "results.csv", index=False, encoding="utf-8-sig")
    report(tab, yr, dsr, mem, names)


def report(tab, yr, dsr, mem, names):
    L = ["# 滾動挑選組合模型：完整評估\n",
         "## 0. 規則（事先寫定，見 `rolling_select.py` 開頭）\n",
         f"- 候選：{len(names)} 組基本設定；每年 1/1 依「T 前 3 年（R_exp 為從 2010 起）到 T−90 天」的每日 IC "
         "Newey-West t 值重選成員，用在當年",
         "- 變體：R_main（前 5，主規則）、R_top10、R_exp（擴張視窗）、R_mix（樹 3＋線性 3）、R_w（t>0，權重∝t）；"
         "評估週期 5 日（主）與 20 日",
         "- 基準：靜態 E_h5_top5（加入財報前、只用 2010–2017 挑一次）、全部設定等權平均",
         "- 組合：只做多前 20%（扣成分股等權）／多空，緩衝 0.2，每 max(5, min(h, 20)) 天檢查，單邊成本 0.05%",
         "- **2018–2026 已經看過很多次，所有數字都偏樂觀**；靜態 E_h5_top5 在 2013–2017 是挑選時看過的資料（樣本內）\n"]
    for per in PERIODS:
        cols = ["方案", "平均成員數", f"{per}|IC", f"{per}|IC_t", f"{per}|lo_SR", f"{per}|lo_年化",
                f"{per}|lo_MDD", f"{per}|ls_SR"]
        t = tab[cols].copy()
        t.columns = [c.split("|")[-1] for c in cols]
        if per == "2018–2026":
            t["雜訊百分位"] = tab["雜訊百分位(2018–2026只做多)"]
        t["只做多年換手"] = tab["lo_turnover"]
        L += [f"## {per}\n", md(t), ""]
    L += ["## 多重比較校正（主規則 R_main、5 日、2013–2026 只做多）\n",
          md(pd.DataFrame([{"試驗次數 N": dsr["N"], "SR 年化": dsr["SR年化"],
                            "運氣門檻 SR": dsr["運氣門檻SR年化"], "DSR": dsr["DSR"]}])), "",
          "DSR > 0.95 才代表扣掉「試很多組」的運氣後仍顯著。\n",
          "## 逐年 IC\n", md(yr, index=True), ""]
    mm = json.load(open(ROUT / "members_R_main_h5.json", encoding="utf-8"))
    L += ["## R_main（5 日）每年選中的成員\n",
          md(pd.DataFrame([{"年": y, "成員": ", ".join(s)} for y, s in mm.items()])), "",
          f"靜態 E_h5_top5 成員：{', '.join(mem)}\n"]
    notes = ROUT / "ROLLING_NOTES.md"
    if notes.exists():
        L += [notes.read_text(encoding="utf-8")]
    (ROUT / "ROLLING_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        tab = pd.read_csv(ROUT / "results.csv")
        yr = pd.read_csv(ROUT / "yearly_ic.csv", index_col=0)
        dsr = json.load(open(ROUT / "dsr.json", encoding="utf-8"))
        mem = json.load(open(ROUT / "static_E_h5_top5_members.json", encoding="utf-8"))
        report(tab, yr, dsr, mem, candidates()["name"].tolist())
    else:
        main()
