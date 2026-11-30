"""第一組驗證（用已經跑好的樣本外預測，不重新訓練）：
  regime  分情境看合併模型的 IC：大盤情境（VIX、多空、期間）與個股分組（波動、規模、量能、產業）
  vol     波動控管：把波動模型（vol20，AUC 0.78）轉成預期波動，拿去配置部位，看能不能降風險、提高 Sharpe
  mt      多重檢定：統計試過幾組設定，做 Holm 修正與 Deflated Sharpe Ratio
防漏檢查（標籤打亂、特徵挪一天）要重新訓練，在 experiments_robust.sh 用 run.py 跑。
用法：.venv\\Scripts\\python robustness.py [regime] [vol] [mt]   （不給＝全部）
輸出：reports/robustness/*.md
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from kline.data import load_one, load_universe
from kline.evaluate import newey_west_t, perf_stats
from kline.research import buffered_long_short

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "robustness"
S1 = ROOT / "reports" / "sp500" / "s1_rel5_xs"
COST = 0.0005
H = 5


def md(df, fmt="{:.4f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) and pd.notna(v)
                                     else ("—" if isinstance(v, float) else str(v)) for v in r.values) + " |")
    return "\n".join(out)


def ensemble():
    p = pd.read_csv(S1 / "predictions.csv", parse_dates=["date"],
                    usecols=["date", "ticker", "logreg", "lgbm", "fwd_ret"]).set_index(["date", "ticker"])
    p["ens"] = p.groupby(level="date")[["logreg", "lgbm"]].rank(pct=True).mean(axis=1)
    return p[["ens", "fwd_ret"]].dropna().sort_index()


def group_ic(s: pd.Series, y: pd.Series, keys, min_n=20):
    """每個 (日期[, 分組]) 的 Spearman IC 與前 20%−後 20% 的 5 日報酬差。"""
    d = pd.DataFrame({"s": s, "y": y})
    g = d.groupby(keys)
    a = g["s"].rank(pct=True)
    b = g["y"].rank(pct=True)
    d["a"] = a - a.groupby(keys).transform("mean")
    d["b"] = b - b.groupby(keys).transform("mean")
    d["ab"], d["aa"], d["bb"] = d.a * d.b, d.a ** 2, d.b ** 2
    d["top"] = np.where(a > 0.8, d.y, np.nan)
    d["bot"] = np.where(a <= 0.2, d.y, np.nan)
    agg = d.groupby(keys).agg(ab=("ab", "sum"), aa=("aa", "sum"), bb=("bb", "sum"), n=("s", "size"),
                              top=("top", "mean"), bot=("bot", "mean"))
    agg = agg[agg.n >= min_n]
    agg["ic"] = agg.ab / np.sqrt(agg.aa * agg.bb)
    agg["spread"] = agg.top - agg.bot
    return agg[["ic", "spread", "n"]]


def summarize(tab: pd.DataFrame, by: str, label: str):
    rows = []
    for k, g in tab.groupby(by):
        ic = g["ic"].values
        rows.append({label: k, "天數": len(g), "平均每天檔數": g["n"].mean(), "IC": np.nanmean(ic),
                     "t(NW)": newey_west_t(ic, H), "多空5日價差(bp)": g["spread"].mean() * 1e4})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 分情境
def part_regime():
    print("分情境 IC…", flush=True)
    p = ensemble()
    tickers = sorted(p.index.get_level_values("ticker").unique())
    raw = load_universe(tickers, "2000-01-01", ROOT / "data" / "raw")
    feats = []
    for t, df in raw.items():
        c, v = df["Close"], df["Volume"]
        r = np.log(c / c.shift(1))
        lv = np.log(v.replace(0, np.nan))
        f = pd.DataFrame({"vol60": r.rolling(60).std(), "dv20": np.log((c * v).rolling(20).mean()),
                          "vz20": (lv - lv.rolling(20).mean()) / (lv.rolling(20).std() + 1e-9)},
                         index=df.index)
        f["ticker"] = t
        feats.append(f)
    del raw
    f = pd.concat(feats).reset_index().set_index(["date", "ticker"])
    p = p.join(f, how="left")
    sec = pd.read_csv(ROOT / "data" / "sp500_sectors.csv")
    p["產業"] = p.index.get_level_values("ticker").map(dict(zip(sec.ticker, sec.sector))).fillna("其他")
    date = p.index.get_level_values("date")
    L = ["# 第一組之一：合併模型在什麼情況下有效？\n",
         "合併模型＝S&P 500 的 LightGBM＋Logistic 排名平均（樣本外，2010 年起，預測 5 日相對強弱）。"
         "IC＝每天模型排名與實際 5 日報酬排名的相關；多空價差＝同組內模型前 20% 減後 20% 的平均 5 日報酬"
         "（未扣成本）。t 值為 Newey-West 修正。\n"]

    # 個股分組：每天依特徵分三等分，各組內各算 IC
    def tq(col):
        rk = p.groupby(level="date")[col].rank(pct=True).values
        return np.where(np.isnan(rk), "缺", np.where(rk <= 1 / 3, "低", np.where(rk <= 2 / 3, "中", "高")))
    for col, name in (("vol60", "個股波動（60日）"), ("dv20", "規模（20日成交金額）"),
                      ("vz20", "量能異常度（20日 z）")):
        b = tq(col)
        tab = group_ic(p.ens, p.fwd_ret, [date, b])
        tab = tab[tab.index.get_level_values(1) != "缺"]
        tab.index.names = ["date", "組"]
        L += [f"## {name}\n", md(summarize(tab.reset_index(), "組", "三等分")), ""]
        print(f"  {name} 完成", flush=True)
    tab = group_ic(p.ens, p.fwd_ret, [date, p["產業"].values], min_n=10)
    tab.index.names = ["date", "產業"]
    st = summarize(tab.reset_index(), "產業", "產業").sort_values("IC", ascending=False)
    L += ["## 產業（同產業內排名，至少 10 檔才算）\n", md(st), ""]

    # 大盤情境：每天整體 IC，依當天的大盤狀態分組
    daily = group_ic(p.ens, p.fwd_ret, [date])
    daily.index.name = "date"
    spy = load_one("SPY", "2000-01-01", ROOT / "data" / "raw")["Close"]
    vix = load_one("^VIX", "2000-01-01", ROOT / "data" / "raw", need_volume=False)["Close"]
    d = daily.reset_index()
    vx = vix.reindex(d.date).values
    cuts = np.nanquantile(vx, [1 / 3, 2 / 3])
    d["VIX"] = np.where(vx <= cuts[0], f"低（≤{cuts[0]:.1f}）",
                        np.where(vx <= cuts[1], f"中（{cuts[0]:.1f}–{cuts[1]:.1f}）", f"高（>{cuts[1]:.1f}）"))
    ma = (spy / spy.rolling(200).mean() - 1).reindex(d.date).values
    d["大盤"] = np.where(ma > 0, "多頭（SPY 在 200 日線上）", "空頭（SPY 在 200 日線下）")
    m20 = np.log(spy / spy.shift(20)).reindex(d.date).values
    d["大盤近20日"] = np.where(m20 > 0, "上漲", "下跌")
    d["期間"] = np.where(d.date.dt.year < 2018, "2010–2017", "2018–2026")
    L += ["## 大盤情境\n", "VIX 三等分用整段期間的分位數（描述用，不是交易規則）。\n"]
    for k in ("VIX", "大盤", "大盤近20日", "期間"):
        L += [f"**{k}**\n", md(summarize(d, k, k)), ""]
    (OUT / "regime.md").write_text("\n".join(L), encoding="utf-8")
    print((OUT / "regime.md").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- 波動控管
def calibrate(pv, lr, years, test_years):
    """每個測試年只用「之前年份」的 (p_vol, 實際波動比) 估計對照表：p_vol 分 20 組，取各組實際 log 比值中位數。"""
    out = np.full(len(pv), np.nan)
    c0 = np.full(len(pv), np.nan)
    for Y in test_years:
        tr = (years < Y) & ~np.isnan(pv) & ~np.isnan(lr)
        te = (years == Y) & ~np.isnan(pv)
        if tr.sum() < 10_000 or not te.any():
            continue
        q = np.quantile(pv[tr], np.linspace(0, 1, 21))
        b = np.clip(np.searchsorted(q, pv[tr]) - 1, 0, 19)
        xm = np.array([np.median(pv[tr][b == i]) for i in range(20)])
        ym = np.array([np.median(lr[tr][b == i]) for i in range(20)])
        out[te] = np.interp(pv[te], xm, ym)
        c0[te] = np.median(lr[tr])
    return out, c0


def hold(W: pd.DataFrame, every: int) -> pd.DataFrame:
    W = W.copy()
    W.iloc[[i for i in range(len(W)) if i % every]] = np.nan
    return W.ffill().fillna(0)


def port(W, R, every=5):
    W = hold(W, every)
    turn = W.diff().abs().sum(axis=1).fillna(W.abs().sum(axis=1))
    net = (W * R.fillna(0)).sum(axis=1) - turn * COST
    return net, turn


def stats_row(name, net, turn=None, expo=None):
    s = perf_stats(net)
    return {"策略": name, "年化報酬": s["cagr"], "年化波動": s["vol"], "Sharpe": s["sharpe"],
            "最大回撤": s["mdd"], "年換手倍數": (turn.mean() * 252) if turn is not None else np.nan,
            "平均曝險": expo if expo is not None else 1.0}


def part_vol():
    print("波動控管…", flush=True)
    f = pd.read_parquet(ROOT / "data" / "app_sp500" / "frame.parquet",
                        columns=["ticker", "date", "open", "close", "p_vol"])
    f["date"] = pd.to_datetime(f["date"])
    f = f.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = f.groupby("ticker", sort=False)
    r = np.log(f.close / g.close.shift(1))
    f["vol20"] = r.groupby(f.ticker).transform(lambda s: s.rolling(20).std())
    ro = np.log(f.open / g.open.shift(1))
    f["fut"] = ro.groupby(f.ticker).transform(lambda s: s[::-1].rolling(20).std()[::-1].shift(-2))
    f["ret"] = g.open.shift(-2) / g.open.shift(-1) - 1
    f["lr"] = np.log(f.fut / f.vol20)
    yrs = f.date.dt.year.values
    # 對照表只用之前年份；最後 30 天的標籤要到隔年才知道，訓練時去掉
    lr_known = f.lr.where(f.date.dt.dayofyear < 335).values
    test_years = range(2011, int(yrs.max()) + 1)
    c, c0 = calibrate(f.p_vol.values, lr_known, yrs, test_years)
    f["c"], f["c0"] = c, c0
    f = f[(yrs >= 2011) & f.c.notna() & f.vol20.gt(0)]
    f["sig_base"] = f.vol20 * np.exp(f.c0)
    f["sig_model"] = f.vol20 * np.exp(f.c)

    L = ["# 第一組之二：用波動模型做部位控管\n",
         "波動模型（vol20）預測「未來 20 日波動會不會比過去 20 日大」，樣本外 AUC 0.78。"
         "這裡把它的機率換算成預期波動：每年只用之前年份的資料建立「機率 → 實際波動倍數」對照表，"
         "所以 2011 年起都是樣本外。對照組＝直接用過去 20 日波動當預測（最常見的做法）。\n",
         "交易：收盤決定、隔日開盤成交，每 5 天調整一次；單邊成本 0.05%。\n"]

    # 1. 預測品質
    ok = f.fut.notna()
    lf = np.log(f.fut[ok])
    q = []
    for name, col in (("過去 20 日波動（對照）", "sig_base"), ("波動模型修正後", "sig_model")):
        ls = np.log(f[col][ok])
        xs = pd.DataFrame({"a": ls.values, "b": lf.values, "d": f.date[ok].values}).groupby("d") \
            .apply(lambda x: x.a.rank().corr(x.b.rank())).mean()
        q.append({"預測方式": name, "R²（log 波動，整體）": np.corrcoef(ls, lf)[0, 1] ** 2,
                  "每天跨股排名相關": xs, "平均絕對誤差（log）": np.mean(np.abs(ls - lf))})
    L += ["## 1. 預測未來 20 日波動的準確度（2011 年起）\n", md(pd.DataFrame(q)), ""]
    print("  預測品質完成", flush=True)

    # 2. 個股層級：依預期波動配置
    piv = lambda col: f.pivot(index="date", columns="ticker", values=col)
    R, SB, SM = piv("ret"), piv("sig_base"), piv("sig_model")
    valid = SB.notna() & R.notna()
    norm_ = lambda W: W.div(W.sum(axis=1), axis=0)
    rows = []
    W_ew = norm_(valid.astype(float))
    net, tn = port(W_ew, R)
    rows.append(stats_row("等權（全部股票）", net, tn))
    ew_gross = (hold(W_ew, 5) * R.fillna(0)).sum(axis=1)
    for name, S in (("過去波動", SB), ("模型預期波動", SM)):
        net, tn = port(norm_((1 / S).where(valid)), R)
        rows.append(stats_row(f"反波動加權（{name}）", net, tn))
    for name, S in (("過去波動", SB), ("模型預期波動", SM)):
        low = S.where(valid).rank(axis=1, pct=True) <= 0.2
        net, tn = port(norm_(low.astype(float)), R)
        rows.append(stats_row(f"最低波動 20%（{name}）", net, tn))
    L += ["## 2. 個股層級：依預期波動選股／加權\n", md(pd.DataFrame(rows)), ""]

    # 3. 大盤層級：波動目標（預期波動高就降低持股）
    target = 0.15
    real = ew_gross.shift(2).rolling(20).std() * np.sqrt(252)
    adj = np.exp((f.c - f.c0).groupby(f.date).mean()).reindex(real.index)
    rows = [stats_row("等權買進持有", ew_gross - 0)]
    for name, sig in (("過去 20 日波動", real), ("模型修正後波動", real * adj)):
        e = (target / sig).clip(0, 1.5)
        e = hold(e.to_frame("e"), 5)["e"]
        net = e * ew_gross - e.diff().abs().fillna(e) * COST
        rows.append(stats_row(f"波動目標 15%（{name}）", net, e.diff().abs(), e.mean()))
    L += ["## 3. 大盤層級：波動目標（曝險＝15% ÷ 預期波動，上限 1.5 倍）\n", md(pd.DataFrame(rows)), "",
          "讀法：波動控管的目的是用差不多的報酬換到更低的波動和回撤，所以主要看 Sharpe 和最大回撤。"]
    (OUT / "vol_management.md").write_text("\n".join(L), encoding="utf-8")
    print((OUT / "vol_management.md").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- 多重檢定
def part_mt():
    print("多重檢定…", flush=True)
    rows = []
    for fp in sorted((ROOT / "reports").glob("**/summary.csv")):
        cfgp = fp.parent / "config.json"
        cfg = json.load(open(cfgp, encoding="utf-8")) if cfgp.exists() else {}
        if cfg.get("target") == "vol" or cfg.get("placebo") or cfg.get("feat_shift") or cfg.get("quick"):
            continue                        # 波動目標、防漏對照、5 檔試跑都不是「找方向訊號」的嘗試
        s = pd.read_csv(fp)
        if "ic_t_nw" not in s:
            continue
        for _, r in s.dropna(subset=["ic_t_nw"]).iterrows():
            rows.append({"實驗": str(fp.parent.relative_to(ROOT / "reports")).replace("\\", "/"),
                         "模型": r["model"], "IC": r["ic_mean"], "t": r["ic_t_nw"]})
    T = pd.DataFrame(rows)
    n = len(T)
    T["單側p"] = norm.sf(T["t"])
    order = np.argsort(T["單側p"].values)
    holm = np.empty(n)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (n - k) * T["單側p"].values[i]))
        holm[i] = run
    T["Holm修正後p"] = holm
    T["Bonferroni修正後p"] = np.minimum(1, T["單側p"] * n)
    T = T.sort_values("t", ascending=False)
    t_bonf = norm.isf(0.05 / n)

    # Deflated Sharpe：合併模型只做多（超額、扣成本），2018 年起
    grids = [pd.read_csv(p) for p in (ROOT / "reports").glob("**/cost_grid.csv")]
    nested = [pd.read_csv(p) for p in (ROOT / "reports").glob("**/cost_nested.csv")]
    n_reg = sum(len(pd.read_csv(p)) for p in (ROOT / "reports").glob("**/regularization/summary.csv"))
    n_strat = sum(len(g) for g in grids) + 48 * sum(len(x) for x in nested) + 2 * (n + n_reg)
    sr_trials = pd.concat([g["扣成本Sharpe"] for g in grids]).dropna().values / np.sqrt(252)
    p = ensemble()
    S = p["ens"].unstack("ticker")
    raw = load_universe(list(S.columns), "2000-01-01", ROOT / "data" / "raw")
    opens = pd.DataFrame({t: d["Open"] for t, d in raw.items()})
    R = (opens.shift(-2) / opens.shift(-1) - 1).reindex(index=S.index, columns=S.columns)
    te = S.index >= "2018-01-01"
    net = buffered_long_short(S[te], R[te], COST, 5, 1, 0.2, 0.0, True)["net"].dropna()
    net = net[net != 0]
    sr = net.mean() / net.std()
    g3, g4 = skew(net), kurtosis(net, fisher=False)
    v = sr_trials.var()
    gam = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - gam) * norm.ppf(1 - 1 / n_strat) + gam * norm.ppf(1 - 1 / (n_strat * np.e)))
    den = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    psr = norm.cdf(sr * np.sqrt(len(net) - 1) / den)
    dsr = norm.cdf((sr - sr0) * np.sqrt(len(net) - 1) / den)
    D = pd.DataFrame([
        {"項目": "實際 Sharpe（年化）", "值": sr * np.sqrt(252)},
        {"項目": "估計試過的策略組數 N", "值": float(n_strat)},
        {"項目": "各組 Sharpe 的標準差（年化）", "值": np.sqrt(v * 252)},
        {"項目": "純靠運氣、試 N 次的最佳 Sharpe 期望值（年化）", "值": sr0 * np.sqrt(252)},
        {"項目": "PSR：Sharpe 真的 >0 的機率（不考慮試很多次）", "值": psr},
        {"項目": "DSR：扣掉「試很多次」後，Sharpe 真的 >0 的機率", "值": dsr},
    ])
    L = ["# 第一組之三：多重檢定\n",
         f"## 1. 方向訊號的 IC 檢定（共 {n} 組模型×設定；另有 {n_reg} 組正則化設定只記錄 AUC，"
         "沒有 t 值，只算進下面的 N）\n",
         f"排除波動目標與防漏對照。單側檢定；Bonferroni 在 5% 水準需要 t > {t_bonf:.2f}。"
         f"通過 Holm 修正（p<0.05）的有 {(T['Holm修正後p'] < 0.05).sum()} 組。\n",
         md(T.head(25)), "",
         "## 2. Deflated Sharpe Ratio（合併模型只做多，超額報酬，扣成本，2018 年起）\n",
         "N＝成本參數網格的所有組合＋巢狀挑選的候選＋每個實驗的擇時與多空策略；"
         "Sharpe 的離散程度用成本網格各組估計。DSR > 0.95 才算「試了這麼多次之後仍然顯著」。\n",
         md(D), ""]
    (OUT / "multiple_testing.md").write_text("\n".join(L), encoding="utf-8")
    print((OUT / "multiple_testing.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    parts = sys.argv[1:] or ["regime", "vol", "mt"]
    for prt in parts:
        {"regime": part_regime, "vol": part_vol, "mt": part_mt}[prt]()
