"""財報因子（point-in-time）→ data/fund_features.parquet，索引 (date, ticker)，已做跨股百分位。

每個數字只能在「申報日（filed）的下一個交易日」以後使用；同一期如有修正，只用第一次申報。
因子：
  價值   ep（盈餘殖利率）、bm（淨值市價比）、sp（營收市值比）、cfp（營業現金流市值比）、fcfp（自由現金流）
  品質   roe、roa、gpa（毛利／資產，Novy-Marx）、accr（應計，(淨利−營業現金流)/資產，越低越好）、
         lev（負債／資產）、opm（營業利益率）
  成長   rev_yoy、ni_yoy（單季年增）、ag（資產成長，投資因子）、iss（流通股數年增＝發行新股）
  盈餘驚喜 sue（單季淨利 − 去年同季，除以過去 8 季這個差的標準差）、fdays（距最近一次申報幾天）
  規模   lmcap（log 市值）
另外做產業相對版（_sx）：ep、bm、sp、cfp、gpa、roe。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FLOW_TTM = ["revenue", "gross_profit", "op_income", "net_income", "cfo", "capex"]
STOCK = ["assets", "equity", "liabilities", "shares_out", "shares_dil"]
NO_MCAP = {"BRK-B"}                             # 股數用 A 股當量申報，市值算不準
FUND = ["ep", "bm", "sp", "cfp", "fcfp", "roe", "roa", "gpa", "accr", "lev", "opm",
        "rev_yoy", "ni_yoy", "ag", "iss", "sue", "fdays", "lmcap"]
FUND_SX = ["ep", "bm", "sp", "cfp", "gpa", "roe"]
STALE = 200                                     # 超過 200 天沒有新申報就當成缺值


def _quarter_table(q: pd.DataFrame) -> pd.DataFrame:
    """單一股票：列 = 會計期末 end，欄 = (欄位值, 欄位申報日)。"""
    v = q.pivot_table(index="end", columns="field", values="val", aggfunc="first")
    f = q.pivot_table(index="end", columns="field", values="filed", aggfunc="first")
    f.columns = [f"{c}__f" for c in f.columns]
    t = pd.concat([v, f], axis=1).sort_index()
    for c in FLOW_TTM + STOCK + ["cogs"]:
        if c not in t:
            t[c], t[f"{c}__f"] = np.nan, pd.NaT
    # 沒直接申報的用算的：毛利 = 營收 − 銷貨成本；負債 = 資產 − 股東權益（可用日取兩者較晚）
    for c, a, b in (("gross_profit", "revenue", "cogs"), ("liabilities", "assets", "equity")):
        fill = t[c].isna() & t[a].notna() & t[b].notna()
        t.loc[fill, c] = t.loc[fill, a] - t.loc[fill, b]
        t.loc[fill, f"{c}__f"] = pd.concat([pd.to_datetime(t.loc[fill, f"{a}__f"]),
                                            pd.to_datetime(t.loc[fill, f"{b}__f"])], axis=1).max(axis=1)
    return t


def _ttm(t: pd.DataFrame, c: str) -> tuple[pd.Series, pd.Series]:
    """連續 4 季加總；4 季期末要落在 250–300 天內，否則缺值。"""
    s = t[c].dropna()
    fd = t.loc[s.index, f"{c}__f"]
    ends = pd.Series(pd.DatetimeIndex(s.index).astype("datetime64[ns]"), index=s.index)
    ok = (ends - ends.shift(3)).dt.days.between(250, 300)
    val = s.rolling(4).sum().where(ok)
    filed = pd.Series(pd.to_datetime(fd).values.astype("datetime64[ns]").view("int64"), index=s.index)
    filed = pd.to_datetime(filed.rolling(4).max()).where(ok)
    return val.reindex(t.index), filed.reindex(t.index)


def _lag4(s: pd.Series) -> pd.Series:
    """同一序列「去年同季」：期末往前 330–400 天的那一季。"""
    s = s.dropna()
    out = pd.Series(np.nan, index=s.index)
    idx = s.index
    for i, e in enumerate(idx):
        j = idx[(idx < e - pd.Timedelta(days=330)) & (idx > e - pd.Timedelta(days=400))]
        if len(j):
            out.iloc[i] = s.loc[j[-1]]
    return out


def ticker_events(q: pd.DataFrame) -> pd.DataFrame:
    """單一股票：每季的財報數字和「可用日」（用到的所有欄位裡最晚的申報日）。"""
    t = _quarter_table(q)
    ev = pd.DataFrame(index=t.index)
    av = {}
    for c in FLOW_TTM:
        ev[f"ttm_{c}"], av[f"ttm_{c}"] = _ttm(t, c)
    for c in STOCK:
        ev[c], av[c] = t[c], pd.to_datetime(t[f"{c}__f"])
    ni = t["net_income"]
    ev["ni_q"], av["ni_q"] = ni, pd.to_datetime(t["net_income__f"])
    d = ni - _lag4(ni).reindex(t.index)
    ev["sue"] = d / d.rolling(8, min_periods=4).std()
    av["sue"] = av["ni_q"]
    ev["ni_yoy"] = d / _lag4(ni).reindex(t.index).abs()
    av["ni_yoy"] = av["ni_q"]
    # 第三種股數來源：單季淨利 ÷ 稀釋 EPS（多類股公司股數常缺，但 EPS 有）
    if "eps" in t:
        ok = t["eps"].abs() > 0.05
        ev["impl_sh"] = (ni / t["eps"]).where(ok & (ni / t["eps"] > 0))
        av["impl_sh"] = pd.concat([pd.to_datetime(t["net_income__f"]), pd.to_datetime(t["eps__f"])],
                                  axis=1).max(axis=1)
    else:
        ev["impl_sh"], av["impl_sh"] = np.nan, pd.NaT
    rv = t["revenue"]
    ev["rev_yoy"] = rv / _lag4(rv).reindex(t.index) - 1
    av["rev_yoy"] = pd.to_datetime(t["revenue__f"])
    for c, nm in (("assets", "ag"), ("shares_dil", "iss")):      # 稀釋加權股數＝各類股合計
        ev[nm] = t[c] / _lag4(t[c]).reindex(t.index) - 1
        av[nm] = pd.to_datetime(t[f"{c}__f"])
    return ev, pd.DataFrame(av)


def _asof(values: pd.Series, avail: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """財報值在可用日（申報日 +1 天起）之後才出現，往後延用到下一次申報，最多 STALE 天。"""
    df = pd.DataFrame({"v": values.values, "a": pd.to_datetime(avail.values)}).dropna()
    if df.empty:
        return pd.Series(np.nan, index=dates)
    df["a"] = (df["a"] + pd.Timedelta(days=1)).astype("datetime64[ns]")
    df = df.sort_values("a").drop_duplicates("a", keep="last")
    left = pd.DataFrame({"date": pd.DatetimeIndex(dates).astype("datetime64[ns]")})
    m = pd.merge_asof(left, df, left_on="date", right_on="a", direction="backward")
    stale = (m["date"] - m["a"]).dt.days > STALE
    return pd.Series(m["v"].where(~stale).values, index=dates)


def daily_factors(q: pd.DataFrame, raw_close: pd.Series, ticker: str = "") -> pd.DataFrame:
    ev, av = ticker_events(q)
    dates = raw_close.index
    D = {c: _asof(ev[c], av[c], dates) for c in ev.columns}
    last_filed = _asof(pd.Series(av.max(axis=1).values.astype("datetime64[ns]").view("int64"),
                                 index=av.index).astype(float), av.max(axis=1), dates)
    # 多類股公司（GOOGL、META…）dei 流通股數常缺；缺或和稀釋股數差太多就改用稀釋加權股數
    so, sd = D["shares_out"], D["shares_dil"]
    ratio = so / sd
    shares = so.where(ratio.between(0.5, 2.0), sd).fillna(D["impl_sh"])
    mcap = raw_close * shares
    mcap = mcap.where(mcap > 1e8)
    if ticker in NO_MCAP:
        mcap[:] = np.nan
    f = pd.DataFrame(index=dates)
    f["ep"] = D["ttm_net_income"] / mcap
    f["bm"] = D["equity"] / mcap
    f["sp"] = D["ttm_revenue"] / mcap
    f["cfp"] = D["ttm_cfo"] / mcap
    f["fcfp"] = (D["ttm_cfo"] - D["ttm_capex"].fillna(0)) / mcap
    eq = D["equity"].where(D["equity"] > 0)
    f["roe"] = D["ttm_net_income"] / eq
    f["roa"] = D["ttm_net_income"] / D["assets"]
    f["gpa"] = D["ttm_gross_profit"] / D["assets"]
    f["accr"] = -(D["ttm_net_income"] - D["ttm_cfo"]) / D["assets"]
    f["lev"] = D["liabilities"] / D["assets"]
    f["opm"] = D["ttm_op_income"] / D["ttm_revenue"].where(D["ttm_revenue"] > 0)
    for c in ("rev_yoy", "ni_yoy", "ag", "iss", "sue"):
        f[c] = D[c]
    f["iss"] = -f["iss"]                                  # 發行新股越多越差 → 取負號
    f["ag"] = -f["ag"]                                    # 資產成長越快越差
    f["fdays"] = (dates - pd.to_datetime(last_filed.values)).days.astype(float)
    f["lmcap"] = np.log(mcap)
    return f.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def build(data_dir: Path) -> pd.DataFrame:
    from kline.fundamentals import quarterly
    qq = data_dir / "fundamentals_q.parquet"
    q = pd.read_parquet(qq) if qq.exists() else quarterly(pd.read_parquet(data_dir / "fundamentals_raw.parquet"))
    idx = pd.read_parquet(data_dir / "alpha_panel.parquet", columns=["sector"])
    tick_dates = idx.reset_index().groupby("ticker")["date"]
    parts = []
    for i, (t, g) in enumerate(q.groupby("ticker")):
        rp = data_dir / "raw_unadj" / f"{t}.csv"
        if not rp.exists() or t not in tick_dates.groups:
            continue
        rc = pd.read_csv(rp, index_col=0, parse_dates=True)["raw_close"]
        f = daily_factors(g, rc, t)
        mine = pd.DatetimeIndex(tick_dates.get_group(t))
        f = f.reindex(mine)
        f["ticker"] = t
        parts.append(f.rename_axis("date"))
        if (i + 1) % 100 == 0:
            print(f"  財報因子 {i + 1}", flush=True)
    F = pd.concat(parts).reset_index().set_index(["date", "ticker"]).sort_index()
    F = F.reindex(idx.index)                               # 對齊 panel（沒財報的股票整列缺值）
    sector = idx["sector"]
    g = F.groupby([F.index.get_level_values("date"), sector])
    for c in FUND_SX:
        F[f"{c}_sx"] = (F[c] - g[c].transform("median")).astype(np.float32)
    cov = F.notna().groupby(F.index.get_level_values("date").year).mean()
    print("各年覆蓋率（有值的比例）：\n", cov[["ep", "bm", "gpa", "sue", "lmcap"]].round(2).to_string())
    bydate = F.groupby(level="date")
    cols = list(F.columns)
    F[cols] = (bydate[cols].rank(pct=True) - 0.5).astype(np.float32)
    return F


if __name__ == "__main__":
    d = Path(__file__).resolve().parents[1] / "data"
    F = build(d)
    F.to_parquet(d / "fund_features.parquet")
    print(F.shape)
