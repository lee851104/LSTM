"""進階驗證：
1. 已知因子檢查：訊號是不是只是「短期反轉／動能／低波動／規模」換個樣子？
2. 降低成本：調倉頻率、分數平滑、緩衝帶（不輕易換股）對淨 Sharpe 的影響。
3. PCA 殘差報酬：扣掉市場共同因子後的個股報酬（可當新的預測目標）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kline.evaluate import newey_west_t, perf_stats

TRADING_DAYS = 252


# --------------------------------------------------------------------------- 已知因子
FACTOR_NAMES = {
    "rev5": "短期反轉（1週）", "rev21": "短期反轉（1個月）", "mom": "動能（12-1個月）",
    "lowvol": "低波動", "size": "規模（成交金額）", "beta": "低Beta",
}


def known_factors(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """學術界常見的價量因子，都在 t 日收盤可得。數值越大＝因子預期越好。"""
    out = []
    spy_r = None
    for t, df in raw.items():
        c, v = df["Close"], df["Volume"]
        r = np.log(c / c.shift(1))
        f = pd.DataFrame(index=df.index)
        f["rev5"] = -np.log(c / c.shift(5))
        f["rev21"] = -np.log(c / c.shift(21))
        f["mom"] = np.log(c.shift(21) / c.shift(252))
        f["lowvol"] = -r.rolling(60).std()
        f["size"] = np.log((c * v).rolling(20).mean())
        f["_r"] = r
        f["ticker"] = t
        out.append(f)
    f = pd.concat(out).reset_index().set_index(["date", "ticker"]).sort_index()
    mkt = f["_r"].groupby(level="date").mean()
    m = mkt.reindex(f.index.get_level_values("date")).values
    f["_m"] = m
    g = f.groupby(level="ticker")
    cov = g.apply(lambda x: x["_r"].rolling(120).cov(x["_m"])).droplevel(0)
    var = g["_m"].transform(lambda s: s.rolling(120).var())
    f["beta"] = -(cov.reindex(f.index) / var)
    return f.drop(columns=["_r", "_m"])


def _ranks(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(level="date").rank(pct=True) - 0.5


def factor_neutrality(df: pd.DataFrame, score: str, horizon: int) -> dict:
    """df 需含 score、fwd_ret 與 FACTOR_NAMES 各欄，index=(date, ticker)。
    回傳：與各因子的相關、各因子自己的 IC、扣掉因子後殘差訊號的 IC、Fama-MacBeth 迴歸係數 t 值。"""
    facs = list(FACTOR_NAMES)
    d = df.dropna(subset=[score, "fwd_ret"] + facs)
    R = _ranks(d[[score, "fwd_ret"] + facs])
    corr, ic_f = {}, {k: [] for k in facs}
    res_ic, fm = [], []
    for _, g in R.groupby(level="date"):
        if len(g) < 20:
            continue
        s, y, F = g[score].values, g["fwd_ret"].values, g[facs].values
        for j, k in enumerate(facs):
            ic_f[k].append(np.corrcoef(F[:, j], y)[0, 1])
        X = np.column_stack([np.ones(len(g)), F])
        beta, *_ = np.linalg.lstsq(X, s, rcond=None)
        resid = s - X @ beta
        res_ic.append(np.corrcoef(resid, y)[0, 1] if resid.std() > 1e-9 else np.nan)
        Xa = np.column_stack([np.ones(len(g)), s, F])
        b, *_ = np.linalg.lstsq(Xa, y, rcond=None)
        fm.append(b[1:])
    corr = R.groupby(level="date").apply(
        lambda g: g[facs].corrwith(g[score])).mean()
    raw_ic = R.groupby(level="date").apply(lambda g: np.corrcoef(g[score], g["fwd_ret"])[0, 1])
    fm = np.array(fm)
    res_ic = np.array(res_ic)
    rows = [{"項目": "模型訊號（原始）", "IC": raw_ic.mean(), "t": newey_west_t(raw_ic.values, horizon)},
            {"項目": "模型訊號（扣掉 6 個已知因子後）", "IC": np.nanmean(res_ic),
             "t": newey_west_t(res_ic, horizon)}]
    for k in facs:
        a = np.array(ic_f[k])
        rows.append({"項目": f"因子：{FACTOR_NAMES[k]}", "IC": np.nanmean(a), "t": newey_west_t(a, horizon)})
    fm_tab = pd.DataFrame({"變數": ["模型訊號"] + [FACTOR_NAMES[k] for k in facs],
                           "平均係數": fm.mean(0),
                           "t": [newey_west_t(fm[:, j], horizon) for j in range(fm.shape[1])]})
    corr_tab = pd.DataFrame({"因子": [FACTOR_NAMES[k] for k in facs], "與模型訊號的相關": corr.values})
    return {"ic": pd.DataFrame(rows), "fama_macbeth": fm_tab, "corr": corr_tab}


# --------------------------------------------------------------------------- 降低成本
def buffered_long_short(score: pd.DataFrame, ret: pd.DataFrame, cost: float, every: int = 5,
                        smooth: int = 1, q: float = 0.2, buffer: float = 0.0,
                        long_only: bool = False) -> dict:
    """score/ret：date × ticker 矩陣。ret[t] = t 日決定的部位賺到的報酬（t+1 開 → t+2 開）。
    - every：每幾天檢查一次換股
    - smooth：分數先做 EMA 平滑
    - buffer：緩衝帶。進場要排前 q，出場要掉到前 q+buffer 之外（減少來回換股）
    - long_only：只做多前 q，報酬扣掉等權平均（＝相對大盤的超額報酬）"""
    s = score.ewm(span=smooth, min_periods=1).mean() if smooth > 1 else score
    rk = s.rank(axis=1, pct=True)
    n = len(score.columns)
    L = np.zeros(n, bool)
    S = np.zeros(n, bool)
    W = np.zeros(score.shape)
    for i in range(len(rk)):
        r = rk.values[i]
        ok = ~np.isnan(r)
        if i % every == 0 and ok.sum() >= 10:
            L = ok & ((r > 1 - q) | (L & (r > 1 - q - buffer)))
            S = ok & ((r <= q) | (S & (r <= q + buffer)))
        L &= ok
        S &= ok
        w = np.zeros(n)
        if L.any():
            w[L] = 1 / L.sum()
        if not long_only and S.any():
            w[S] = -1 / S.sum()
        W[i] = w
    W = pd.DataFrame(W, index=score.index, columns=score.columns)
    turn = W.diff().abs().sum(axis=1).fillna(W.abs().sum(axis=1))
    R = ret.reindex_like(W).fillna(0)
    gross = (W * R).sum(axis=1)
    if long_only:
        gross = gross - R.where(score.notna()).mean(axis=1).fillna(0)
    net = gross - turn * cost
    g, nt = perf_stats(gross), perf_stats(net)
    return {"gross_sharpe": g["sharpe"], "net_sharpe": nt["sharpe"], "net_cagr": nt["cagr"],
            "net_mdd": nt["mdd"], "turnover_yr": turn.mean() * TRADING_DAYS, "net": net}


# --------------------------------------------------------------------------- PCA 殘差報酬
def pca_residual_returns(ret: pd.DataFrame, k: int = 5, window: int = 252, refit: int = 21):
    """每 refit 天用過去 window 天的報酬估計前 k 個主成分（市場、產業、風格等共同因子），
    再把每天的報酬投影掉這些成分，剩下的就是個股特有的殘差報酬。只用過去資料估計，不偷看未來。"""
    R = ret.values
    out = np.full_like(R, np.nan)
    V = None
    for i in range(window, len(R)):
        if (i - window) % refit == 0:
            hist = R[i - window:i]
            cols = ~np.isnan(hist).any(0)
            H = hist[:, cols] - hist[:, cols].mean(0)
            _, _, vt = np.linalg.svd(H, full_matrices=False)
            V, vcols = vt[:k].T, cols
        r = R[i]
        m = vcols & ~np.isnan(r)
        if m.sum() < k + 5:
            continue
        Vm = V[m[vcols]]
        x = r[m]
        coef, *_ = np.linalg.lstsq(Vm, x - x.mean(), rcond=None)
        out[i, m] = x - x.mean() - Vm @ coef
    return pd.DataFrame(out, index=ret.index, columns=ret.columns)
