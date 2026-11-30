"""Walk-forward 驗證、預測力指標、含交易成本回測、隨機對照檢定。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

TRADING_DAYS = 252


# --------------------------------------------------------------------------- walk-forward
def walk_forward_splits(dates: pd.Series, first_test_year: int, horizon: int,
                        retrain_years: int = 1, val_frac: float = 0.15):
    """擴張視窗：用過去全部資料訓練，測試接下來 retrain_years 年。
    訓練集尾端砍掉 horizon+1 天（purge），避免標籤和測試期重疊造成洩漏。"""
    years = dates.dt.year
    ud = np.sort(dates.unique())
    last = years.max()
    for y0 in range(first_test_year, last + 1, retrain_years):
        y1 = y0 + retrain_years - 1
        test = np.where((years >= y0) & (years <= y1))[0]
        if len(test) == 0:
            continue
        first_test_date = dates.iloc[test].min()
        k = np.searchsorted(ud, first_test_date)
        cut = ud[max(0, k - horizon - 1)]
        pre = np.sort(ud[ud < cut])
        vcut = pre[int(len(pre) * (1 - val_frac))]
        vstart = pre[max(0, np.searchsorted(pre, vcut) + horizon + 1)]  # 驗證集前也 purge
        tr = np.where(dates < vcut)[0]
        va = np.where((dates >= vstart) & (dates < cut))[0]
        yield (y0, y1), tr, va, test


# --------------------------------------------------------------------------- 預測力
def newey_west_t(x: np.ndarray, lag: int) -> float:
    """自相關修正的 t 值（標籤持有 horizon 天會重疊，普通 t 值會高估）。"""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 10:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n)


def daily_ic(df: pd.DataFrame, score: str = "score") -> pd.Series:
    """每天跨股票的 Spearman IC（預測排序 vs 實際未來報酬排序）。"""
    def f(g):
        g = g.dropna(subset=[score, "fwd_ret"])
        if len(g) < 5 or g[score].nunique() < 2:
            return np.nan
        return spearmanr(g[score], g["fwd_ret"]).statistic
    return df.groupby(level="date").apply(f)


def prediction_metrics(df: pd.DataFrame, horizon: int) -> dict:
    d = df.dropna(subset=["score", "y"])
    y, p = d["y"].values, d["score"].values
    ic = daily_ic(df).dropna()
    ts_ic = d.groupby(level="ticker").apply(
        lambda g: spearmanr(g["score"], g["fwd_ret"]).statistic).mean()
    return {
        "n": len(d),
        "base_rate": y.mean(),
        "auc": roc_auc_score(y, p),
        "accuracy": accuracy_score(y, p > 0.5),
        "acc_majority": max(y.mean(), 1 - y.mean()),
        "logloss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "logloss_const": log_loss(y, np.full_like(p, y.mean())),
        "ic_mean": ic.mean(),
        "ic_ir": ic.mean() / ic.std() * np.sqrt(TRADING_DAYS),
        "ic_t_nw": newey_west_t(ic.values, horizon),
        "ic_hit": (ic > 0).mean(),
        "ts_ic_mean": ts_ic,        # 單一股票時間序列上的 IC（擇時能力）
    }


# --------------------------------------------------------------------------- 回測
def perf_stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) == 0:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / TRADING_DAYS
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    mdd = (eq / eq.cummax() - 1).min()
    return {"cagr": cagr, "vol": vol, "sharpe": r.mean() / (r.std() + 1e-12) * np.sqrt(TRADING_DAYS),
            "mdd": mdd, "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "total": eq.iloc[-1] - 1}


def rebalance_every(w: pd.Series, every: int) -> pd.Series:
    """只在每 every 個交易日調倉，其餘日子沿用上次部位（和預測週期一致，降低換手）。"""
    if every <= 1:
        return w
    ud = np.sort(w.index.get_level_values("date").unique())
    keep = set(ud[::every])
    on = w.index.get_level_values("date").isin(keep)
    return w.where(on).groupby(level="ticker").ffill()


def timing_positions(df: pd.DataFrame, threshold: float = 0.5, every: int = 1) -> pd.Series:
    """擇時：每檔股票機率 > 門檻就持有，否則空手。"""
    pos = (df["score"] > threshold).astype(float).where(df["score"].notna())
    return rebalance_every(pos, every)


def timing_returns(df: pd.DataFrame, pos: pd.Series, cost: float) -> pd.Series:
    """各股等權重組合的每日淨報酬。cost=單邊成本（每 1 單位換手）。"""
    pos = pos.fillna(0)
    turn = pos.groupby(level="ticker").diff().abs().fillna(pos.abs())
    net = pos * df["trade_ret"] - turn * cost
    return net.groupby(level="date").mean()


def long_short_returns(df: pd.DataFrame, cost: float, q: float = 0.2, every: int = 1) -> pd.Series:
    """選股：每天做多預測前 q、放空後 q（等權重），衡量跨股排序能力。"""
    s = df["score"]
    r = s.groupby(level="date").rank(pct=True)
    w = pd.Series(0.0, index=df.index)
    n = df.groupby(level="date")["score"].transform("count")
    w[r > 1 - q] = 1.0
    w[r <= q] = -1.0
    cnt = w.abs().groupby(level="date").transform("sum").replace(0, np.nan)
    w = (w / cnt * 2).where(n >= 5, 0).fillna(0)  # 多空各 1 倍
    w = rebalance_every(w, every).fillna(0)
    turn = w.groupby(level="ticker").diff().abs().fillna(w.abs())
    net = w * df["trade_ret"] - turn * cost
    return net.groupby(level="date").sum()


def permutation_test(df: pd.DataFrame, pos: pd.Series, cost: float, n_perm: int = 300,
                     seed: int = 0) -> dict:
    """把每檔股票的部位序列做隨機「循環平移」：持有比例、換手率、持有天數都不變，
    只破壞「訊號和未來報酬的時間對應」。如果模型 Sharpe 比 95% 的隨機版本還高，才算有料。"""
    rng = np.random.default_rng(seed)
    actual = perf_stats(timing_returns(df, pos, cost))["sharpe"]
    tick = df.index.get_level_values("ticker")
    groups = {t: np.where(tick == t)[0] for t in tick.unique()}
    pv = pos.fillna(0).values
    null = []
    for _ in range(n_perm):
        shifted = np.empty_like(pv)
        for ix in groups.values():
            shifted[ix] = np.roll(pv[ix], rng.integers(20, max(21, len(ix) - 20)))
        null.append(perf_stats(timing_returns(df, pd.Series(shifted, index=df.index), cost))["sharpe"])
    null = np.array(null)
    return {"sharpe": actual, "null_mean": null.mean(), "null_p95": np.quantile(null, 0.95),
            "p_value": (1 + (null >= actual).sum()) / (1 + n_perm)}


def per_year_table(df: pd.DataFrame, pos: pd.Series, cost: float) -> pd.DataFrame:
    rows = []
    strat = timing_returns(df, pos, cost)
    bh = df["trade_ret"].groupby(level="date").mean()
    yrs = strat.index.year
    for y in sorted(set(yrs)):
        d = df[df.index.get_level_values("date").year == y].dropna(subset=["score", "y"])
        if d["y"].nunique() < 2:
            continue
        s, b = strat[yrs == y], bh[bh.index.year == y]
        rows.append({"year": y, "auc": roc_auc_score(d["y"], d["score"]),
                     "ic": daily_ic(d).mean(),
                     "strat_ret": (1 + s).prod() - 1, "bh_ret": (1 + b).prod() - 1,
                     "strat_sharpe": perf_stats(s)["sharpe"], "bh_sharpe": perf_stats(b)["sharpe"],
                     "exposure": pos[d.index].mean()})
    return pd.DataFrame(rows).set_index("year")
