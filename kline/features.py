"""K 線 + 成交量特徵與標籤。

所有特徵都是「無尺度」的（比率、報酬、z-score），不同股票、不同價位可以混在一起訓練。
特徵在第 t 根 K 棒收盤後才算得出來；交易假設在 t+1 開盤進場，避免偷看未來。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 單根 K 棒的形狀與量（序列模型可以只吃這些，讓模型自己學型態）
BAR_FEATURES = [
    "ret1", "gap", "body", "upper", "lower", "range", "clv", "body_ratio",
    "v_chg", "v_ma5r", "v_ma20r", "v_z20",
]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return up / (up + dn + 1e-12) - 0.5


def make_features(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    o, h, l, c, v = (df[k].astype(float) for k in ["Open", "High", "Low", "Close", "Volume"])
    pc = c.shift(1)
    rng = (h - l).replace(0, np.nan)
    top, bot = np.maximum(o, c), np.minimum(o, c)

    f = pd.DataFrame(index=df.index)
    # ---- 單根 K 棒形狀 ----
    f["ret1"] = np.log(c / pc)
    f["gap"] = np.log(o / pc)                      # 跳空
    f["body"] = (c - o) / pc                       # 實體（正=紅K）
    f["upper"] = (h - top) / pc                    # 上影線
    f["lower"] = (bot - l) / pc                    # 下影線
    f["range"] = (h - l) / pc                      # 振幅
    f["clv"] = (((c - l) - (h - c)) / rng).fillna(0)       # 收盤在當日區間的位置 -1~1
    f["body_ratio"] = ((c - o) / rng).fillna(0)            # 實體佔振幅比例

    # ---- 成交量 ----
    lv = np.log(v)
    f["v_chg"] = lv.diff()
    f["v_ma5r"] = np.log(v / v.rolling(5).mean())
    f["v_ma20r"] = np.log(v / v.rolling(20).mean())
    f["v_z20"] = (lv - lv.rolling(20).mean()) / (lv.rolling(20).std() + 1e-9)
    f["v_trend"] = np.log(v.rolling(5).mean() / v.rolling(60).mean())   # 量能趨勢
    f["pv_corr20"] = f["ret1"].rolling(20).corr(f["v_chg"])             # 價量相關
    sv = np.sign(f["ret1"]).fillna(0) * v
    f["obv20"] = sv.rolling(20).sum() / v.rolling(20).sum()             # OBV 斜率（正規化）
    tp = (h + l + c) / 3
    mf = tp * v
    pos_mf = mf.where(tp > tp.shift(1), 0).rolling(14).sum()
    f["mfi14"] = pos_mf / (mf.rolling(14).sum() + 1e-9) - 0.5          # 資金流量指標
    f["vol_price_up"] = f["body"] * f["v_ma20r"]                        # 帶量紅K / 帶量黑K

    # ---- 多週期趨勢 / 波動 ----
    for n in (5, 20, 60):
        f[f"ret{n}"] = np.log(c / c.shift(n))
        f[f"ma{n}_dist"] = c / c.rolling(n).mean() - 1
    f["vol20"] = f["ret1"].rolling(20).std()
    f["vol_ratio"] = f["ret1"].rolling(5).std() / (f["vol20"] + 1e-9)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f["atr14"] = tr.rolling(14).mean() / c
    f["rsi14"] = _rsi(c)
    f["hi20_dist"] = c / h.rolling(20).max() - 1
    f["lo20_dist"] = c / l.rolling(20).min() - 1
    f["hi250_dist"] = c / h.rolling(250, min_periods=120).max() - 1

    # ---- 經典 K 線型態（0/1）----
    ab = (c - o).abs()
    f["doji"] = (ab <= 0.1 * (h - l)).astype(float)
    f["hammer"] = ((bot - l) >= 2 * ab) & ((h - top) <= ab)
    f["shooting_star"] = ((h - top) >= 2 * ab) & ((bot - l) <= ab)
    po, pcl = o.shift(1), c.shift(1)
    f["engulf_bull"] = (c > o) & (pcl < po) & (c >= po) & (o <= pcl)
    f["engulf_bear"] = (c < o) & (pcl > po) & (c <= po) & (o >= pcl)
    for k in ["hammer", "shooting_star", "engulf_bull", "engulf_bear"]:
        f[k] = f[k].astype(float)

    # ---- 標籤（未來資訊，只能當 y）----
    # 收盤 t 出訊號 → t+1 開盤進場 → 持有 horizon 天到 t+1+horizon 開盤
    f["fwd_ret"] = np.log(o.shift(-1 - horizon) / o.shift(-1))
    # 回測用：t 決定的部位實際賺到的一天報酬（t+1 開盤 → t+2 開盤）
    f["trade_ret"] = o.shift(-2) / o.shift(-1) - 1
    return f.replace([np.inf, -np.inf], np.nan)


def feature_columns(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns if c not in ("fwd_ret", "trade_ret", "y")]


def add_lags(f: pd.DataFrame, cols: list[str], lags=(1, 2, 3)) -> pd.DataFrame:
    """給樹模型 / 線性模型看前幾根 K 棒（序列模型不需要）。"""
    extra = {f"{c}_l{k}": f[c].shift(k) for c in cols for k in lags}
    return pd.concat([f, pd.DataFrame(extra, index=f.index)], axis=1)


def market_features(index_df: pd.DataFrame, vix: pd.DataFrame | None = None) -> pd.DataFrame:
    """大盤背景：多空格局、大盤波動、恐慌指數。同一天所有股票共用。"""
    c, v = index_df["Close"], index_df["Volume"]
    r = np.log(c / c.shift(1))
    m = pd.DataFrame(index=index_df.index)
    m["mkt_ret1"] = r
    for n in (5, 20, 60):
        m[f"mkt_ret{n}"] = np.log(c / c.shift(n))
    m["mkt_ma50_dist"] = c / c.rolling(50).mean() - 1
    m["mkt_ma200_dist"] = c / c.rolling(200).mean() - 1
    m["mkt_vol20"] = r.rolling(20).std()
    m["mkt_vol_ratio"] = r.rolling(5).std() / (m["mkt_vol20"] + 1e-9)
    m["mkt_v_ma20r"] = np.log(v / v.rolling(20).mean())
    m["mkt_dd250"] = c / c.rolling(250, min_periods=120).max() - 1
    if vix is not None:
        vc = vix["Close"].reindex(m.index).ffill()
        m["vix"] = np.log(vc)
        m["vix_z60"] = (vc - vc.rolling(60).mean()) / (vc.rolling(60).std() + 1e-9)
        m["vix_chg5"] = np.log(vc / vc.shift(5))
    return m.replace([np.inf, -np.inf], np.nan)


def build_panel(raw: dict[str, pd.DataFrame], horizon: int, target: str = "abs",
                lags: bool = True, market: pd.DataFrame | None = None,
                xs_rank: bool = False, pca_k: int = 5, sectors: dict[str, str] | None = None,
                peer: bool = False) -> pd.DataFrame:
    """所有股票疊成長表 (date, ticker)。
    target:
      abs  = 未來 horizon 日會不會漲
      rel  = 未來 horizon 日會不會贏過同日所有股票的中位數（去掉大盤漲跌，純看個股相對強弱）
      vol  = 未來 horizon 日波動會不會比過去 20 日大（風險/趨勢轉折的規律）
      pca  = 未來 horizon 日的「PCA 殘差報酬」會不會 > 0：先用滾動 PCA 扣掉市場、產業、風格等
             共同因子（只用過去資料估計），剩下個股自己的漲跌
    market: market_features() 的結果；會加上個股相對大盤的特徵。
    xs_rank: 個股特徵每天做跨股排名（-0.5~0.5），消除整體市場狀態造成的分布漂移。
    target="relsec"：會不會贏過「同產業」同日的中位數（需要 sectors）。
    peer：加同產業平均特徵（產業報酬、產業量能）與「相對產業」報酬（需要 sectors）。"""
    parts = []
    res_fwd = None
    if target == "pca":
        from kline.research import pca_residual_returns
        opens = pd.DataFrame({t: d["Open"] for t, d in raw.items()}).sort_index()
        res = pca_residual_returns(np.log(opens / opens.shift(1)), k=pca_k)
        # t 日訊號 → 持有 t+1 開盤到 t+1+h 開盤 = 殘差報酬 r[t+2] … r[t+1+h] 的加總
        res_fwd = res[::-1].rolling(horizon, min_periods=horizon).sum()[::-1].shift(-2)
    for t, df in raw.items():
        f = make_features(df, horizon)
        if lags:
            f = add_lags(f, BAR_FEATURES)
        if target == "vol":
            r = np.log(df["Open"] / df["Open"].shift(1))
            fut = r[::-1].rolling(horizon).std()[::-1].shift(-2)   # t+2..t+1+h 的開盤報酬波動
            f["fwd_ret"] = np.log(fut / f["vol20"])
        if market is not None:
            mk = market.reindex(f.index)
            f["rs20"] = f["ret20"] - mk["mkt_ret20"]          # 相對強弱
            f["rs60"] = f["ret60"] - mk["mkt_ret60"]
            cov = f["ret1"].rolling(60).cov(mk["mkt_ret1"])
            f["beta60"] = cov / (mk["mkt_ret1"].rolling(60).var() + 1e-12)
            f["corr60"] = f["ret1"].rolling(60).corr(mk["mkt_ret1"])
        if res_fwd is not None:
            f["fwd_ret"] = res_fwd[t].reindex(f.index)
        num = f.columns[f.dtypes == np.float64]
        f[num] = f[num].astype(np.float32)                  # 省一半記憶體（S&P 500 規模需要）
        f["ticker"] = t
        parts.append(f)
    p = pd.concat(parts).reset_index().set_index(["date", "ticker"]).sort_index()
    del parts
    sec_of = lambda q: q.index.get_level_values("ticker").map(sectors).fillna("其他")
    if peer:
        keys = [p.index.get_level_values("date"), sec_of(p)]
        for c in ("ret1", "ret5", "ret20", "v_z20"):
            p[f"sec_{c}"] = p.groupby(keys)[c].transform("mean").astype(np.float32)
        for c in ("ret1", "ret5", "ret20"):
            p[f"rel_sec_{c}"] = (p[c] - p[f"sec_{c}"]).astype(np.float32)
    stock_feats = feature_columns(p)
    if xs_rank:
        cont = [c for c in stock_feats if p[c].nunique() > 2]
        for i in range(0, len(cont), 10):                   # 分批排名，避免一次吃太多記憶體
            ch = cont[i:i + 10]
            p[ch] = (p.groupby(level="date")[ch].rank(pct=True) - 0.5).astype(np.float32)
    if market is not None:
        mk = market.reindex(p.index.get_level_values("date")).astype(np.float32)
        mk.index = p.index
        p = pd.concat([p, mk], axis=1)
    feats = feature_columns(p)
    p = p.dropna(subset=feats)                 # 去掉暖機期
    if target == "relsec":
        med = p.groupby([p.index.get_level_values("date"), sec_of(p)])["fwd_ret"].transform("median")
        p["y"] = (p["fwd_ret"] > med).astype(float)
    elif target in ("rel", "vol"):
        med = p.groupby(level="date")["fwd_ret"].transform("median") if target == "rel" else 0
        p["y"] = (p["fwd_ret"] > med).astype(float)
    else:
        p["y"] = (p["fwd_ret"] > 0).astype(float)
    p.loc[p["fwd_ret"].isna(), "y"] = np.nan
    return p
