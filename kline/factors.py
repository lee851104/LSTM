"""學術上驗證過的價格因子（只用 t 日收盤以前的資料）。

動能類：12-1 / 6-1 / 3-1 個月動能、殘差動能（扣掉大盤 beta 後）、52 週高點距離、季節性
反轉類：1 週、1 個月反轉
風險類：總波動、特質波動、beta、下檔 beta、偏態、MAX（彩券效應）
流動性：成交金額（規模代理）、Amihud 非流動性、異常成交量
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_FACTORS = [
    "mom_12_1", "mom_6_1", "mom_3_1", "rmom_12_1", "rmom_6_1", "hi52", "seas",
    "rev_5", "rev_21",
    "vol_60", "vol_252", "ivol_60", "beta_252", "dbeta_252", "skew_60", "max_21",
    "dvol_21", "amihud_21", "vol_shock",
]


def price_factors(df: pd.DataFrame, mkt_r: pd.Series) -> pd.DataFrame:
    c, v = df["Close"].astype(float), df["Volume"].astype(float)
    lc = np.log(c)
    r = lc.diff()
    m = mkt_r.reindex(r.index)
    f = pd.DataFrame(index=df.index)

    f["mom_12_1"] = lc.shift(21) - lc.shift(252)
    f["mom_6_1"] = lc.shift(21) - lc.shift(126)
    f["mom_3_1"] = lc.shift(21) - lc.shift(63)
    f["rev_5"] = -(lc - lc.shift(5))
    f["rev_21"] = -(lc - lc.shift(21))
    f["hi52"] = c / df["High"].rolling(252, min_periods=200).max() - 1

    var_m = m.rolling(252, min_periods=200).var()
    beta = r.rolling(252, min_periods=200).cov(m) / (var_m + 1e-12)
    f["beta_252"] = beta
    down = m.where(m < 0)
    f["dbeta_252"] = r.where(m < 0).rolling(252, min_periods=60).cov(down) / \
        (down.rolling(252, min_periods=60).var() + 1e-12)
    # 殘差報酬：用「前一天以前估計的 beta」避免同期偷看
    res = r - beta.shift(1) * m
    rs = res.rolling(231, min_periods=180).sum().shift(21)            # t-252 .. t-21
    f["rmom_12_1"] = rs / (res.rolling(231, min_periods=180).std().shift(21) * np.sqrt(231) + 1e-9)
    rs6 = res.rolling(105, min_periods=80).sum().shift(21)
    f["rmom_6_1"] = rs6 / (res.rolling(105, min_periods=80).std().shift(21) * np.sqrt(105) + 1e-9)
    f["ivol_60"] = res.rolling(60, min_periods=40).std()

    f["vol_60"] = r.rolling(60, min_periods=40).std()
    f["vol_252"] = r.rolling(252, min_periods=200).std()
    f["skew_60"] = r.rolling(60, min_periods=40).skew()
    f["max_21"] = r.rolling(21).max()

    dv = c * v
    f["dvol_21"] = np.log(dv.rolling(21).mean())
    f["amihud_21"] = np.log((r.abs() / (dv + 1)).rolling(21).mean() + 1e-15)
    f["vol_shock"] = np.log(v.rolling(5).mean() / v.rolling(252, min_periods=120).mean())

    # 季節性（Heston-Sadka）：過去 1–5 年「同一段日曆期間之後 21 天」的平均報酬
    seas = [lc.shift(252 * k - 21) - lc.shift(252 * k) for k in range(1, 6)]
    f["seas"] = pd.concat(seas, axis=1).mean(axis=1, skipna=True)
    return f.replace([np.inf, -np.inf], np.nan).astype(np.float32)
