"""建 S&P 500 point-in-time panel：K 線特徵 + 價格因子 + 產業相對特徵 + 大盤背景 + 多種標籤。

列 = (date, ticker)，只保留「當天是 S&P 500 成分股」且有價格的列。
所有個股特徵每天做跨股百分位排名（-0.5~0.5）；大盤特徵保留原值。
標籤（未來資訊，只能當 y）：
  fwd_{h}    t+1 開盤 → t+1+h 開盤的 log 報酬
  trade_ret  t+1 開盤 → t+2 開盤（回測用）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from kline.data import load_one
from kline.factors import PRICE_FACTORS, price_factors
from kline.features import feature_columns, make_features, market_features
from kline.universe import membership_matrix

HORIZONS = (5, 20, 60)
SECTOR_REL = ["mom_12_1", "rmom_12_1", "mom_3_1", "rev_21", "rev_5", "vol_60", "hi52", "dvol_21",
              "ret20", "ma20_dist"]


def build(data_dir: Path, start: str = "2000-01-01") -> pd.DataFrame:
    raw_dir = data_dir / "raw"
    iv = pd.read_csv(data_dir / "sp500_membership.csv", parse_dates=["start", "end"])
    sectors = pd.read_csv(data_dir / "sp500_sectors_pit.csv").set_index("ticker")["sector"]
    # 查不到產業的（全部是已被移除的股票）直接排除：若歸成 Unknown，這一組＝「未來會被移除」，會洩漏
    ever = [t for t in sorted(iv["ticker"].unique())
            if (raw_dir / f"{t}.csv").exists() and isinstance(sectors.get(t), str)]
    spy = load_one("SPY", start, raw_dir)
    vix = load_one("^VIX", start, raw_dir, need_volume=False)
    dates = spy.index[spy.index >= start]
    M = membership_matrix(iv, dates, ever)
    frames = ((t, load_one(t, start, raw_dir)) for t in ever)
    p = assemble(frames, M, sectors, spy, vix)
    return p[p.index.get_level_values("date") >= pd.Timestamp("2001-01-01")]


def assemble(frames, M: pd.DataFrame, sectors: pd.Series, spy: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    """frames：(ticker, 日K DataFrame) 的序列；M：date × ticker 的成分股矩陣。
    研究（build）和每日上線（prod/daily.py）共用，確保特徵算法完全一樣。"""
    mkt_r = np.log(spy["Close"] / spy["Close"].shift(1))
    parts = []
    for i, (t, df) in enumerate(frames):
        if len(df) < 300 or t not in M.columns:
            continue
        k = make_features(df, 5).drop(columns=["fwd_ret", "trade_ret"])
        f = pd.concat([k, price_factors(df, mkt_r)], axis=1)
        o = df["Open"].astype(float)
        for h in HORIZONS:
            f[f"fwd_{h}"] = np.log(o.shift(-1 - h) / o.shift(-1))
        f["trade_ret"] = o.shift(-2) / o.shift(-1) - 1
        f["vol_60_raw"] = f["vol_60"]                     # 風險調整目標用的原始波動（不當特徵）
        mem = M[t].reindex(f.index).fillna(False).astype(bool)
        f = f[mem.values]
        if f.empty:
            continue
        f = f.astype(np.float32)
        f["ticker"] = t
        parts.append(f)
        if (i + 1) % 100 == 0:
            print(f"  特徵 {i + 1}", flush=True)
    p = pd.concat(parts).reset_index().set_index(["date", "ticker"]).sort_index()
    del parts
    p["sector"] = p.index.get_level_values("ticker").map(sectors).fillna("Unknown")

    labels = [f"fwd_{h}" for h in HORIZONS] + ["trade_ret", "vol_60_raw"]
    feats = [c for c in p.columns if c not in labels and c != "sector"]
    # 產業相對：個股值 − 同日同產業中位數；產業動能：同產業平均
    g = p.groupby([p.index.get_level_values("date"), p["sector"]])
    for c in SECTOR_REL:
        p[f"{c}_sx"] = (p[c] - g[c].transform("median")).astype(np.float32)
    p["ind_mom_12_1"] = g["mom_12_1"].transform("mean").astype(np.float32)
    p["ind_rev_21"] = g["rev_21"].transform("mean").astype(np.float32)
    feats += [f"{c}_sx" for c in SECTOR_REL] + ["ind_mom_12_1", "ind_rev_21"]

    print("  跨股排名…", flush=True)
    bydate = p.groupby(level="date")
    for i in range(0, len(feats), 10):
        ch = feats[i:i + 10]
        p[ch] = (bydate[ch].rank(pct=True) - 0.5).astype(np.float32)

    mk = market_features(spy, vix).reindex(p.index.get_level_values("date")).astype(np.float32)
    mk.index = p.index
    p = pd.concat([p, mk.add_prefix("m_")], axis=1)
    return p


def feature_sets(p: pd.DataFrame) -> dict[str, list[str]]:
    labels = {c for c in p.columns if c.startswith("fwd_")} | {"trade_ret", "sector", "vol_60_raw"}
    mcols = [c for c in p.columns if c.startswith("m_")]
    sx = [c for c in p.columns if c.endswith("_sx") or c.startswith("ind_")]
    kl = [c for c in p.columns if c not in labels and c not in mcols and c not in sx
          and c not in PRICE_FACTORS]
    return {
        "kline": kl + mcols,                                   # 之前的 K 線特徵（對照組）
        "factor": PRICE_FACTORS + mcols,                       # 只用學術價格因子
        "all": kl + PRICE_FACTORS + sx + mcols,                # 全部 + 產業相對
    }


if __name__ == "__main__":
    d = Path(__file__).resolve().parents[1] / "data"
    p = build(d)
    p.to_parquet(d / "alpha_panel.parquet")
    fs = feature_sets(p)
    print(p.shape, {k: len(v) for k, v in fs.items()})
    print(p.groupby(level="date").size().describe())
