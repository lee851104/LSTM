"""介面用的資料預先算好：
1. Walk-forward LightGBM（每期模型存檔，介面可算 SHAP）
   - rel5：未來 5 日會不會贏過同日中位數（相對強弱，目前方向訊號最好的設定）
   - vol20：未來 20 日波動會不會放大
2. 型態向量：每根 K 棒的 K 線+量特徵 → 標準化 → PCA(16)（相似搜尋用）→ UMAP 2D（型態地圖）
3. 未來 20 日報酬（只用來給地圖上色、統計相似型態的後續表現）

用法：.venv\\Scripts\\python app\\precompute.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from kline import evaluate as ev  # noqa: E402
from kline.data import MARKET_TICKERS, US_TICKERS, load_one, load_universe  # noqa: E402
from kline.features import build_panel, feature_columns, make_features, market_features  # noqa: E402
from kline.models import TabularModel  # noqa: E402

OUT = ROOT / "data" / "app"   # main() 可用 --quick 改成 data/app_quick
FIRST_TEST, RETRAIN = 2010, 2
START = "2000-01-01"


def walk_forward(panel: pd.DataFrame, horizon: int, name: str, kinds=("lgbm",)):
    """回傳樣本外機率。多個模型時，同一天內各自轉成排名後平均（合併模型）。
    LightGBM 每期模型存成 models/{name}_{起始年}.txt + 標準化參數（介面算 SHAP 用）。"""
    cols = feature_columns(panel)
    X = panel[cols].to_numpy(dtype=np.float32)
    y = panel["y"].values
    dates = pd.Series(panel.index.get_level_values("date"))
    preds = {k: np.full(len(panel), np.nan, dtype=np.float32) for k in kinds}
    meta = {"features": cols, "folds": [], "models": list(kinds)}
    for (y0, y1), tr, va, te in ev.walk_forward_splits(dates, FIRST_TEST, horizon, RETRAIN):
        tr, va = tr[~np.isnan(y[tr])], va[~np.isnan(y[va])]
        t0 = time.time()
        for k in kinds:
            m = TabularModel(k, X, y).fit(tr, va)
            preds[k][te] = m.predict(te)
            if k == "lgbm":
                m.m.booster_.save_model(str(OUT / "models" / f"{name}_{y0}.txt"))
                np.savez(OUT / "models" / f"{name}_{y0}_scale.npz", mu=m.mu, sd=m.sd)
        pred = combine(preds, dates)
        ok = te[~np.isnan(y[te])]
        auc = roc_auc_score(y[ok], pred[ok]) if len(np.unique(y[ok])) > 1 else np.nan
        meta["folds"].append({"start": y0, "end": y1, "auc": float(auc)})
        print(f"  {name} {y0}-{y1}  AUC {auc:.3f}  {time.time() - t0:.0f}s", flush=True)
    pred = combine(preds, dates)
    ok = ~np.isnan(pred) & ~np.isnan(y)
    meta["auc_all"] = float(roc_auc_score(y[ok], pred[ok]))
    return pred, meta


def combine(preds: dict, dates: pd.Series) -> np.ndarray:
    if len(preds) == 1:
        return next(iter(preds.values()))
    df = pd.DataFrame(preds)
    df["date"] = dates.values
    r = df.groupby("date")[list(preds)].rank(pct=True)
    return r.mean(axis=1, skipna=False).to_numpy(dtype=np.float32)


def unique_signal(score: pd.Series, fac: pd.DataFrame) -> pd.Series:
    """獨特訊號：每天把模型分數的排名，對 6 個已知因子（短期反轉、動能、低波動…）的排名做迴歸，
    取殘差再轉成排名（0~1）。代表「已知因子解釋不了」的那部分判讀。"""
    from kline.research import FACTOR_NAMES
    facs = list(FACTOR_NAMES)
    d = fac[facs].reindex(score.index).assign(s=score.values).dropna()
    R = (d.groupby(level="date").rank(pct=True) - 0.5).astype(np.float32)
    out = pd.Series(np.nan, index=d.index, dtype=np.float32)
    for dt, g in R.groupby(level="date"):
        if len(g) < 10:
            continue
        F = np.column_stack([np.ones(len(g)), g[facs].values])
        b, *_ = np.linalg.lstsq(F, g["s"].values, rcond=None)
        res = g["s"].values - F @ b
        out.loc[g.index] = (pd.Series(res).rank(pct=True).values).astype(np.float32)
    return out.reindex(score.index)


def main():
    global OUT
    import argparse
    import gc
    a = argparse.ArgumentParser()
    a.add_argument("--quick", action="store_true", help="只用 10 檔，開發測試用")
    a.add_argument("--universe", choices=["default", "sp500"], default="default",
                   help="sp500：S&P 500（強弱判讀用 LightGBM＋Logistic 合併模型）")
    args = a.parse_args()
    if args.universe == "sp500":
        tickers, OUT, kinds = (ROOT / "data" / "sp500.txt").read_text().split(),             ROOT / "data" / "app_sp500", ("lgbm", "logreg")
    else:
        tickers, kinds = US_TICKERS, ("lgbm",)
    if args.quick:
        tickers, OUT = tickers[:10], ROOT / "data" / "app_quick"
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data" / "raw"
    raw = load_universe(tickers, START, cache)
    names = MARKET_TICKERS["us"]
    mkt = market_features(load_one(names[0], START, cache),
                          load_one(names[1], START, cache, need_volume=False))
    swap = lambda p: p.swaplevel().sort_index()

    # ---------- 1. 強弱（5 日相對強弱）
    print("建特徵 rel5…", flush=True)
    rel = swap(build_panel(raw, 5, "rel", market=mkt, xs_rank=True))
    print("訓練 rel5…", flush=True)
    p_rel, meta_rel = walk_forward(rel, 5, "rel5", kinds)
    s_rel = pd.Series(p_rel, index=rel.index)
    s_fwd5 = rel["fwd_ret"].astype(np.float32)
    rel[meta_rel["features"]].reset_index().to_parquet(OUT / "x_rel5.parquet", index=False)
    del rel
    gc.collect()

    # ---------- 2. 波動（20 日波動放大）＋ 型態向量
    print("建特徵 vol20…", flush=True)
    vol = swap(build_panel(raw, 20, "vol", market=mkt))
    print("訓練 vol20…", flush=True)
    p_vol, meta_vol = walk_forward(vol, 20, "vol20")
    s_vol = pd.Series(p_vol, index=vol.index)
    vol[meta_vol["features"]].reset_index().to_parquet(OUT / "x_vol20.parquet", index=False)

    print("型態向量 / UMAP…", flush=True)
    pat_cols = [c for c in feature_columns(vol) if not c.startswith(("mkt_", "vix"))]
    Z = vol[pat_cols].to_numpy(dtype=np.float32)
    vidx = vol.index
    del vol
    gc.collect()
    med = np.nanmedian(Z, 0)
    iqr = np.nanpercentile(Z, 75, 0) - np.nanpercentile(Z, 25, 0) + 1e-6
    Z = np.clip((Z - med) / iqr, -4, 4)
    rng = np.random.default_rng(0)
    samp = rng.choice(len(Z), min(60_000, len(Z)), replace=False)
    pca = PCA(16, random_state=0).fit(Z[samp])
    E = pca.transform(Z).astype(np.float32)
    del Z
    import umap
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0, low_memory=True)
    reducer.fit(E[samp[:30_000]])
    import joblib
    joblib.dump({"med": med, "iqr": iqr, "pca": pca}, OUT / "pattern_scaler.joblib")
    U = np.vstack([reducer.transform(E[s:s + 50_000]) for s in range(0, len(E), 50_000)])

    # ---------- 3. 獨特訊號（扣掉已知因子）
    print("獨特訊號…", flush=True)
    from kline.research import known_factors
    fac = known_factors(raw).swaplevel().sort_index()
    s_uniq = unique_signal(s_rel.dropna(), fac)
    del fac

    # ---------- 4. 組合
    idx = s_rel.index.intersection(vidx)
    pos = vidx.get_indexer(idx)
    fwd20 = pd.concat({t: make_features(df, 20)["fwd_ret"] for t, df in raw.items()})
    fwd20.index.names = ["ticker", "date"]
    px = pd.concat({t: df for t, df in raw.items()})
    px.index.names = ["ticker", "date"]
    frame = pd.DataFrame(index=idx)
    frame[["open", "high", "low", "close", "volume"]] = px.loc[idx, ["Open", "High", "Low", "Close",
                                                                    "Volume"]].values
    frame["p_rel"] = s_rel.reindex(idx).values
    frame["p_uniq"] = s_uniq.reindex(idx).values
    frame["p_vol"] = s_vol.reindex(idx).values
    frame["fwd20"] = fwd20.reindex(idx).values.astype(np.float32)
    frame["fwd5_rel"] = s_fwd5.reindex(idx).values
    frame["ux"], frame["uy"] = U[pos, 0], U[pos, 1]
    for k in range(E.shape[1]):
        frame[f"e{k}"] = E[pos, k]
    frame.reset_index().to_parquet(OUT / "frame.parquet", index=False)
    json.dump({"rel5": meta_rel, "vol20": meta_vol, "pattern_features": pat_cols,
               "universe": args.universe, "pca_var": pca.explained_variance_ratio_.tolist()},
              open(OUT / "meta.json", "w"), ensure_ascii=False, indent=1)
    print(f"完成：{len(frame):,} 列 → {OUT}")


if __name__ == "__main__":
    main()
