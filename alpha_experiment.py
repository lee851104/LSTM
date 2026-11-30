"""S&P 500（point-in-time）選股預測實驗。

用法：
  .venv\\Scripts\\python alpha_experiment.py --features all --target rank --model lgbm --horizon 20
  .venv\\Scripts\\python alpha_experiment.py --summary        # 彙整所有已跑的設定

誠實規則：
  - Walk-forward：2010 年起每 2 年重訓，只用過去資料；訓練尾端 purge horizon+1 天
  - 開發期 2010–2017：所有設計選擇只看這段
  - 保留期 2018–：最後才看，用來回報
目標（--target）：
  cls   = 會不會贏過同日中位數（分類，之前的做法）
  rank  = 未來報酬的跨股百分位（迴歸，直接最佳化排序）
  radj  = 未來報酬 ÷ 過去 60 日波動 的跨股百分位（風險調整）
  sect  = 未來報酬 − 同產業平均 的跨股百分位（產業中性）
  lrank = LambdaRank：同一天的股票當一組，學排序（標籤 = 五分位）
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from kline.alpha_panel import feature_sets
from kline.evaluate import newey_west_t, perf_stats, walk_forward_splits
from kline.research import buffered_long_short

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "alpha"
DEV_END = pd.Timestamp("2018-01-01")
COST = 0.0005


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--features", default="all", choices=["kline", "factor", "all", "fund", "factorf", "allf"],
                   help="fund＝財報因子＋大盤；factorf＝價格因子＋財報；allf＝全部＋財報")
    a.add_argument("--target", default="rank", choices=["cls", "rank", "radj", "sect", "lrank"])
    a.add_argument("--model", default="lgbm", choices=["lgbm", "ridge"])
    a.add_argument("--horizon", type=int, default=20, choices=[5, 20, 60])
    a.add_argument("--sample-every", type=int, default=5, help="訓練資料每幾天取一天（標籤重疊高，省時間）")
    a.add_argument("--leaves", type=int, default=31)
    a.add_argument("--min-leaf", type=int, default=2000)
    a.add_argument("--first-test-year", type=int, default=2010)
    a.add_argument("--trees", type=int, default=0, help=">0：固定樹數、不用 early stopping")
    a.add_argument("--lr", type=float, default=0.02)
    a.add_argument("--no-mkt", action="store_true", help="不用大盤特徵（跨股排序目標用不太到）")
    a.add_argument("--dev-only", action="store_true", help="只跑開發期（2010–2017）的 fold，調參用")
    a.add_argument("--tag", default="", help="加在名稱後面")
    a.add_argument("--seed", type=int, default=0, help="LightGBM 隨機種子（seed bagging 用）")
    a.add_argument("--name", default=None)
    a.add_argument("--summary", action="store_true")
    a.add_argument("--shuffle", action="store_true",
                   help="洩漏檢查：訓練標籤在同一天內隨機打亂，IC 應該接近 0")
    return a.parse_args()


def make_target(p: pd.DataFrame, kind: str, h: int) -> pd.Series:
    r = p[f"fwd_{h}"]
    d = p.index.get_level_values("date")
    if kind == "cls":
        return (r > r.groupby(d).transform("median")).astype(float).where(r.notna())
    if kind == "radj":
        r = r / (p["vol_60_raw"] * np.sqrt(h) + 1e-6)
    if kind == "sect":
        r = r - r.groupby([d, p["sector"]]).transform("mean")
    y = r.groupby(d).rank(pct=True) - 0.5
    if kind == "lrank":
        y = np.floor((y + 0.5) * 4.999).clip(0, 4)
    return y.where(r.notna())


def fit_predict(kind, model, X, y, dates, tr, va, te, args):
    if model == "ridge":
        from sklearn.linear_model import Ridge
        Xf = np.nan_to_num(X)
        if kind == "cls":
            from sklearn.linear_model import LogisticRegression
            m = LogisticRegression(C=0.01, max_iter=500).fit(Xf[tr], y[tr])
            return m.predict_proba(Xf[te])[:, 1], None
        m = Ridge(alpha=1000.0).fit(Xf[tr], y[tr])
        return m.predict(Xf[te]), None
    import lightgbm as lgb
    common = dict(n_estimators=args.trees or 3000, learning_rate=args.lr, num_leaves=args.leaves,
                  min_child_samples=args.min_leaf, subsample=0.7, subsample_freq=1,
                  colsample_bytree=0.6, reg_lambda=10.0, verbose=-1, random_state=args.seed, n_jobs=4,
                  metric="None")

    def corr_metric(y_true, y_pred, *_):
        # 訊號很弱，L2 / AUC 幾乎不動會讓 early stopping 太早停；改看「預測和標籤的相關」(≈ IC)
        return "corr", float(np.corrcoef(y_true, y_pred)[0, 1]), True

    cb = [] if args.trees else [lgb.early_stopping(300, verbose=False)]
    if kind == "cls":
        m = lgb.LGBMClassifier(**common)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric=corr_metric, callbacks=cb)
        return m.predict_proba(X[te])[:, 1], m
    if kind == "lrank":
        def groups(ix):
            return pd.Series(dates[ix]).groupby(dates[ix]).size().values
        m = lgb.LGBMRanker(**common, objective="lambdarank", lambdarank_truncation_level=100)
        m.fit(X[tr], y[tr].astype(int), group=groups(tr), eval_set=[(X[va], y[va].astype(int))],
              eval_group=[groups(va)], eval_metric=corr_metric, callbacks=cb)
        return m.predict(X[te]), m
    m = lgb.LGBMRegressor(**common)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric=corr_metric, callbacks=cb)
    return m.predict(X[te]), m


def daily_ic(score: pd.Series, fwd: pd.Series) -> pd.Series:
    d = score.index.get_level_values("date")
    df = pd.DataFrame({"s": score.values, "r": fwd.values}, index=d).dropna()
    rk = df.groupby(level=0).rank()
    return rk.groupby(level=0).apply(lambda g: g["s"].corr(g["r"]) if len(g) > 20 else np.nan)


def evaluate(pred: pd.Series, p: pd.DataFrame, h: int) -> dict:
    fwd = p.loc[pred.index, f"fwd_{h}"]
    ic = daily_ic(pred, fwd).dropna()
    out = {}
    for tag, sel in (("dev", ic.index < DEV_END), ("hold", ic.index >= DEV_END)):
        x = ic[sel]
        out[f"{tag}_ic"] = x.mean()
        out[f"{tag}_ic_t"] = newey_west_t(x.values, h)
        out[f"{tag}_ic_hit"] = (x > 0).mean()
    out["yearly_ic"] = ic.groupby(ic.index.year).mean().round(4).to_dict()
    # 五分位價差（h 日報酬，跨股）
    d = pred.index.get_level_values("date")
    q = pred.groupby(d).rank(pct=True)
    spread = fwd[q > 0.8].groupby(level="date").mean() - fwd[q <= 0.2].groupby(level="date").mean()
    for tag, sel in (("dev", spread.index < DEV_END), ("hold", spread.index >= DEV_END)):
        out[f"{tag}_q5q1_{h}d"] = spread[sel].mean()
    # 組合：只做多前 20%（超額）、多空；每 h 天調倉（h=5 時每 5 天）、緩衝 0.2
    S = pred.unstack("ticker")
    R = p.loc[pred.index, "trade_ret"].unstack("ticker").reindex_like(S)
    every = max(5, min(h, 20))
    for lo, tag in ((True, "lo"), (False, "ls")):
        res = buffered_long_short(S, R, COST, every, 1, 0.2, 0.2, lo)
        n = res["net"]
        for per, sel in (("dev", n.index < DEV_END), ("hold", n.index >= DEV_END)):
            st = perf_stats(n[sel])
            out[f"{per}_{tag}_sharpe"] = st.get("sharpe", np.nan)
            out[f"{per}_{tag}_cagr"] = st.get("cagr", np.nan)
        out[f"{tag}_turnover"] = res["turnover_yr"]
    return out, ic


def main():
    args = parse()
    if args.summary:
        return summary()
    name = args.name or f"{args.features}_{args.target}_{args.model}_h{args.horizon}" +         ("_SHUFFLED" if args.shuffle else "") + (f"_s{args.seed}" if args.seed else "") + args.tag + ("_DEV" if args.dev_only else "")
    od = OUT / name
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = pd.read_parquet(ROOT / "data" / "alpha_panel.parquet")
    base_set = {"fund": None, "factorf": "factor", "allf": "all"}.get(args.features, args.features)
    if args.features in ("fund", "factorf", "allf"):
        F = pd.read_parquet(ROOT / "data" / "fund_features.parquet")
        mcols = [c for c in p.columns if c.startswith("m_")]
        fs = (feature_sets(p)[base_set] if base_set else mcols) + list(F.columns)
        p = p.join(F)
    else:
        fs = feature_sets(p)[args.features]
    if args.no_mkt:
        fs = [c for c in fs if not c.startswith("m_")]
    h = args.horizon
    y = make_target(p, args.target, h).values
    if args.shuffle:
        rng = np.random.default_rng(0)
        ys = pd.Series(y, index=p.index)
        y = ys.groupby(level="date").transform(lambda g: rng.permutation(g.values)).values
    X = p[fs].to_numpy(np.float32)
    dates = pd.Series(p.index.get_level_values("date"))
    dvals = dates.values
    ud = np.sort(dates.unique())
    keep_day = set(ud[::args.sample_every])
    sampled = dates.isin(keep_day).values
    print(f"[{name}] {len(p):,} 列，特徵 {len(fs)}，載入 {time.time() - t0:.0f}s", flush=True)

    pred = np.full(len(p), np.nan)
    imps, folds = [], []
    for (y0, y1), tr, va, te in walk_forward_splits(dates, args.first_test_year, h, 2):
        if args.dev_only and y1 >= DEV_END.year:
            break
        tr = tr[sampled[tr] & ~np.isnan(y[tr])]
        va = va[sampled[va] & ~np.isnan(y[va])]
        t1 = time.time()
        pr, m = fit_predict(args.target, args.model, X, y, dvals, tr, va, te, args)
        pred[te] = pr
        if m is not None:
            imps.append(m.booster_.feature_importance("gain"))
        folds.append({"test": f"{y0}-{y1}", "n_train": len(tr), "sec": round(time.time() - t1),
                      "trees": getattr(m, "best_iteration_", None) if m is not None else None})
        print(f"  {y0}-{y1} 訓練 {len(tr):,} 筆 {time.time() - t1:.0f}s 樹 {folds[-1]['trees']}",
              flush=True)

    ps = pd.Series(pred, index=p.index).dropna()
    res, ic = evaluate(ps, p, h)
    res.update({**vars(args), "name": name, "minutes": round((time.time() - t0) / 60, 1)})
    json.dump(res, open(od / "result.json", "w"), indent=2, ensure_ascii=False, default=str)
    ps.rename("score").to_frame().to_parquet(od / "pred.parquet")
    ic.rename("ic").to_frame().to_parquet(od / "ic.parquet")
    pd.DataFrame(folds).to_csv(od / "folds.csv", index=False)
    if imps:
        pd.Series(np.mean(imps, 0), index=fs).sort_values(ascending=False) \
            .to_csv(od / "importance.csv", encoding="utf-8-sig")
    msg = f"  開發期 IC {res['dev_ic']:.4f} (t={res['dev_ic_t']:.2f})  只做多 Sharpe {res['dev_lo_sharpe']:.2f}"
    if not args.dev_only:
        msg += f"  |  保留期 IC {res['hold_ic']:.4f} (t={res['hold_ic_t']:.2f})  只做多 {res['hold_lo_sharpe']:.2f}"
    print(msg + f"  [{res['minutes']} 分]", flush=True)


def summary():
    rows = []
    for f in sorted(OUT.glob("*/result.json")):
        r = json.load(open(f, encoding="utf-8")); r["name"] = f.parent.name
        rows.append({k: r.get(k) for k in [
            "name", "dev_ic", "dev_ic_t", "dev_lo_sharpe", "dev_ls_sharpe",
            "hold_ic", "hold_ic_t", "hold_lo_sharpe", "hold_ls_sharpe", "lo_turnover", "minutes"]})
    t = pd.DataFrame(rows).sort_values("dev_ic", ascending=False)
    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))
    t.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
