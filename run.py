"""K 線特徵研究：訓練多種模型 → walk-forward 驗證 → 量化評估。

範例：
  python run.py --quick                       # 快速試跑（5 檔、少 epoch）
  python run.py                               # 預設 20 檔台股權值股、全部模型
  python run.py --models lgbm,lstm --horizon 10 --target rel
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from kline import evaluate as ev
from kline.data import DEFAULT_TICKERS, MARKET_TICKERS, US_TICKERS, load_one, load_universe
from kline.features import BAR_FEATURES, build_panel, feature_columns, market_features
from kline.models import SEQUENCE, TABULAR, SequenceModel, TabularModel

ROOT = Path(__file__).parent
warnings.filterwarnings("ignore", category=UserWarning)
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--market", choices=["us", "tw"], default="us",
                   help="us=美股大型股 ~130 檔；tw=台股權值股 20 檔")
    a.add_argument("--universe", choices=["default", "sp500"], default="default",
                   help="sp500=目前 S&P 500 成分股（data/sp500.txt，約 500 檔）")
    a.add_argument("--pca-feats", type=int, default=0,
                   help="表格模型先把特徵用 PCA 壓成幾個主成分（0=不壓縮）")
    a.add_argument("--pca-k", type=int, default=5, help="--target pca 時扣掉幾個共同因子")
    a.add_argument("--tickers", default=None, help="自訂股票，逗號分隔（預設依 --market）")
    a.add_argument("--start", default=None, help="預設 us=2000-01-01、tw=2008-01-01")
    a.add_argument("--no-market-feats", action="store_true", help="不加大盤/VIX 背景特徵")
    a.add_argument("--xs-rank", action="store_true", help="個股特徵每天做跨股排名標準化")
    a.add_argument("--nn-max-train", type=int, default=200_000,
                   help="神經網路每次最多用幾筆訓練（隨機抽樣，CPU 才跑得完）")
    a.add_argument("--horizon", type=int, default=5, help="預測未來幾天報酬")
    a.add_argument("--target", choices=["abs", "rel", "relsec", "vol", "pca"], default="abs",
                   help="abs=會不會漲；rel=會不會贏過同日其他股票的中位數；relsec=贏過同產業中位數；"
                        "vol=未來波動會不會放大")
    a.add_argument("--peer-feats", action="store_true", help="加同產業平均與相對產業特徵")
    a.add_argument("--placebo", action="store_true",
                   help="防漏檢查：訓練時把同一天各股的標籤打亂（評估仍用真標籤），AUC 應該≈0.5")
    a.add_argument("--feat-shift", type=int, default=0,
                   help="防漏檢查：特徵往後挪 k 天（1=用前一天的特徵；-1=故意偷看隔天，當正向對照）")
    a.add_argument("--models", default="logreg,lgbm,lstm,cnn",
                   help="可選 logreg,lgbm,lstm,cnn,transformer,dlinear,patchtst,tft（transformer 類在 CPU 上很慢）")
    a.add_argument("--first-test-year", type=int, default=None, help="預設 us=2010、tw=2016")
    a.add_argument("--retrain-years", type=int, default=2)
    a.add_argument("--window", type=int, default=30, help="序列模型看幾根 K 棒")
    a.add_argument("--seq-feats", choices=["all", "bar"], default="all",
                   help="序列模型輸入：all=全部特徵；bar=只給單根 K 棒形狀+量，讓模型自己學")
    a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--seeds", type=int, default=1, help="神經網路多種子平均（降低變異）")
    a.add_argument("--cost", type=float, default=None,
                   help="單邊交易成本；預設 us=0.05%%（價差+滑價），tw=(0.1425%%×2+0.3%%)/2")
    a.add_argument("--threshold", type=float, default=0.5)
    a.add_argument("--perm", type=int, default=300, help="隨機對照次數")
    a.add_argument("--refresh", action="store_true", help="重新下載資料")
    a.add_argument("--quick", action="store_true")
    a.add_argument("--out", default=None)
    return a.parse_args()


def main():
    args = parse()
    us = args.market == "us"
    tickers = args.tickers.split(",") if args.tickers else (US_TICKERS if us else DEFAULT_TICKERS)
    if args.universe == "sp500":
        tickers = (ROOT / "data" / "sp500.txt").read_text().split()
    args.start = args.start or ("2000-01-01" if us else "2008-01-01")
    args.first_test_year = args.first_test_year or (2010 if us else 2016)
    args.cost = args.cost if args.cost is not None else (0.0005 if us else 0.002925)
    if args.quick:
        tickers, args.epochs, args.perm = tickers[:5], min(args.epochs, 8), 100
        args.first_test_year = max(args.first_test_year, 2020)
        args.retrain_years = 2
    models = args.models.split(",")
    out = Path(args.out or ROOT / "reports" / time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    # ---------- 資料與特徵
    cache = ROOT / "data" / "raw"
    raw = load_universe(tickers, args.start, cache, args.refresh)
    mkt = None
    if not args.no_market_feats:
        names = MARKET_TICKERS[args.market]
        idx = load_one(names[0], args.start, cache, args.refresh)
        vix = load_one(names[1], args.start, cache, args.refresh, need_volume=False)             if len(names) > 1 else None
        mkt = market_features(idx, vix)
    sectors = None
    if args.target == "relsec" or args.peer_feats:
        sec = pd.read_csv(ROOT / "data" / "sp500_sectors.csv")
        sectors = dict(zip(sec["ticker"], sec["sector"]))
    panel = build_panel(raw, args.horizon, args.target, market=mkt, xs_rank=args.xs_rank,
                        pca_k=args.pca_k, sectors=sectors, peer=args.peer_feats)
    panel = panel.swaplevel().sort_index()          # (ticker, date) 讓序列連續
    tab_cols = feature_columns(panel)
    seq_cols = BAR_FEATURES if args.seq_feats == "bar" else [c for c in tab_cols if "_l" not in c]
    rng = np.random.default_rng(0)
    X_tab = panel[tab_cols].to_numpy(dtype=np.float32)
    X_seq = panel[seq_cols].to_numpy(dtype=np.float32) if any(m in SEQUENCE for m in models)         else None
    y = panel["y"].values
    tick = panel.index.get_level_values("ticker").values
    day = panel.index.get_level_values("date")
    day_code = pd.factorize(day, sort=True)[0]
    if args.feat_shift:                             # 列 i 改用同一檔第 i-k 列的特徵
        X_tab = np.roll(X_tab, args.feat_shift, axis=0)
        X_tab[tick != np.roll(tick, args.feat_shift)] = 0
    y_fit = y
    if args.placebo:                                # 同日內打亂標籤：只破壞「特徵→報酬」的關係
        y_fit = y.copy()
        for ix in pd.Series(np.arange(len(y))).groupby(day_code).indices.values():
            y_fit[ix] = y[rng.permutation(ix)]
    rel = None
    if "lgbrank" in models:                         # 同日報酬五分位當排序標籤
        q = panel["fwd_ret"].groupby(level="date").rank(pct=True).values
        rel = np.clip(np.floor(q * 5), 0, 4)
        if args.placebo:
            raise SystemExit("--placebo 目前不支援 lgbrank")
    start = np.zeros(len(panel), dtype=int)
    for t in np.unique(tick):
        ix = np.where(tick == t)[0]
        start[ix] = ix[0]
    dates = pd.Series(panel.index.get_level_values("date"))
    print(f"資料：{len(raw)} 檔，{len(panel):,} 列，表格特徵 {len(tab_cols)}，序列特徵 {len(seq_cols)}")

    splits = list(ev.walk_forward_splits(dates, args.first_test_year, args.horizon,
                                         args.retrain_years))
    scores = {m: np.full(len(panel), np.nan) for m in models}
    importance = []
    seq_importance = {}
    fold_log = []
    for (y0, y1), tr, va, te in splits:
        tr, va = tr[~np.isnan(y_fit[tr])], va[~np.isnan(y_fit[va])]
        for m in models:
            t0 = time.time()
            preds = []
            for s in range(args.seeds if m in SEQUENCE else 1):
                if m in TABULAR:
                    mdl = TabularModel(m, X_tab, y_fit, seed=s, pca_k=args.pca_feats,
                                       group=day_code, rel=rel).fit(tr, va)
                    if mdl.feature_importance_ is not None:
                        importance.append(mdl.feature_importance_)
                else:
                    tr_nn = np.sort(rng.choice(tr, args.nn_max_train, replace=False))                         if len(tr) > args.nn_max_train else tr
                    va_nn = np.sort(rng.choice(va, args.nn_max_train // 4, replace=False))                         if len(va) > args.nn_max_train // 4 else va
                    mdl = SequenceModel(m, X_seq, y_fit, start, window=args.window, seed=s,
                                        epochs=args.epochs).fit(tr_nn, va_nn)
                    if getattr(mdl, "feature_importance_", None) is not None:
                        seq_importance.setdefault(m, []).append(mdl.feature_importance_)
                preds.append(mdl.predict(te))
            scores[m][te] = np.nanmean(preds, axis=0)
            if m == "lgbrank":                      # 排序分數 → 同日百分位（0~1），回測門檻 0.5＝前一半
                scores[m][te] = pd.Series(scores[m][te]).groupby(day_code[te]).rank(pct=True).values
            fold_log.append({"test": f"{y0}-{y1}", "model": m, "n_train": len(tr),
                             "sec": round(time.time() - t0, 1),
                             "epochs": getattr(mdl, "epochs_run", None)})
            print(f"  測試 {y0}-{y1} {m:<12} 訓練 {len(tr):>7,} 筆  {time.time() - t0:5.1f}s")

    # ---------- 評估
    test_mask = dates.dt.year.values >= args.first_test_year
    base = panel.loc[test_mask, ["fwd_ret", "trade_ret", "y"]].swaplevel().sort_index()
    rows, curves, ls_curves, perms, yearly = [], {}, {}, {}, {}
    bh = base["trade_ret"].groupby(level="date").mean()
    curves["買進持有(等權)"] = bh
    rows.append({"model": "買進持有(等權)", **{f"timing_{k}": v for k, v in ev.perf_stats(bh).items()},
                 "exposure": 1.0})
    for m in models:
        df = base.copy()
        df["score"] = pd.Series(scores[m][test_mask], index=panel.index[test_mask]).swaplevel() \
            .sort_index()
        pm = ev.prediction_metrics(df, args.horizon)
        pos = ev.timing_positions(df, args.threshold, args.horizon)
        tr_ = ev.timing_returns(df, pos, args.cost)
        ls = ev.long_short_returns(df, args.cost, every=args.horizon)
        curves[m], ls_curves[m] = tr_, ls
        perms[m] = ev.permutation_test(df, pos, args.cost, args.perm)
        yearly[m] = ev.per_year_table(df, pos, args.cost)
        rows.append({"model": m, **pm,
                     **{f"timing_{k}": v for k, v in ev.perf_stats(tr_).items()},
                     "exposure": pos.mean(),
                     **{f"ls_{k}": v for k, v in ev.perf_stats(ls).items()},
                     "timing_gross_sharpe": ev.perf_stats(ev.timing_returns(df, pos, 0))["sharpe"],
                     **{f"ls_gross_{k}": v for k, v in ev.perf_stats(
                         ev.long_short_returns(df, 0, every=args.horizon)).items()},
                     "perm_p": perms[m]["p_value"], "perm_null_p95": perms[m]["null_p95"]})
    res = pd.DataFrame(rows).set_index("model")
    res.to_csv(out / "summary.csv", encoding="utf-8-sig")
    pd.DataFrame(fold_log).to_csv(out / "folds.csv", index=False)
    for m, t in yearly.items():
        t.to_csv(out / f"yearly_{m}.csv", encoding="utf-8-sig")
    pd.DataFrame(scores, index=panel.index).assign(fwd_ret=panel["fwd_ret"], y=y) \
        .loc[test_mask].to_csv(out / "predictions.csv")
    json.dump(vars(args), open(out / "config.json", "w"), indent=2, ensure_ascii=False)

    # ---------- 圖
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for k, r in curves.items():
        ax[0].plot((1 + r.fillna(0)).cumprod(), label=k, lw=2 if "買進" in k else 1)
    ax[0].set_title(f"擇時（機率>{args.threshold} 持有，含成本）")
    ax[0].set_yscale("log"); ax[0].legend()
    for k, r in ls_curves.items():
        ax[1].plot((1 + r.fillna(0)).cumprod(), label=k)
    ax[1].set_title("選股多空（前20% 多 / 後20% 空，含成本）")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "equity.png", dpi=120); plt.close(fig)

    if importance:
        imp = pd.Series(np.mean(importance, 0), index=tab_cols).sort_values()
        imp = imp / imp.sum()
        imp.to_csv(out / "feature_importance.csv", encoding="utf-8-sig")
        fig, ax = plt.subplots(figsize=(7, 9))
        imp.tail(30).plot.barh(ax=ax)
        ax.set_title("LightGBM 特徵重要度（gain，前 30）")
        fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=120); plt.close(fig)

    for m, imps in seq_importance.items():
        imp = pd.Series(np.mean(imps, 0), index=seq_cols).sort_values()
        imp.to_csv(out / f"variable_importance_{m}.csv", encoding="utf-8-sig")
        fig, ax = plt.subplots(figsize=(7, 9))
        imp.tail(30).plot.barh(ax=ax)
        ax.set_title(f"{m.upper()} 變數選擇權重（前 30）")
        fig.tight_layout(); fig.savefig(out / f"variable_importance_{m}.png", dpi=120); plt.close(fig)

    write_report(out, args, res, yearly, perms, len(raw), len(panel))
    print(f"\n報告：{out / 'report.md'}")


def write_report(out, args, res, yearly, perms, n_stock, n_rows):
    f = lambda x, p=3: "—" if pd.isna(x) else f"{x:.{p}f}"
    pct = lambda x: "—" if pd.isna(x) else f"{x * 100:.1f}%"
    L = [f"# K 線模型驗證報告\n",
         f"- 市場 `{args.market}`，股票 {n_stock} 檔，{n_rows:,} 列；預測未來 **{args.horizon} 日**；"
         f"目標 `{args.target}`；大盤特徵 {'無' if args.no_market_feats else '有'}；"
         f"跨股排名 {'有' if args.xs_rank else '無'}；股票池 `{args.universe}`；"
         f"PCA 特徵 {args.pca_feats or '無'}" + (f"；PCA 殘差扣 {args.pca_k} 個共同因子" if args.target == "pca" else ""),
         *(["- **目標是波動率**：回測部分沒有意義，只看第 1 節預測力。"] if args.target == "vol" else []),
         f"- Walk-forward：{args.first_test_year} 年起每 {args.retrain_years} 年重新訓練（只用過去資料，"
         f"訓練尾端 purge {args.horizon + 1} 天）",
         f"- 交易：收盤出訊號、隔日開盤成交，每 {args.horizon} 個交易日調倉；單邊成本 {args.cost * 100:.3f}%\n",
         "## 1. 預測力（樣本外）\n",
         "| 模型 | AUC | 準確率 | 多數類準確率 | LogLoss | 常數LogLoss | 跨股IC | IC t值(NW) | IC>0天數 | 個股時序IC |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in res.drop(index="買進持有(等權)").iterrows():
        L.append(f"| {m} | {f(r.auc)} | {pct(r.accuracy)} | {pct(r.acc_majority)} | {f(r.logloss, 4)} | "
                 f"{f(r.logloss_const, 4)} | {f(r.ic_mean, 4)} | {f(r.ic_t_nw, 2)} | {pct(r.ic_hit)} | "
                 f"{f(r.ts_ic_mean, 4)} |")
    L += ["\n## 2. 擇時回測（等權、含成本）\n",
          "| 策略 | 年化報酬 | 年化波動 | Sharpe | 未扣成本 Sharpe | 最大回撤 | 持有比例 | 隨機對照 95% | p 值 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m, r in res.iterrows():
        L.append(f"| {m} | {pct(r.timing_cagr)} | {pct(r.timing_vol)} | {f(r.timing_sharpe, 2)} | "
                 f"{f(r.get('timing_gross_sharpe'), 2)} | {pct(r.timing_mdd)} | {pct(r.exposure)} | {f(r.get('perm_null_p95'), 2)} | "
                 f"{f(r.get('perm_p'), 3)} |")
    L += ["\n## 3. 選股多空（前 20% 多、後 20% 空）\n",
          "| 模型 | 年化報酬 | Sharpe | 最大回撤 | 未扣成本 年化 | 未扣成本 Sharpe |",
          "|---|---|---|---|---|---|"]
    for m, r in res.drop(index="買進持有(等權)").iterrows():
        L.append(f"| {m} | {pct(r.ls_cagr)} | {f(r.ls_sharpe, 2)} | {pct(r.ls_mdd)} | "
                 f"{pct(r.ls_gross_cagr)} | {f(r.ls_gross_sharpe, 2)} |")
    L += ["\n## 4. 逐年穩定度（AUC / 策略 vs 買進持有報酬）\n"]
    yrs = sorted(set().union(*[t.index for t in yearly.values()]))
    L.append("| 年 | " + " | ".join(yearly) + " |")
    L.append("|---" * (len(yearly) + 1) + "|")
    for yv in yrs:
        cells = []
        for t in yearly.values():
            if yv in t.index:
                r = t.loc[yv]
                cells.append(f"{r.auc:.3f} / {pct(r.strat_ret)} vs {pct(r.bh_ret)}")
            else:
                cells.append("—")
        L.append(f"| {yv} | " + " | ".join(cells) + " |")
    L += ["\n## 怎麼讀這份報告\n",
          "- **AUC**：0.5 = 亂猜。日 K 預測通常落在 0.50–0.53；>0.52 且逐年穩定才值得看。",
          "- **LogLoss 要低於常數 LogLoss**，否則模型機率比「永遠猜歷史上漲比例」還差。",
          "- **IC**：預測排序和實際報酬排序的相關。|IC|>0.02、NW t 值 >2 通常才算顯著。",
          "- **隨機對照 p 值**：把部位序列隨機平移 N 次（持有比例、換手都不變），"
          "模型 Sharpe 要贏過 95% 的隨機版本（p<0.05）才不是運氣。",
          "- 擇時策略持有比例 <100%，Sharpe 要和買進持有比，不要只比報酬。",
          "- 圖：`equity.png`（權益曲線）、`feature_importance.png`（哪些 K 線/量特徵最有用）。"]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
