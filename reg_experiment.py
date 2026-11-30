"""正則化（L1 / L2）對 AUC 的影響。設定同 e4：美股、5 日相對強弱、跨股排名、大盤特徵。

誠實的比法：每個設定在每一期都算「驗證集 AUC」（訓練期尾端）與「測試集 AUC」（下一期）。
挑選設定只看驗證集，再回報它的測試集表現；直接挑測試集最好的那個 = 偷看答案，只列出來參考。

用法：.venv\\Scripts\\python reg_experiment.py
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score

from kline import evaluate as ev
from kline.data import MARKET_TICKERS, US_TICKERS, load_one, load_universe
from kline.features import build_panel, feature_columns, market_features

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "us" / "regularization"

LINEAR = {  # SGD 邏輯迴歸；alpha 越大正則化越強
    **{f"L2 α={a:g}": dict(penalty="l2", alpha=a) for a in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)},
    **{f"L1 α={a:g}": dict(penalty="l1", alpha=a) for a in (1e-6, 1e-5, 1e-4, 1e-3)},
    **{f"ElasticNet α={a:g}": dict(penalty="elasticnet", alpha=a, l1_ratio=0.5)
       for a in (1e-5, 1e-4)},
}
TREES = {  # LightGBM：reg_lambda = L2、reg_alpha = L1（作用在葉子權重）
    "LGBM 原設定 (L2=5)": dict(reg_lambda=5, reg_alpha=0),
    "LGBM 無正則化": dict(reg_lambda=0, reg_alpha=0),
    "LGBM L2=50": dict(reg_lambda=50, reg_alpha=0),
    "LGBM L1=5": dict(reg_lambda=0, reg_alpha=5),
    "LGBM L1=50": dict(reg_lambda=0, reg_alpha=50),
    "LGBM L1+L2=20": dict(reg_lambda=20, reg_alpha=20),
    "LGBM 強結構限制": dict(reg_lambda=20, reg_alpha=5, num_leaves=7, min_child_samples=2000,
                       colsample_bytree=0.4),
}


def fit_linear(p, Z, y, tr, va, te):
    m = SGDClassifier(loss="log_loss", max_iter=8, tol=None, random_state=0, **p)
    m.fit(Z[tr], y[tr])
    s = lambda i: m.decision_function(Z[i])
    nz = (np.abs(m.coef_) > 1e-8).sum()
    return s(va), s(te), nz


def fit_tree(p, Z, y, tr, va, te):
    import lightgbm as lgb
    base = dict(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=300,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=0, verbose=-1)
    base.update(p)
    m = lgb.LGBMClassifier(**base)
    m.fit(Z[tr], y[tr], eval_set=[(Z[va], y[va])], eval_metric="auc",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict_proba(Z[va])[:, 1], m.predict_proba(Z[te])[:, 1], m.best_iteration_


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data" / "raw"
    raw = load_universe(US_TICKERS, "2000-01-01", cache)
    mkt = market_features(load_one("SPY", "2000-01-01", cache),
                          load_one("^VIX", "2000-01-01", cache, need_volume=False))
    p = build_panel(raw, 5, "rel", market=mkt, xs_rank=True)
    cols = feature_columns(p)
    X = p[cols].values.astype(np.float32)
    y = p["y"].values
    dates = pd.Series(p.index.get_level_values("date"))
    del p
    print(f"{len(X):,} 列，{len(cols)} 特徵", flush=True)

    rows = []
    for (y0, y1), tr, va, te in ev.walk_forward_splits(dates, 2010, 5, 2):
        tr, va = tr[~np.isnan(y[tr])], va[~np.isnan(y[va])]
        te = te[~np.isnan(y[te])]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = np.clip((X - mu) / sd, -5, 5).astype(np.float32)
        for name, prm in {**LINEAR, **TREES}.items():
            t0 = time.time()
            fn = fit_linear if name in LINEAR else fit_tree
            sv, st, extra = fn(prm, Z, y, tr, va, te)
            rows.append({"期間": f"{y0}-{y1}", "設定": name,
                         "類型": "線性" if name in LINEAR else "LightGBM",
                         "驗證AUC": roc_auc_score(y[va], sv), "測試AUC": roc_auc_score(y[te], st),
                         "非零係數/樹數": extra})
            print(f"  {y0} {name:<20} 驗證 {rows[-1]['驗證AUC']:.4f}  測試 {rows[-1]['測試AUC']:.4f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
        del Z
        pd.DataFrame(rows).to_csv(OUT / "folds.csv", index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)
    s = df.groupby(["類型", "設定"]).agg(驗證AUC=("驗證AUC", "mean"), 測試AUC=("測試AUC", "mean"),
                                       測試AUC標準差=("測試AUC", "std"),
                                       測試贏05的期數=("測試AUC", lambda v: f"{(v > 0.5).sum()}/{len(v)}"),
                                       非零係數或樹數=("非零係數/樹數", "mean")).round(4)
    s.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("\n", s.sort_values("驗證AUC", ascending=False).to_string())
    for kind in ("線性", "LightGBM"):
        k = s.loc[kind]
        pick = k["驗證AUC"].idxmax()
        print(f"\n[{kind}] 依驗證集挑選：{pick} → 測試 AUC {k.loc[pick, '測試AUC']:.4f}"
              f"（測試集最好的是 {k['測試AUC'].idxmax()} {k['測試AUC'].max():.4f}，僅供參考）")


if __name__ == "__main__":
    main()
