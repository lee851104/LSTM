r"""訓練上線用的最終模型：用 data/alpha_panel.parquet 裡「所有有標籤的資料」重新訓練最佳組合的成員。

和研究時的 walk-forward 一樣的參數（固定 300 棵樹、每 5 天取一天），只是訓練資料延伸到最新。
輸出 prod/models/{特徵}_{目標}_s{種子}.txt 與 manifest.json（特徵清單、訓練期間）。
建議每季重訓一次（先更新 data/raw 與 alpha_panel：python -m kline.alpha_panel）。
用法：.venv\Scripts\python -m prod.train
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from alpha_experiment import make_target
from kline.alpha_panel import feature_sets
from prod.config import HORIZON, LGB_PARAMS, MEMBERS, MODELS, SAMPLE_EVERY, SEEDS, model_name

ROOT = Path(__file__).resolve().parents[1]


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(ROOT / "data" / "alpha_panel.parquet")
    fs = feature_sets(p)
    dates = p.index.get_level_values("date")
    ud = np.sort(dates.unique())
    sampled = dates.isin(set(ud[::SAMPLE_EVERY]))
    manifest = {"horizon": HORIZON, "members": [], "features": {k: fs[k] for k in ("factor", "all")},
                "panel_last_date": str(ud[-1])[:10]}
    for feat, target in MEMBERS:
        y = make_target(p, target, HORIZON).values
        ok = sampled & ~np.isnan(y)
        X = p.loc[ok, fs[feat]].to_numpy(np.float32)
        yy = y[ok]
        last = str(dates[ok].max())[:10]
        for seed in range(SEEDS.get((feat, target), 1)):
            t0 = time.time()
            cls = lgb.LGBMClassifier if target == "cls" else lgb.LGBMRegressor
            m = cls(**LGB_PARAMS, random_state=seed).fit(X, yy)
            nm = model_name(feat, target, seed)
            m.booster_.save_model(str(MODELS / f"{nm}.txt"))
            manifest["members"].append({"name": nm, "features": feat, "target": target, "seed": seed,
                                        "n_train": int(ok.sum()), "train_last_label_date": last})
            print(f"  {nm}：{ok.sum():,} 筆，到 {last}，{time.time() - t0:.0f}s", flush=True)
    json.dump(manifest, open(MODELS / "manifest.json", "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    print(f"完成：{len(manifest['members'])} 個模型 → {MODELS}")


if __name__ == "__main__":
    main()
