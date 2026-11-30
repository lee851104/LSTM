"""把已經跑好的 LSTM／CNN 樣本外預測（reports/us/e4_rel5_xs_nn）接到介面資料集。
用法：.venv\\Scripts\\python app\\attach_lstm.py [資料集=data/app] [預測資料夾=reports/us/e4_rel5_xs_nn]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def main():
    d = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "data/app")
    src = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "reports/us/e4_rel5_xs_nn")
    pred = pd.read_csv(src / "predictions.csv", parse_dates=["date"])
    models = [m for m in ("lstm", "cnn") if m in pred]
    frame = pd.read_parquet(d / "frame.parquet")
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.drop(columns=[f"p_{m}" for m in models], errors="ignore")
    p = pred[["ticker", "date"] + models].rename(columns={m: f"p_{m}" for m in models})
    p[[f"p_{m}" for m in models]] = p[[f"p_{m}" for m in models]].astype("float32")
    frame["ticker"] = frame["ticker"].astype(str)
    out = frame.merge(p, on=["ticker", "date"], how="left")
    assert len(out) == len(frame)
    out.to_parquet(d / "frame.parquet", index=False)

    meta = json.load(open(d / "meta.json", encoding="utf-8"))
    allp = pred
    for m in models:
        pred = allp.dropna(subset=["y", m])
        yr = pred["date"].dt.year
        folds = []
        for start in range(int(yr.min()), int(yr.max()) + 1, 2):
            s = pred[(yr >= start) & (yr <= start + 1)]
            if s["y"].nunique() == 2:
                folds.append({"start": start, "end": start + 1, "auc": roc_auc_score(s["y"], s[m])})
        meta[m] = {"folds": folds, "auc_all": roc_auc_score(pred["y"], pred[m]),
                   "source": str(src.relative_to(ROOT))}
        print(f"{m}: AUC {meta[m]['auc_all']:.4f}，覆蓋 {out[f'p_{m}'].notna().sum():,} 列")
    json.dump(meta, open(d / "meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
