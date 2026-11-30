"""最佳模型的設定（和研究時 reports/alpha/_best/members.json 一致）。"""
from __future__ import annotations

from pathlib import Path

PROD = Path(__file__).resolve().parent
MODELS = PROD / "models"

# (特徵組, 目標)；有做 seed bagging 的設定用 5 個種子（0–4）
MEMBERS = [("factor", "rank"), ("factor", "sect"), ("factor", "cls"), ("all", "sect"), ("all", "rank")]
SEEDS = {("factor", "rank"): 5, ("factor", "sect"): 5, ("factor", "cls"): 5}
HORIZON = 5
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.02, num_leaves=15, min_child_samples=5000,
                  subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10.0,
                  verbose=-1, n_jobs=4)
SAMPLE_EVERY = 5
HISTORY_YEARS = 7          # 每日預測要下載幾年股價（季節性因子要 5 年＋）
WF_LAST_DATE = "2026-11-27"      # 這天以前用 walk-forward 樣本外預測（資料集裡）；之後是每日上線預測（repo 的 daily/）


def model_name(feat: str, target: str, seed: int) -> str:
    return f"{feat}_{target}_s{seed}"
