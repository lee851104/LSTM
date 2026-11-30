r"""把「最佳選股模型」（加入財報前的 E_h5_top5，歷史成分股驗證）接到介面資料集。

來源：reports/alpha/_best/（先跑 python rebuild_best.py）
輸出：data/app_sp500/alpha.parquet（date, ticker, p_alpha＝當天在 S&P 500 成分股中的百分位 0~1）
      data/app_sp500/alpha_meta.json（成員、驗證數字、逐年 IC）
不改動 frame.parquet。
用法：.venv\Scripts\python app\attach_alpha.py [資料集=data/app_sp500]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    d = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "data/app_sp500")
    src = ROOT / "reports" / "alpha" / "_best"
    s = pd.read_parquet(src / "pred.parquet")["score"]
    p = s.groupby(level="date").rank(pct=True).astype("float32").rename("p_alpha").reset_index()
    p["ticker"] = p["ticker"].astype(str)
    p.to_parquet(d / "alpha.parquet", index=False)
    r = json.load(open(src / "result.json"))
    meta = {"name": "E_h5_top5（加入財報前）", "members": json.load(open(src / "members.json")),
            "horizon": 5, "dev": [2010, 2017], "hold": [2018, 2026],
            "dev_ic": r["dev_ic"], "hold_ic": r["hold_ic"], "hold_ic_t": r["hold_ic_t"],
            "hold_lo_sharpe": r["hold_lo_sharpe"], "hold_lo_cagr": r["hold_lo_cagr"],
            "lo_turnover": r["lo_turnover"],
            "yearly_ic": {str(k): v for k, v in r["yearly_ic"].items()},
            "last_date": str(p["date"].max().date()),
            "wf_last_date": str(p["date"].max().date())}   # 這天以前是 walk-forward 樣本外；之後是每日上線預測
    json.dump(meta, open(d / "alpha_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"完成：{len(p):,} 列，最後日期 {meta['last_date']} → {d}")


if __name__ == "__main__":
    main()
