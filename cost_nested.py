"""誠實版的成本參數挑選：在「驗證期」挑平滑／調倉／緩衝帶，再到「測試期」看結果。
用法：.venv\\Scripts\\python cost_nested.py reports/sp500/s1_rel5_xs [分割年=2018]
"""
from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

from kline.data import load_universe
from kline.research import buffered_long_short

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
COST = 0.0005
GRID = dict(every=(5, 10, 20), smooth=(1, 5, 10, 20), buffer=(0.0, 0.1, 0.2, 0.3))


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/sp500/s1_rel5_xs")
    split = pd.Timestamp(f"{sys.argv[2] if len(sys.argv) > 2 else 2018}-01-01")
    pred = pd.read_csv(d / "predictions.csv", parse_dates=["date"]).set_index(["date", "ticker"])
    models = [c for c in pred.columns if c not in ("fwd_ret", "y")]
    raw = load_universe(sorted(pred.index.get_level_values("ticker").unique()), "2000-01-01",
                        ROOT / "data" / "raw")
    opens = pd.DataFrame({t: x["Open"] for t, x in raw.items()})
    ret = opens.shift(-2) / opens.shift(-1) - 1
    rows, chosen = [], {}
    for m in models:
        S = pred[m].unstack("ticker").reindex(columns=opens.columns)
        R = ret.reindex(S.index)
        val, test = S.index < split, S.index >= split
        for lo in (True, False):
            res = []
            for e, s, b in itertools.product(*GRID.values()):
                v = buffered_long_short(S[val], R[val], COST, e, s, 0.2, b, lo)
                res.append((v["net_sharpe"], e, s, b))
            best = max(res)
            _, e, s, b = best
            t = buffered_long_short(S[test], R[test], COST, e, s, 0.2, b, lo)
            t0 = buffered_long_short(S[test], R[test], COST, 5, 1, 0.2, 0.0, lo)
            kind = "只做多(超額)" if lo else "多空"
            rows.append({"模型": m, "型式": kind, "驗證期挑出": f"每{e}天/平滑{s}/緩衝{b}",
                         "驗證期Sharpe": best[0], "測試期Sharpe(挑出參數)": t["net_sharpe"],
                         "測試期Sharpe(原始做法)": t0["net_sharpe"], "測試期年化": t["net_cagr"],
                         "測試期最大回撤": t["net_mdd"], "測試期年換手": t["turnover_yr"]})
            chosen[f"{m}|{kind}"] = {"every": e, "smooth": s, "buffer": b}
    df = pd.DataFrame(rows)
    df.to_csv(d / "cost_nested.csv", index=False, encoding="utf-8-sig")
    json.dump(chosen, open(d / "cost_nested.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 220)
    print(f"驗證期 < {split.date()} ≤ 測試期")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
