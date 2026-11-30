"""第二階段：組合模型（只用開發期挑選）＋隨機組合的雜訊基準。

規則（事先固定，不看保留期）：
  - 單一設定先轉成每日跨股百分位，再平均（不同目標的分數尺度不同，直接平均不公平）
  - 若有 seed bagging 的結果（名稱 _s1.._s4），同設定的各種子先平均
  - E_h{h}_top{K}：週期 h 開發期 IC 前 K 名的 LightGBM 設定
  - E_cross_top{K}：三個週期的 E_h 再等權平均
  - E_tstat2：所有開發期 IC t 值 > 2 的設定（不分週期）
  - 每個組合都用 5 / 20 / 60 日報酬評估；最終選「開發期 IC t 值」最高的那個組合 × 評估週期
雜訊基準：
  - 隨機分數（每檔一條 AR(1)，持續性和真實訊號差不多）跑同一套組合規則 200 次，
    看「純運氣」的保留期 Sharpe 分布有多寬
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_experiment import DEV_END, evaluate
from kline.research import buffered_long_short

ROOT = Path(__file__).parent
OUT = ROOT / "reports" / "alpha"
EOUT = OUT / "_ensemble"
COST = 0.0005


def load_runs() -> pd.DataFrame:
    rows = []
    for f in sorted(OUT.glob("*/result.json")):
        nm = f.parent.name
        if nm.startswith("_") or "SHUFFLED" in nm or nm.endswith("_DEV"):
            continue
        r = json.load(open(f, encoding="utf-8"))
        base = nm.rsplit("_s", 1)[0] if nm.rsplit("_s", 1)[-1].isdigit() else nm
        rows.append({"name": nm, "base": base, "seed": nm != base, "horizon": int(r["horizon"]),
                     "model": r["model"], "dev_ic": r["dev_ic"], "dev_ic_t": r["dev_ic_t"]})
    return pd.DataFrame(rows)


def ranked(name: str) -> pd.Series:
    s = pd.read_parquet(OUT / name / "pred.parquet")["score"]
    return s.groupby(level="date").rank(pct=True) - 0.5


def config_signal(base: str, runs: pd.DataFrame, use_seeds: bool) -> pd.Series:
    names = runs.loc[runs["base"] == base, "name"]
    if not use_seeds:
        names = names[names == base]
    return pd.concat([ranked(n) for n in names], axis=1).mean(axis=1)


def null_band(p: pd.DataFrame, idx: pd.MultiIndex, n_sim: int = 200, phi: float = 0.98) -> pd.DataFrame:
    """隨機但有持續性的分數 → 同一套組合規則 → 保留期／開發期 Sharpe 分布。"""
    R = p.loc[idx, "trade_ret"].unstack("ticker")
    present = pd.Series(1.0, index=idx).unstack("ticker").reindex_like(R).notna().values
    rng = np.random.default_rng(1)
    out = []
    T, N = R.shape
    for k in range(n_sim):
        z = np.empty((T, N))
        z[0] = rng.standard_normal(N)
        e = rng.standard_normal((T, N)) * np.sqrt(1 - phi ** 2)
        for t in range(1, T):
            z[t] = phi * z[t - 1] + e[t]
        S = pd.DataFrame(np.where(present, z, np.nan), index=R.index, columns=R.columns)
        row = {}
        for every in (5, 20):
            for lo in (True, False):
                n = buffered_long_short(S, R, COST, every, 1, 0.2, 0.2, lo)["net"]
                tag = f"{'lo' if lo else 'ls'}_e{every}"
                for per, sel in (("dev", n.index < DEV_END), ("hold", n.index >= DEV_END)):
                    x = n[sel]
                    row[f"{per}_{tag}"] = x.mean() / x.std() * np.sqrt(252)
        out.append(row)
        if (k + 1) % 50 == 0:
            print(f"  雜訊模擬 {k + 1}/{n_sim}", flush=True)
    return pd.DataFrame(out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--no-seeds", action="store_true")
    a.add_argument("--null", type=int, default=200, help="隨機組合模擬次數（0＝不跑）")
    args = a.parse_args()
    EOUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    use_seeds = not args.no_seeds
    base = runs[~runs["seed"]].copy()
    lg = base[base["model"] == "lgbm"]
    print(f"設定 {len(base)} 組，含種子的執行 {runs['seed'].sum()} 次", flush=True)

    cache: dict[str, pd.Series] = {}

    def sig(b):
        if b not in cache:
            cache[b] = config_signal(b, runs, use_seeds)
        return cache[b]

    ens: dict[str, list[str]] = {}
    for K in (3, 5):
        for h in (5, 20, 60):
            ens[f"E_h{h}_top{K}"] = lg[lg["horizon"] == h].nlargest(K, "dev_ic")["base"].tolist()
        ens[f"E_cross_top{K}"] = sum((ens[f"E_h{h}_top{K}"] for h in (5, 20, 60)), [])
    ens["E_tstat2"] = base[base["dev_ic_t"] > 2]["base"].tolist()
    json.dump(ens, open(EOUT / "members.json", "w"), indent=2, ensure_ascii=False)

    p = pd.read_parquet(ROOT / "data" / "alpha_panel.parquet",
                        columns=["fwd_5", "fwd_20", "fwd_60", "trade_ret"])
    rows, signals = [], {}
    for en, members in ens.items():
        if en.startswith("E_cross"):
            K = en[-1]
            parts = [signals[f"E_h{h}_top{K}"] for h in (5, 20, 60)]
            s = pd.concat(parts, axis=1).mean(axis=1)
        else:
            s = pd.concat([sig(m) for m in members], axis=1).mean(axis=1)
        s = s.dropna()
        signals[en] = s
        for h in (5, 20, 60):
            r, ic = evaluate(s, p, h)
            rows.append({"組合": en, "評估週期": h, "成員數": len(members),
                         **{k: v for k, v in r.items() if k != "yearly_ic"}})
            ic.rename("ic").to_frame().to_parquet(EOUT / f"ic_{en}_h{h}.parquet")
            json.dump(r["yearly_ic"], open(EOUT / f"yearly_{en}_h{h}.json", "w"))
        s.rename("score").to_frame().to_parquet(EOUT / f"pred_{en}.parquet")
        print(f"  {en} 完成", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(EOUT / "ensembles.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    show = ["組合", "評估週期", "成員數", "dev_ic", "dev_ic_t", "dev_lo_sharpe", "dev_ls_sharpe",
            "hold_ic", "hold_ic_t", "hold_lo_sharpe", "hold_ls_sharpe", "lo_turnover"]
    print(tab[show].sort_values("dev_ic_t", ascending=False).round(4).to_string(index=False))

    if args.null:
        idx = next(iter(signals.values())).index
        nb = null_band(p, idx, args.null)
        nb.to_csv(EOUT / "null_band.csv", index=False)
        print(nb.describe(percentiles=[0.05, 0.5, 0.95]).round(3).to_string())


if __name__ == "__main__":
    main()
