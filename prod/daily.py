r"""每日預測：下載最新股價 → 用研究時同一套程式算特徵 → 最終模型打分 → 成分股排名與買進名單。

步驟
  1. 目前 S&P 500 成分股與產業（Wikipedia；抓不到就用 prod/sp500_current.csv）
  2. yfinance 下載近 7 年日 K（還原權值），加上 SPY、^VIX
  3. kline.alpha_panel.assemble 算特徵（和研究完全同一份程式）
  4. 每個模型 → 每日跨股百分位；同設定的種子平均 → 5 個設定等權平均 → 再轉百分位 p_alpha
  5. 輸出最近 --days 個交易日：out/alpha_new.parquet、out/latest_picks.csv、out/status.json
  6. --save：存進 repo 的 daily/（GitHub Actions 每天 commit 回 GitHub；介面從 GitHub 讀）
用法：python -m prod.daily [--days 10] [--save]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yfinance as yf

from kline.alpha_panel import assemble
from kline.data import _clean
from prod.config import HISTORY_YEARS, MODELS, PROD, WF_LAST_DATE

OUT = PROD / "out"
DAILY = PROD.parent / "daily"


def current_members() -> pd.DataFrame:
    try:
        from kline.universe import fetch_tables
        tmp = OUT / "wiki"
        tmp.mkdir(parents=True, exist_ok=True)
        cur, _ = fetch_tables(tmp, refresh=True)
        cur = cur.dropna(subset=["ticker"])
        if len(cur) > 450:
            cur[["ticker", "name", "sector"]].to_csv(PROD / "sp500_current.csv", index=False)
            return cur[["ticker", "name", "sector"]]
    except Exception as e:
        print(f"[warn] 抓不到 Wikipedia 名單，改用上次存的：{e}", flush=True)
    return pd.read_csv(PROD / "sp500_current.csv")


def download(tickers: list[str], start: str) -> dict[str, pd.DataFrame]:
    out = {}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        for attempt in range(3):
            try:
                df = yf.download(chunk, start=start, auto_adjust=True, progress=False,
                                 group_by="ticker", threads=True)
                break
            except Exception as e:
                print(f"[warn] 下載失敗（第 {attempt + 1} 次）：{e}", flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            continue
        for t in chunk:
            try:
                d = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                d = _clean(d.dropna(how="all"), need_volume=t != "^VIX")
                if len(d):
                    out[t] = d
            except KeyError:
                pass
    return out


def score(p: pd.DataFrame, manifest: dict) -> pd.Series:
    """模型 → 每日百分位 → 種子平均 → 設定等權平均 → 百分位。"""
    d = p.index.get_level_values("date")
    by_cfg: dict[tuple, list[pd.Series]] = {}
    for m in manifest["members"]:
        cols = manifest["features"][m["features"]]
        b = lgb.Booster(model_file=str(MODELS / f"{m['name']}.txt"))
        s = pd.Series(b.predict(p[cols].to_numpy(np.float32)), index=p.index)
        by_cfg.setdefault((m["features"], m["target"]), []).append(s.groupby(d).rank(pct=True) - 0.5)
    cfg = [pd.concat(v, axis=1).mean(axis=1) for v in by_cfg.values()]
    e = pd.concat(cfg, axis=1).mean(axis=1)
    return e.groupby(d).rank(pct=True).astype(np.float32).rename("p_alpha")


def run(days: int) -> tuple[pd.DataFrame, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.load(open(MODELS / "manifest.json", encoding="utf-8"))
    cur = current_members()
    tickers = sorted(cur["ticker"].unique())
    start = str((pd.Timestamp.today() - pd.DateOffset(years=HISTORY_YEARS)).date())
    t0 = time.time()
    raw = download(tickers + ["SPY", "^VIX"], start)
    spy, vix = raw.pop("SPY"), raw.pop("^VIX")
    missing = [t for t in tickers if t not in raw]
    print(f"下載 {len(raw)}/{len(tickers)} 檔，{time.time() - t0:.0f}s；缺：{missing[:20]}", flush=True)
    dates = spy.index[-(days + 5):]
    M = pd.DataFrame(True, index=dates, columns=list(raw))      # 這幾天的成分股＝目前名單
    sectors = cur.set_index("ticker")["sector"]
    p = assemble(raw.items(), M, sectors, spy, vix)
    p = p[p.index.get_level_values("date") >= dates[-days]]
    a = score(p, manifest).reset_index()
    last = a["date"].max()
    picks = a[(a["date"] == last) & (a["p_alpha"] >= 0.8)].sort_values("p_alpha", ascending=False)
    picks = picks.merge(cur[["ticker", "name", "sector"]], on="ticker", how="left")
    a.to_parquet(OUT / "alpha_new.parquet", index=False)
    picks.to_csv(OUT / "latest_picks.csv", index=False, encoding="utf-8-sig")
    status = {"last_date": str(last.date()), "n_members": int((a["date"] == last).sum()),
              "n_picks": len(picks), "n_missing": len(missing), "missing": missing,
              "run_at_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds")}
    json.dump(status, open(OUT / "status.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in status.items() if k != "missing"}, ensure_ascii=False))
    if len(missing) > 25:
        raise RuntimeError(f"缺 {len(missing)} 檔股價，可能被 Yahoo 擋，不上傳")
    return a, status


def save_daily(a: pd.DataFrame, status: dict) -> int:
    """存進 repo 的 daily/（GitHub Actions 會 commit 回去）：
      daily/alpha/{日期}.parquet  每天一檔（ticker, p_alpha），只存 walk-forward 之後的日子
      daily/latest.csv            最新一天的買進名單（前 20%）
      daily/index.json            所有日期清單、最後日期、更新時間（介面靠它知道要下載哪些檔）
    walk-forward 歷史（樣本外）永遠不覆蓋：最終模型的訓練資料涵蓋那段期間，重算會變成樣本內。"""
    d = DAILY / "alpha"
    d.mkdir(parents=True, exist_ok=True)
    a = a[a["date"] > pd.Timestamp(WF_LAST_DATE)]
    for dt, g in a.groupby("date"):
        g[["ticker", "p_alpha"]].sort_values("ticker").to_parquet(d / f"{dt.date()}.parquet", index=False)
    dates = sorted(p.stem for p in d.glob("*.parquet"))
    if len(a):
        (DAILY / "latest.csv").write_bytes((OUT / "latest_picks.csv").read_bytes())
    idx = {"wf_last_date": WF_LAST_DATE, "dates": dates, "last_date": dates[-1] if dates else WF_LAST_DATE,
           "updated_at_utc": status["run_at_utc"], "n_missing": status["n_missing"]}
    json.dump(idx, open(DAILY / "index.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"daily/ 已更新：新的日子 {sorted({str(x.date()) for x in a['date']})}，共 {len(dates)} 天")
    return len(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10, help="重算最近幾個交易日（補前幾天沒跑到的）")
    ap.add_argument("--save", action="store_true", help="存進 repo 的 daily/ 資料夾")
    args = ap.parse_args()
    a, status = run(args.days)
    if args.save:
        save_daily(a, status)


if __name__ == "__main__":
    main()
