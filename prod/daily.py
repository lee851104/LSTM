r"""每日預測：下載最新股價 → 用研究時同一套程式算特徵 → 最終模型打分 → 成分股排名與買進名單。

步驟
  1. 目前 S&P 500 成分股與產業（Wikipedia；抓不到就用 prod/sp500_current.csv）
  2. yfinance 下載近 7 年日 K（還原權值），加上 SPY、^VIX
  3. kline.alpha_panel.assemble 算特徵（和研究完全同一份程式）
  4. 每個模型 → 每日跨股百分位；同設定的種子平均 → 5 個設定等權平均 → 再轉百分位 p_alpha
  5. 輸出最近 --days 個交易日：out/alpha_new.parquet、out/latest_picks.csv、out/status.json
  6. --upload：合併進 Hugging Face 資料集的 alpha.parquet，更新 alpha_meta.json 與 picks/
用法：python -m prod.daily [--days 10] [--upload --repo 帳號/stocks-app-data]
上傳需要環境變數 HF_TOKEN（有寫入權限）。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yfinance as yf

from kline.alpha_panel import assemble
from kline.data import _clean
from prod.config import HISTORY_YEARS, MODELS, PROD

OUT = PROD / "out"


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


def upload(a: pd.DataFrame, status: dict, repo: str):
    from huggingface_hub import HfApi, hf_hub_download
    api, tok = HfApi(), os.environ.get("HF_TOKEN")      # 沒設就用本機登入的帳號
    kw = dict(repo_id=repo, repo_type="dataset", token=tok)
    old = pd.read_parquet(hf_hub_download(filename="alpha.parquet", **kw))
    old["date"] = pd.to_datetime(old["date"])
    meta = json.load(open(hf_hub_download(filename="alpha_meta.json", **kw), encoding="utf-8"))
    # walk-forward 歷史（樣本外）永遠不覆蓋：最終模型的訓練資料涵蓋那段期間，重算會變成樣本內
    wf_last = pd.Timestamp(meta["wf_last_date"])
    a = a[a["date"] > wf_last]
    new = pd.concat([old[~old["date"].isin(a["date"].unique())], a], ignore_index=True)
    new = new.sort_values(["date", "ticker"]).reset_index(drop=True)
    new.to_parquet(OUT / "alpha.parquet", index=False)
    meta["last_date"] = status["last_date"]
    meta["updated_at_utc"] = status["run_at_utc"]
    meta["live_since"] = meta.get("live_since", status["last_date"])
    json.dump(meta, open(OUT / "alpha_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    from huggingface_hub import CommitOperationAdd
    ops = [CommitOperationAdd("alpha.parquet", str(OUT / "alpha.parquet")),
           CommitOperationAdd("alpha_meta.json", str(OUT / "alpha_meta.json")),
           CommitOperationAdd("picks/latest.csv", str(OUT / "latest_picks.csv")),
           CommitOperationAdd(f"picks/{status['last_date']}.csv", str(OUT / "latest_picks.csv")),
           CommitOperationAdd("picks/status.json", str(OUT / "status.json"))]
    api.create_commit(operations=ops, commit_message=f"每日更新 {status['last_date']}", **kw)
    print(f"已上傳到 {repo}：{len(new):,} 列，最後 {status['last_date']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10, help="重算最近幾個交易日（補前幾天沒跑到的）")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO"))
    args = ap.parse_args()
    a, status = run(args.days)
    if args.upload:
        upload(a, status, args.repo)


if __name__ == "__main__":
    main()
