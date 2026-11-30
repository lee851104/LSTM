"""下載「沒有調整股利」的收盤價和分割紀錄，還原成當天實際成交價（算市值用）。

yfinance auto_adjust=False 的 Close 只有調整分割、沒有調整股利；
再乘上「t 之後所有分割倍數的乘積」就是 t 當天的原始價格。
市值 = 原始價格 × 最近一次申報的流通股數（股數是申報當時、未調整分割的數字）。
輸出 data/raw_unadj/{ticker}.csv：Close（只調分割）、split_after（t 之後的分割累積倍數）、raw_close
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


def fetch_one(t: str, out: Path) -> bool:
    p = out / f"{t}.csv"
    if p.exists():
        return True
    h = yf.Ticker(t).history(period="max", auto_adjust=False, actions=True)
    if h.empty:
        return False
    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
    sp = h["Stock Splits"].replace(0, 1.0).fillna(1.0)
    # t 之後（不含 t）的分割乘積：分割在除權日當天生效，當天的價格已經是分割後的
    after = sp[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    df = pd.DataFrame({"Close": h["Close"], "split_after": after})
    df["raw_close"] = df["Close"] * df["split_after"]
    df.to_csv(p)
    return True


def main():
    d = Path(__file__).resolve().parents[1] / "data"
    out = d / "raw_unadj"
    out.mkdir(exist_ok=True)
    ticks = sorted(p.stem for p in (d / "raw").glob("*.csv") if not p.stem.startswith("^"))
    bad = []
    for i, t in enumerate(ticks):
        try:
            if not fetch_one(t, out):
                bad.append(t)
        except Exception as e:
            print(f"[warn] {t}: {e}", flush=True)
            bad.append(t)
        time.sleep(0.2)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(ticks)}", flush=True)
    (d / "raw_unadj_missing.txt").write_text("\n".join(bad))
    print(f"完成，缺 {len(bad)} 檔")


if __name__ == "__main__":
    main()
