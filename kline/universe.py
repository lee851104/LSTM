"""S&P 500 歷史成分股（point-in-time），用來修正倖存者偏差。

做法：從目前成分股出發，沿著 Wikipedia 的異動表往回推：
  異動日 d 之前，「加入」的股票還不是成分股、「移除」的股票還是成分股。
限制（寫在報告裡）：
  - Wikipedia 的異動表是「Selected changes」，早年不完整；2026-05 以後的移除事件沒有記錄
  - 已下市的公司 yfinance 多半抓不到價格 → 仍有部分倖存者偏差，但比「只用今天的成分股」小很多
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

UA = {"User-Agent": "stock-research-script/1.0"}
WIKI = "https://en.wikipedia.org/w/index.php"
TITLE = "List of S&P 500 companies"
CHANGES_REVID = 1355685534          # 2026-05-23 版本，最後一個還有異動表的版本


def _norm(t) -> str | None:
    if not isinstance(t, str) or not t.strip():
        return None
    return t.strip().replace(".", "-")


def fetch_tables(data_dir: Path, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    cur_p, chg_p = data_dir / "sp500_current.csv", data_dir / "sp500_changes.csv"
    if cur_p.exists() and chg_p.exists() and not refresh:
        return pd.read_csv(cur_p), pd.read_csv(chg_p, parse_dates=["date"])
    cur = pd.read_html(io.StringIO(requests.get(WIKI, params={"title": TITLE}, headers=UA,
                                                timeout=30).text))[0]
    cur = pd.DataFrame({"ticker": cur["Symbol"].map(_norm), "name": cur["Security"],
                        "sector": cur["GICS Sector"], "industry": cur["GICS Sub-Industry"],
                        "date_added": pd.to_datetime(cur["Date added"], errors="coerce"),
                        "cik": cur["CIK"]})
    old = pd.read_html(io.StringIO(requests.get(WIKI, params={"title": TITLE, "oldid": CHANGES_REVID},
                                                headers=UA, timeout=30).text))[1]
    old.columns = ["date", "add", "add_name", "rem", "rem_name", "reason"]
    old["date"] = pd.to_datetime(old["date"], errors="coerce")
    old["add"], old["rem"] = old["add"].map(_norm), old["rem"].map(_norm)
    # 2026-05-23 之後的加入事件：從目前名單的 Date added 補（移除事件無從得知）
    last = old["date"].max()
    recent = cur[cur["date_added"] > last]
    extra = pd.DataFrame({"date": recent["date_added"], "add": recent["ticker"],
                          "add_name": recent["name"], "rem": None, "rem_name": None,
                          "reason": "（由目前名單 Date added 補）"})
    chg = pd.concat([extra, old], ignore_index=True).dropna(subset=["date"])
    chg = chg.sort_values("date", ascending=False).reset_index(drop=True)
    cur.to_csv(cur_p, index=False)
    chg.to_csv(chg_p, index=False)
    return cur, chg


def membership_intervals(cur: pd.DataFrame, chg: pd.DataFrame) -> pd.DataFrame:
    """回傳每段成分股期間 [start, end)：ticker, start, end（end=NaT 表示目前仍在）。"""
    members = {t: pd.NaT for t in cur["ticker"]}          # ticker → 這段期間的 end
    rows = []
    for _, c in chg.iterrows():                           # 由新到舊
        d = c["date"]
        if isinstance(c["add"], str) and c["add"] in members:              # d 之前它還不是成分股
            rows.append((c["add"], d, members.pop(c["add"])))
        if isinstance(c["rem"], str) and c["rem"] not in members:          # d 之前它是成分股
            members[c["rem"]] = d
    for t, end in members.items():                         # 撐到最早都還在的
        rows.append((t, pd.Timestamp("1900-01-01"), end))
    return pd.DataFrame(rows, columns=["ticker", "start", "end"]).sort_values(["ticker", "start"])


def membership_matrix(iv: pd.DataFrame, dates: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    """date × ticker 的 0/1 矩陣：那一天是不是 S&P 500 成分股。"""
    M = pd.DataFrame(False, index=dates, columns=list(tickers))
    for _, r in iv.iterrows():
        if r["ticker"] not in M.columns:
            continue
        end = r["end"] if pd.notna(r["end"]) else dates[-1] + pd.Timedelta(days=1)
        M.loc[(dates >= r["start"]) & (dates < end), r["ticker"]] = True
    return M


def load(data_dir: Path, refresh: bool = False):
    cur, chg = fetch_tables(data_dir, refresh)
    iv = membership_intervals(cur, chg)
    iv.to_csv(data_dir / "sp500_membership.csv", index=False)
    return cur, chg, iv


if __name__ == "__main__":
    d = Path(__file__).resolve().parents[1] / "data"
    cur, chg, iv = load(d, refresh=True)
    ever = sorted(iv["ticker"].unique())
    print(f"目前 {len(cur)} 檔；異動 {len(chg)} 筆；歷史上出現過 {len(ever)} 檔")
    for y in (2000, 2005, 2010, 2015, 2020, 2025):
        dt = pd.Timestamp(f"{y}-06-30")
        n = ((iv["start"] <= dt) & ((iv["end"] > dt) | iv["end"].isna())).sum()
        print(f"  {y}-06-30 成分股數 {n}")
    (d / "sp500_ever.txt").write_text("\n".join(ever))
