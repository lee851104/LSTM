"""SEC EDGAR 財報（XBRL companyfacts）→ point-in-time 基本面。

防止偷看未來：
  - 每個數字只在「filed（實際申報日）」的下一個交易日之後才可以用
  - 同一個會計期間如果後來被修正（restate），只用「第一次申報」的值
User-Agent 從環境變數 SEC_USER_AGENT 或 data/sec_user_agent.txt 讀（SEC 要求附聯絡方式；不寫在程式碼裡）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# 每個欄位依序嘗試多個 us-gaap 名稱（公司用的名稱不一樣，新準則也會改名）
CONCEPTS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "op_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "assets": ["Assets"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "liabilities": ["Liabilities"],
    "lt_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "shares_dil": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
}
DEI_SHARES = "EntityCommonStockSharesOutstanding"
FLOW = {"revenue", "cogs", "gross_profit", "op_income", "net_income", "eps", "cfo", "capex",
        "shares_dil"}


def _ua(data_dir: Path) -> dict:
    """SEC 要求 User-Agent 附聯絡方式：先讀環境變數 SEC_USER_AGENT，再讀 data/sec_user_agent.txt。"""
    import os
    ua = os.environ.get("SEC_USER_AGENT")
    p = data_dir / "sec_user_agent.txt"
    if not ua and p.exists():
        ua = p.read_text(encoding="utf-8-sig").strip()    # PowerShell 5.1 寫 utf8 會加 BOM
    if not ua:
        raise RuntimeError("請先建立 data/sec_user_agent.txt，內容像：stock-research-script 你的email")
    return {"User-Agent": ua}


def cik_map(data_dir: Path) -> dict[str, int]:
    p = data_dir / "sec_company_tickers.json"
    if not p.exists():
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=_ua(data_dir),
                         timeout=30)
        r.raise_for_status()
        p.write_text(r.text)
    d = json.loads(p.read_text())
    m = {v["ticker"].replace(".", "-"): int(v["cik_str"]) for v in d.values()}
    cur = data_dir / "sp500_current.csv"
    if cur.exists():                                    # Wikipedia 目前名單的 CIK 優先
        c = pd.read_csv(cur).dropna(subset=["cik"])
        m.update({t: int(k) for t, k in zip(c["ticker"], c["cik"])})
    return m


def _extract(facts: dict) -> pd.DataFrame:
    rows = []
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for field, names in CONCEPTS.items():
        for pri, name in enumerate(names):
            node = gaap.get(name)
            if not node:
                continue
            for unit, items in node.get("units", {}).items():
                if field != "eps" and field != "shares_dil" and unit != "USD":
                    continue
                for it in items:
                    if it.get("form", "").split("/")[0] not in ("10-K", "10-Q", "20-F", "40-F"):
                        continue
                    rows.append((field, pri, it.get("start"), it["end"], it["filed"], it["val"],
                                 it.get("form")))
    dei = facts.get("facts", {}).get("dei", {}).get(DEI_SHARES, {})
    for items in dei.get("units", {}).values():
        for it in items:
            rows.append(("shares_out", 0, None, it["end"], it["filed"], it["val"], it.get("form")))
    df = pd.DataFrame(rows, columns=["field", "pri", "start", "end", "filed", "val", "form"])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def fetch_all(tickers, data_dir: Path, sleep: float = 0.15) -> pd.DataFrame:
    """下載 companyfacts，只保留需要的欄位（不存原始 JSON）。結果快取在 data/fundamentals_raw.parquet。"""
    out_p = data_dir / "fundamentals_raw.parquet"
    done = pd.read_parquet(out_p) if out_p.exists() else pd.DataFrame()
    have = set(done["ticker"].unique()) if len(done) else set()
    miss_p = data_dir / "fundamentals_missing.txt"
    missing = set(miss_p.read_text().split()) if miss_p.exists() else set()
    cmap = cik_map(data_dir)
    parts, s = [done], requests.Session()
    s.headers.update(_ua(data_dir))
    todo = [t for t in tickers if t not in have and t not in missing]
    for i, t in enumerate(todo):
        cik = cmap.get(t)
        if cik is None:
            missing.add(t)
            continue
        try:
            r = s.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", timeout=60)
            if r.status_code == 404:
                missing.add(t)
                continue
            r.raise_for_status()
            df = _extract(r.json())
            df["ticker"] = t
            parts.append(df)
        except Exception as e:
            print(f"[warn] {t}: {e}", flush=True)
        time.sleep(sleep)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(todo)}", flush=True)
            pd.concat(parts, ignore_index=True).to_parquet(out_p)
    res = pd.concat(parts, ignore_index=True)
    res.to_parquet(out_p)
    miss_p.write_text("\n".join(sorted(missing)))
    return res


# --------------------------------------------------------------------------- 整理成季度序列
def quarterly(raw: pd.DataFrame) -> pd.DataFrame:
    """每檔、每欄位、每個會計期末 end → 單季值（流量）或期末值（存量），以及最早可用日 filed。
    流量：優先用 ~3 個月期間；Q4 用年度值減前三季（年度報告申報日才可用）。"""
    raw = raw.dropna(subset=["end", "filed"])
    # 同一 (ticker, field, start, end)：先挑最優先的 concept，再取第一次申報
    raw = raw.sort_values(["ticker", "field", "start", "end", "pri", "filed"])
    first = raw.groupby(["ticker", "field", "start", "end"], dropna=False).first().reset_index()
    out = []
    stock = first[~first["field"].isin(FLOW)]
    stock = stock.sort_values("filed").groupby(["ticker", "field", "end"]).first().reset_index()
    out.append(stock[["ticker", "field", "end", "filed", "val"]])

    flow = first[first["field"].isin(FLOW)].dropna(subset=["start"]).copy()
    flow["days"] = (flow["end"] - flow["start"]).dt.days
    cols = ["ticker", "field", "end", "filed", "val"]
    # (1) 直接申報的單季（~3 個月）
    direct = flow[flow["days"].between(80, 100)]
    direct = direct.sort_values("filed").groupby(["ticker", "field", "end"]).first().reset_index()[cols]
    direct["src"] = 0
    # (2) 年初至今（YTD）累計相減：現金流量表的 10-Q 通常只給 6／9 個月累計，Q4 = 全年 − 9 個月
    #     同一個起始日的累計值依期末排序，相鄰兩期相差 ~1 季才相減；可用日 = 較晚那份的申報日
    ytd = flow[flow["days"].between(80, 100) | flow["days"].between(170, 190) |
               flow["days"].between(260, 285) | flow["days"].between(350, 380)]
    ytd = ytd[~ytd["field"].isin(["eps", "shares_dil"])]          # 每股盈餘、加權股數不能相加減
    ytd = ytd.sort_values("filed").groupby(["ticker", "field", "start", "end"]).first().reset_index()
    ytd = ytd.sort_values(["ticker", "field", "start", "end"])
    g = ytd.groupby(["ticker", "field", "start"])
    gap = (ytd["end"] - g["end"].shift(1)).dt.days
    der = ytd.assign(val=ytd["val"] - g["val"].shift(1),
                     filed=np.maximum(ytd["filed"], g["filed"].shift(1)))
    der = der[gap.between(80, 100) & (ytd["days"] > 150)][cols]
    der["src"] = 1
    # (3) 加權股數 Q4：直接用全年值
    a = flow[(flow["field"] == "shares_dil") & flow["days"].between(350, 380)]
    a = a.sort_values("filed").groupby(["ticker", "field", "end"]).first().reset_index()[cols]
    a["src"] = 2
    q = pd.concat([direct, der, a]).sort_values(["src", "filed"])
    q = q.groupby(["ticker", "field", "end"]).first().reset_index()[cols]   # 直接申報的優先
    out.append(q.dropna(subset=["val"]))
    res = pd.concat(out, ignore_index=True)
    return res.sort_values(["ticker", "field", "end"]).drop_duplicates(["ticker", "field", "end"])


if __name__ == "__main__":
    import sys
    d = Path(__file__).resolve().parents[1] / "data"
    ticks = sys.argv[1:] or [p.stem for p in (d / "raw").glob("*.csv") if "." not in p.stem]
    df = fetch_all(ticks, d)
    print(df.groupby("field")["ticker"].nunique().to_string())
    qq = quarterly(df)
    qq.to_parquet(d / "fundamentals_q.parquet")
    print(qq.groupby("field").size().to_string())
