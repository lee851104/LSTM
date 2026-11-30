"""K 線規律視覺化介面（深色）。

啟動：.venv\\Scripts\\streamlit run app\\app.py
需要先跑：.venv\\Scripts\\python app\\precompute.py（或 --quick）
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
TEXT, MUTED, GRID, CARD = "#E6E6E6", "#9A9A9A", "rgba(255,255,255,0.07)", "#1E2128"
NEUTRAL = "#2A2D35"
LSTM_C = "#4FC3F7"
BEST_C = "#FF9F43"

NAMES = {
    "ret1": "當日報酬", "gap": "跳空", "body": "K棒實體", "upper": "上影線", "lower": "下影線",
    "range": "振幅", "clv": "收盤位置", "body_ratio": "實體比例", "v_chg": "量變化",
    "v_ma5r": "量比(5日)", "v_ma20r": "量比(20日)", "v_z20": "量能異常度", "v_trend": "量能趨勢",
    "pv_corr20": "價量同步度", "obv20": "OBV 方向", "mfi14": "資金流入", "vol_price_up": "帶量紅黑K",
    "ret5": "5日漲幅", "ret20": "20日漲幅", "ret60": "60日漲幅", "ma5_dist": "5日均線乖離",
    "ma20_dist": "20日均線乖離", "ma60_dist": "60日均線乖離", "vol20": "近期波動",
    "vol_ratio": "波動加速", "atr14": "平均振幅ATR", "rsi14": "RSI", "hi20_dist": "距20日高點",
    "lo20_dist": "距20日低點", "hi250_dist": "距52週高點", "doji": "十字線", "hammer": "錘子線",
    "shooting_star": "流星線", "engulf_bull": "多頭吞噬", "engulf_bear": "空頭吞噬",
    "rs20": "20日強過大盤", "rs60": "60日強過大盤", "beta60": "Beta", "corr60": "跟大盤同步度",
    "mkt_ret1": "大盤當日", "mkt_ret5": "大盤5日", "mkt_ret20": "大盤20日", "mkt_ret60": "大盤60日",
    "mkt_ma50_dist": "大盤50日乖離", "mkt_ma200_dist": "大盤200日乖離", "mkt_vol20": "大盤波動",
    "mkt_vol_ratio": "大盤波動加速", "mkt_v_ma20r": "大盤量比", "mkt_dd250": "大盤距高點",
    "vix": "VIX 恐慌指數", "vix_z60": "VIX 異常度", "vix_chg5": "VIX 5日變化",
}

CSS = """
<style>
.block-container {padding-top: 1.6rem;}
.vcard {background:%(card)s; border-radius:12px; padding:14px 16px; height:100%%;
        border:1px solid rgba(255,255,255,0.06);}
.vcard .lab {font-size:13px; color:%(muted)s; margin-bottom:4px;}
.vcard .big {font-size:28px; font-weight:600; line-height:1.2;}
.vcard .sub {font-size:13px; color:%(muted)s; margin-top:6px;}
.badge {display:inline-block; font-size:12px; padding:2px 8px; border-radius:6px; margin-right:6px;}
.reason {display:flex; align-items:center; gap:10px; padding:7px 0;
         border-bottom:1px solid rgba(255,255,255,0.06); font-size:14px;}
.reason .bar {height:8px; border-radius:4px;}
.hint {font-size:13px; color:%(muted)s;}
</style>
""" % {"card": CARD, "muted": MUTED}


def zh(c: str) -> str:
    if "_l" in c and c.rsplit("_l", 1)[1].isdigit():
        base, k = c.rsplit("_l", 1)
        return f"{NAMES.get(base, base)}（{k}天前）"
    return NAMES.get(c, c)


def colors(tw: bool):
    green, red = "#26A69A", "#EF5350"
    return (red, green) if tw else (green, red)     # (強/漲, 弱/跌)


def hex_rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def dark(fig, height):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, size=12),
                      margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


# --------------------------------------------------------------------------- 資料
DATASETS = {"app_sp500": "S&P 500（約 500 檔，合併模型）", "app": "美股大型股 127 檔",
            "app_quick": "測試用 10 檔"}


DATA = Path(os.environ.get("STOCKS_DATA", ROOT / "data"))   # 雲端（Hugging Face Space）會改成下載的位置
# 每日上線預測：GitHub Actions 每天 commit 到 repo 的 daily/；本機直接讀 repo 裡的 daily/
DAILY_URL = os.environ.get("DAILY_BASE_URL")    # 例：https://raw.githubusercontent.com/帳號/repo/main/daily
DAILY_DIR = ROOT / "daily"


def data_dirs() -> dict[str, str]:
    """可用的資料集（有算好 frame.parquet 的才列出）。"""
    return {str(DATA / k): v for k, v in DATASETS.items()
            if (DATA / k / "frame.parquet").exists()}


@st.cache_data(show_spinner="載入資料…")
def load_frame(d: str):
    f = pd.read_parquet(Path(d) / "frame.parquet")
    f["date"] = pd.to_datetime(f["date"])
    f["ticker"] = f["ticker"].astype("category")
    f["fwd20_ex"] = f["fwd20"] - f.groupby("date")["fwd20"].transform("mean")  # 扣掉同日平均
    meta = json.load(open(Path(d) / "meta.json", encoding="utf-8"))
    return f, meta


@st.cache_data(show_spinner=False)
def ticker_view(d: str, ticker: str, smooth: int):
    """強弱分數：模型機率平滑後，換算成「比這檔過去多少比例的日子強」（只和過去比，不偷看未來）。"""
    f, _ = load_frame(d)
    g = f[f.ticker == ticker].copy()
    for src, dst in (("p_rel", "score"), ("p_uniq", "uscore"), ("p_lstm", "lscore"),
                     ("p_cnn", "cscore")):
        if src not in g:
            g[dst] = np.nan
            continue
        s = (g[src] - 0.5).ewm(span=smooth, min_periods=1).mean()
        g[dst] = s.expanding(min_periods=60).rank(pct=True) * 100
        g.loc[g[src].isna(), dst] = np.nan
    g["vol_s"] = g.p_vol.ewm(span=max(2, smooth // 2), min_periods=1).mean()
    a, _ = load_alpha(d)
    if a is not None:
        ga = a[a["ticker"] == ticker].set_index("date")["p_alpha"]
        g["ascore"] = g["date"].map(ga) * 100        # 當天在成分股中的百分位（不平滑）
    else:
        g["ascore"] = np.nan
    return g


@st.cache_data(show_spinner=False, ttl=1800)
def load_alpha(d: str):
    """最佳選股模型：每天在 S&P 500 成分股中的百分位。
    = walk-forward 樣本外歷史（資料集的 alpha.parquet）＋ 每日上線預測（daily/，雲端每 30 分鐘從 GitHub 更新）。"""
    p = Path(d) / "alpha.parquet"
    if not p.exists():
        return None, None
    a = pd.read_parquet(p)
    a["date"] = pd.to_datetime(a["date"])
    meta = json.load(open(Path(d) / "alpha_meta.json", encoding="utf-8"))
    if Path(d).name == "app_sp500":
        live = load_daily(DAILY_URL)
        if len(live):
            a = pd.concat([a[a["date"] <= pd.Timestamp(meta["wf_last_date"])], live], ignore_index=True)
    return a, meta


def load_daily(url: str | None) -> pd.DataFrame:
    """daily/index.json 列出的每天一個 parquet；雲端只下載還沒有的日子（檔案存在本機 daily/）。"""
    import urllib.request
    if url:
        try:
            DAILY_DIR.joinpath("alpha").mkdir(parents=True, exist_ok=True)
            idx = json.loads(urllib.request.urlopen(f"{url}/index.json", timeout=20).read())
            recent = set(idx["dates"][-10:])            # 最近 10 天每次重算，要重抓；更早的已有就不抓
            for dt in idx["dates"]:
                f = DAILY_DIR / "alpha" / f"{dt}.parquet"
                if dt in recent or not f.exists():
                    f.write_bytes(urllib.request.urlopen(f"{url}/alpha/{dt}.parquet", timeout=20).read())
            DAILY_DIR.joinpath("latest.csv").write_bytes(
                urllib.request.urlopen(f"{url}/latest.csv", timeout=20).read())
        except Exception as e:
            print(f"[warn] 每日選股下載失敗，用現有的：{e}", flush=True)
    parts = [pd.read_parquet(f).assign(date=pd.Timestamp(f.stem))
             for f in sorted(DAILY_DIR.glob("alpha/*.parquet"))]
    return pd.concat(parts, ignore_index=True)[["date", "ticker", "p_alpha"]] if parts else pd.DataFrame()


def picks_page(d: str, up: str, down: str):
    """今日選股：最新一天的成分股排名前 20%，和 5 個交易日前比較。"""
    a, meta = load_alpha(d)
    if a is None:
        st.info("這個資料集沒有最佳選股模型。")
        return
    days = np.sort(a["date"].unique())
    last = pd.Timestamp(days[-1])
    live = meta.get("wf_last_date")
    st.markdown(f"## 今日選股　<span style='color:{MUTED};font-size:18px'>{last:%Y-%m-%d} 收盤後</span>",
                unsafe_allow_html=True)
    tag = ("每日上線預測（最終模型）" if live and last > pd.Timestamp(live)
           else "研究期的樣本外預測（walk-forward）")
    st.caption(f"資料來源：{tag}。模型：{meta['name']}，保留期 IC {meta['hold_ic']:.3f}"
               f"（t {meta['hold_ic_t']:.1f}）、只做多 Sharpe {meta['hold_lo_sharpe']:.2f}。"
               "訊號微弱，請當參考，不是投資建議。")
    info = None
    pk = DAILY_DIR / "latest.csv" if (DAILY_DIR / "latest.csv").exists() else Path(d) / "picks" / "latest.csv"
    if pk.exists():
        info = pd.read_csv(pk)[["ticker", "name", "sector"]].drop_duplicates("ticker")
    today = a[a["date"] == last].sort_values("p_alpha", ascending=False)
    prev_day = pd.Timestamp(days[-6]) if len(days) > 5 else None
    prev = set(a[(a["date"] == prev_day) & (a["p_alpha"] >= 0.8)]["ticker"]) if prev_day is not None else set()
    top = today[today["p_alpha"] >= 0.8].copy()
    top["百分位"] = (top["p_alpha"] * 100).round(1)
    top["5 天前"] = np.where(top["ticker"].isin(prev), "已在名單", "新進")
    if info is not None:
        top = top.merge(info, on="ticker", how="left")
    out = sorted(prev - set(top["ticker"]))
    c1, c2, c3 = st.columns(3)
    c1.markdown(card("買進名單（前 20%）", f"{len(top)} 檔", f"當天成分股 {len(today)} 檔"),
                unsafe_allow_html=True)
    c2.markdown(card("和 5 個交易日前比", f"新進 {(top['5 天前'] == '新進').sum()} 檔",
                     f"移出 {len(out)} 檔", up), unsafe_allow_html=True)
    c3.markdown(card("持有規則", "每 5 天檢查",
                     "前 20% 買進；已持有的掉到前 40% 以外才賣（緩衝帶，減少換手）"),
                unsafe_allow_html=True)
    cols = [c for c in ["ticker", "name", "sector", "百分位", "5 天前"] if c in top]
    st.dataframe(top[cols], hide_index=True, use_container_width=True, height=520)
    if out:
        st.markdown(f"**移出名單**：{'、'.join(out)}")
    if info is not None and "sector" in top:
        st.markdown("#### 名單的產業分布")
        st.bar_chart(top["sector"].value_counts())
    st.markdown("#### 個股排名走勢（近 120 個交易日）")
    t = st.selectbox("股票", sorted(today["ticker"]), key="pick_ticker")
    h = a[(a["ticker"] == t) & (a["date"] >= pd.Timestamp(days[max(0, len(days) - 120)]))]
    fig = go.Figure(go.Scatter(x=h["date"], y=h["p_alpha"] * 100, line=dict(color=BEST_C, width=2),
                               hovertemplate="%{x|%Y-%m-%d}　排名 %{y:.0f}<extra></extra>"))
    fig.add_hrect(y0=80, y1=100, fillcolor=hex_rgba(up, 0.12), line_width=0)
    dark(fig, 300).update_yaxes(range=[0, 100], title="成分股百分位")
    st.plotly_chart(fig, use_container_width=True)


@st.cache_resource(show_spinner="建立相似型態索引…")
def nn_index(d: str):
    f, _ = load_frame(d)
    E = f[[c for c in f.columns if c.startswith("e") and c[1:].isdigit()]].values
    return NearestNeighbors(n_neighbors=50).fit(E), E


@st.cache_data
def load_x(d: str, target: str, ticker: str):
    x = pd.read_parquet(Path(d) / f"x_{target}.parquet", filters=[("ticker", "==", ticker)])
    x["date"] = pd.to_datetime(x["date"])
    return x.set_index("date").drop(columns="ticker")


@st.cache_resource
def load_model(d: str, target: str, start: int):
    m = Path(d) / "models"
    s = np.load(m / f"{target}_{start}_scale.npz")
    return lgb.Booster(model_file=str(m / f"{target}_{start}.txt")), s["mu"], s["sd"]


def fold_for(meta, target, year):
    for fo in meta[target]["folds"]:
        if fo["start"] <= year <= fo["end"]:
            return fo
    return None


@st.cache_data(show_spinner=False)
def map_grid(d: str, cutoff, strict: bool, col: str, bins: int = 60, min_n: float = 40,
             sigma: float = 2.0):
    """型態地圖切格，每格算「之後 20 日平均報酬」。
    用高斯平滑（鄰近格子一起平均），讓區域連成一塊；樣本不足的地方不畫。"""
    from scipy.ndimage import gaussian_filter
    f, _ = load_frame(d)
    bg = f[f["date"] < cutoff] if strict else f
    bg = bg.dropna(subset=[col])
    xe = np.linspace(f.ux.min(), f.ux.max(), bins + 1)
    ye = np.linspace(f.uy.min(), f.uy.max(), bins + 1)
    n, _, _ = np.histogram2d(bg.ux, bg.uy, [xe, ye])
    s, _, _ = np.histogram2d(bg.ux, bg.uy, [xe, ye], weights=bg[col].clip(-0.5, 0.5) * 100)
    n_s, s_s = gaussian_filter(n, sigma), gaussian_filter(s, sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where((n_s * (2 * np.pi * sigma ** 2) >= min_n) & (n_s > 0.05), s_s / n_s, np.nan)
        n = n_s * (2 * np.pi * sigma ** 2)
    return xe, ye, m.T, n.T


def grid_value(xe, ye, m, x, y):
    i = np.clip(np.searchsorted(ye, y) - 1, 0, m.shape[0] - 1)
    j = np.clip(np.searchsorted(xe, x) - 1, 0, m.shape[1] - 1)
    return m[i, j]


# --------------------------------------------------------------------------- 因子空間
FACTORS = {
    "趨勢": ["ret20", "ret60", "ma20_dist", "ma60_dist", "hi20_dist", "lo20_dist", "hi250_dist",
             "rs20", "rs60"],
    "量能": ["v_trend", "v_ma20r", "v_z20", "obv20", "mfi14"],
    "波動": ["vol20", "atr14", "vol_ratio"],
}


@st.cache_data(show_spinner="計算因子空間…")
def factor_frame(d: str):
    """三個因子分數：同類特徵用穩健標準化後平均。
    標準化參數只用 2010 年以前的資料（walk-forward 測試期之前），之後的日子不偷看未來。"""
    f, _ = load_frame(d)
    cols = sorted({c for v in FACTORS.values() for c in v})
    x = pd.read_parquet(Path(d) / "x_vol20.parquet", columns=["ticker", "date"] + cols)
    x["date"] = pd.to_datetime(x["date"])
    ref = x[x["date"] < "2010-01-01"]
    ref = ref if len(ref) > 1000 else x
    med = ref[cols].median()
    iqr = (ref[cols].quantile(0.75) - ref[cols].quantile(0.25)).replace(0, 1e-6)
    z = ((x[cols] - med) / iqr).clip(-3, 3)
    out = x[["ticker", "date"]].copy()
    is_ref = (x["date"] < "2010-01-01").values if (x["date"] < "2010-01-01").sum() > 1000 \
        else np.ones(len(x), bool)
    for k, (name, cs) in enumerate(FACTORS.items()):
        v = z[cs].mean(axis=1)
        out[f"f{k}"] = ((v - v[is_ref].mean()) / v[is_ref].std()).clip(-3, 3).astype(np.float32)
    out = f[["ticker", "date", "fwd20", "fwd20_ex"]].reset_index() \
        .merge(out, on=["ticker", "date"], how="left").set_index("index")
    return out


def factor_chart(d, ticker, cur_date, strict, trail, smooth, excess, up, down, n_bg=7000):
    ff = factor_frame(d)
    col = "fwd20_ex" if excess else "fwd20"
    bg = ff[ff["date"] < cur_date - pd.Timedelta(days=35)] if strict else ff
    bg = bg.dropna(subset=[col, "f0", "f1", "f2"])
    if len(bg) > n_bg:
        bg = bg.sample(n_bg, random_state=0)
    g = ff[(ff.ticker == ticker) & (ff["date"] <= cur_date)].dropna(subset=["f0", "f1", "f2"])
    h = g.tail(trail + smooth * 3)
    tr = h[["f0", "f1", "f2"]].ewm(span=smooth).mean().tail(trail)
    td = h["date"].tail(trail)
    lim = 8 if excess else 12
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=bg.f0, y=bg.f1, z=bg.f2, mode="markers", hoverinfo="skip",
        marker=dict(size=2.2, opacity=0.45, color=(bg[col] * 100).clip(-lim, lim), cmid=0,
                    colorscale=[[0, down], [0.5, NEUTRAL], [1, up]],
                    colorbar=dict(title=dict(text="之後20日<br>" + ("超額%" if excess else "報酬%"),
                                             font=dict(size=11)), thickness=8, len=0.6))))
    fig.add_trace(go.Scatter3d(
        x=tr.f0, y=tr.f1, z=tr.f2, mode="lines", line=dict(color="white", width=7),
        text=td.dt.strftime("%Y-%m-%d"),
        hovertemplate="%{text}<br>趨勢 %{x:.2f}　量能 %{y:.2f}　波動 %{z:.2f}<extra></extra>"))
    if len(tr):
        fig.add_trace(go.Scatter3d(
            x=[tr.f0.iloc[0], tr.f0.iloc[-1]], y=[tr.f1.iloc[0], tr.f1.iloc[-1]],
            z=[tr.f2.iloc[0], tr.f2.iloc[-1]], mode="markers+text",
            text=[f"{trail}天前", "現在"], textposition="top center",
            textfont=dict(color=[MUTED, "white"], size=[11, 14]), hoverinfo="skip",
            marker=dict(size=[4, 9], color="white", symbol=["circle", "circle-open"])))
    axis = lambda t: dict(title=dict(text=t, font=dict(color=TEXT)), color=MUTED,
                          gridcolor="rgba(255,255,255,0.12)", backgroundcolor="rgba(0,0,0,0)",
                          zerolinecolor="rgba(255,255,255,0.35)", range=[-3, 3])
    fig.update_layout(template="plotly_dark", height=560, paper_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=0, r=0, t=0, b=0), showlegend=False, font=dict(color=TEXT),
                      scene=dict(xaxis=axis("趨勢 → 強"), yaxis=axis("量能 → 增"),
                                 zaxis=axis("波動 → 大"), aspectmode="cube",
                                 camera=dict(eye=dict(x=1.25, y=-1.15, z=0.55), center=dict(x=0, y=0, z=-0.1))))

    # 白話解讀：目前位置附近的歷史表現、各軸怎麼移動
    info = {}
    if len(tr):
        now, then = tr.iloc[-1], tr.iloc[0]
        full = ff[ff["date"] < cur_date - pd.Timedelta(days=35)] if strict else ff
        full = full.dropna(subset=[col, "f0", "f1", "f2"])
        dist = np.sqrt(((full[["f0", "f1", "f2"]].values - now.values) ** 2).sum(1))
        near = full[dist < 0.5]
        info = {"now": now, "delta": now - then, "n": len(near),
                "avg": near[col].mean() * 100 if len(near) else np.nan,
                "win": (near[col] > 0).mean() * 100 if len(near) else np.nan}
    return fig, info


def describe_factor(info, trail, up, down):
    if not info:
        return ""
    lv = lambda v, hi, lo, mid: hi if v > 0.4 else lo if v < -0.4 else mid
    now, dl = info["now"], info["delta"]
    pos = "、".join([lv(now.f0, "趨勢強", "趨勢弱", "趨勢普通"), lv(now.f1, "量能大", "量能小", "量能普通"),
                    lv(now.f2, "波動大", "波動小", "波動普通")])

    def mv(v, upw, dnw, c_up, c_dn):
        if v > 0.15:
            return f'<span style="color:{c_up}">{upw} ↑</span>'
        if v < -0.15:
            return f'<span style="color:{c_dn}">{dnw} ↓</span>'
        return '<span style="color:%s">持平 →</span>' % MUTED
    rows = [("趨勢", mv(dl.f0, "轉強", "轉弱", up, down)),
            ("量能", mv(dl.f1, "放大", "萎縮", TEXT, TEXT)),
            ("波動", mv(dl.f2, "放大", "收斂", "#C792EA", TEXT))]
    html = (f'<div class="vcard"><div class="lab">現在的位置</div>'
            f'<div style="font-size:20px;font-weight:600;margin:4px 0 10px">{pos}</div>'
            f'<div class="lab">最近 {trail} 天怎麼移動</div>')
    html += "".join(f'<div class="reason"><div style="width:40%">{a}</div><div>{b}</div></div>'
                    for a, b in rows)
    if info["n"] >= 30:
        c = up if info["avg"] > 0.3 else down if info["avg"] < -0.3 else TEXT
        html += (f'<div class="lab" style="margin-top:12px">歷史上落在這附近的 {info["n"]:,} 次</div>'
                 f'<div style="font-size:20px;font-weight:600;color:{c}">之後 20 日平均 '
                 f'{info["avg"]:+.2f}%</div><div class="sub">其中 {info["win"]:.0f}% 的情況是正的</div>')
    else:
        html += '<div class="sub" style="margin-top:12px">這附近歷史樣本太少（&lt;30），無法統計。</div>'
    return html + "</div>"


def neighbors(f, d, row_pos, cur_date, k=50):
    nn, E = nn_index(d)
    dist, idx = nn.kneighbors(E[row_pos:row_pos + 1], n_neighbors=min(3000, len(E)))
    cand = f.iloc[idx[0]].assign(dist=dist[0])
    cand = cand[(cand["date"] < cur_date - pd.Timedelta(days=35)) & cand["fwd20"].notna()]
    return cand.head(k)


# --------------------------------------------------------------------------- 圖
def segments(mask: pd.Series):
    """把連續為 True 的日子合併成區段 (起, 迄)。"""
    out, start, prev = [], None, None
    for dt, v in mask.items():
        if v and start is None:
            start = dt
        if not v and start is not None:
            out.append((start, prev))
            start = None
        prev = dt
    if start is not None:
        out.append((start, prev))
    return out


def main_chart(g: pd.DataFrame, bars: int, up: str, down: str):
    g = g.tail(bars)
    x = g["date"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.58, 0.14, 0.28],
                        subplot_titles=("", "", "強弱分數（50＝普通，越高越強）　與　波動放大機率"))
    s = g.set_index("date")["score"]
    for a, b in segments(s >= 70):
        fig.add_vrect(x0=a, x1=b, fillcolor=hex_rgba(up, 0.12), line_width=0, row=1, col=1)
    for a, b in segments(s <= 30):
        fig.add_vrect(x0=a, x1=b, fillcolor=hex_rgba(down, 0.12), line_width=0, row=1, col=1)
    fig.add_trace(go.Candlestick(x=x, open=g.open, high=g.high, low=g.low, close=g.close,
                                 increasing=dict(line_color=up, fillcolor=up),
                                 decreasing=dict(line_color=down, fillcolor=down),
                                 name="K 線", showlegend=False), 1, 1)
    for n, c in ((20, "#F5C451"), (60, "#7FA7F5")):
        fig.add_trace(go.Scatter(x=x, y=g.close.rolling(n).mean(), line=dict(color=c, width=1),
                                 name=f"{n}日均線", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Bar(x=x, y=g.volume, marker_color=np.where(g.close >= g.open, up, down),
                         opacity=0.6, name="成交量", showlegend=False), 2, 1)
    sc = g.score
    fig.add_trace(go.Scatter(x=x, y=np.where(sc >= 50, sc, 50), line=dict(width=0), fill=None,
                             showlegend=False, hoverinfo="skip"), 3, 1)
    fig.add_trace(go.Scatter(x=x, y=np.full(len(x), 50), line=dict(width=0), fill="tonexty",
                             fillcolor=hex_rgba(up, 0.35), showlegend=False, hoverinfo="skip"), 3, 1)
    fig.add_trace(go.Scatter(x=x, y=np.where(sc <= 50, sc, 50), line=dict(width=0), fill="tonexty",
                             fillcolor=hex_rgba(down, 0.35), showlegend=False, hoverinfo="skip"), 3, 1)
    fig.add_trace(go.Scatter(x=x, y=sc, line=dict(color=TEXT, width=1.8), name="強弱分數",
                             hovertemplate="強弱分數 %{y:.0f}<extra></extra>"), 3, 1)
    if g.uscore.notna().any():
        fig.add_trace(go.Scatter(x=x, y=g.uscore, line=dict(color="#F5C451", width=1.3),
                                 name="獨特訊號", opacity=0.85,
                                 hovertemplate="獨特訊號 %{y:.0f}<extra></extra>"), 3, 1)
    if g.ascore.notna().any():
        fig.add_trace(go.Scatter(x=x, y=g.ascore, line=dict(color=BEST_C, width=1.6),
                                 name="最佳選股模型（成分股排名）",
                                 hovertemplate="最佳模型排名 %{y:.0f}<extra></extra>"), 3, 1)
    if g.lscore.notna().any():
        fig.add_trace(go.Scatter(x=x, y=g.lscore, line=dict(color=LSTM_C, width=1.3),
                                 name="LSTM", opacity=0.9,
                                 hovertemplate="LSTM %{y:.0f}<extra></extra>"), 3, 1)
    fig.add_trace(go.Scatter(x=x, y=g.vol_s * 100, line=dict(color="#C792EA", width=1.2, dash="dot"),
                             name="波動放大機率%", hovertemplate="波動放大 %{y:.0f}%<extra></extra>"),
                  3, 1)
    for yv in (30, 50, 70):
        fig.add_hline(y=yv, line_dash="dot", line_color="rgba(255,255,255,0.15)", row=3, col=1)
    dark(fig, 640)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"))
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_annotations(font=dict(size=12, color=MUTED), x=0, xanchor="left")
    return fig


def pattern_map(d, g, cur_date, strict, trail, smooth, excess, up, down):
    cutoff = (cur_date - pd.Timedelta(days=35)).to_period("M").to_timestamp()
    xe, ye, m, n = map_grid(d, cutoff, strict, "fwd20_ex" if excess else "fwd20")
    lim = 1.5 if excess else 3
    fig = go.Figure(go.Heatmap(
        x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2, z=m, customdata=n,
        zmid=0, zmin=-lim, zmax=lim, colorscale=[[0, down], [0.5, NEUTRAL], [1, up]],
        colorbar=dict(title=dict(text="之後20日<br>" + ("超額%" if excess else "報酬%"),
                                 font=dict(size=11)), thickness=8, len=0.7),
        hovertemplate="這類型態之後 20 日平均 %{z:+.2f}%<br>歷史樣本 %{customdata:.0f} 次"
                      "<extra></extra>"))
    h = g[g["date"] <= cur_date].tail(trail + smooth * 3)
    tx = h.ux.ewm(span=smooth).mean().tail(trail)
    ty = h.uy.ewm(span=smooth).mean().tail(trail)
    td = h["date"].tail(trail)
    fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines", line=dict(color="white", width=2.5),
                             text=td.dt.strftime("%Y-%m-%d"), hovertemplate="%{text}<extra></extra>"))
    if len(tx) >= 2:
        fig.add_annotation(x=tx.iloc[-1], y=ty.iloc[-1], ax=tx.iloc[-3], ay=ty.iloc[-3],
                           xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=3, arrowsize=1.6, arrowwidth=2.5, arrowcolor="white", text="")
        fig.add_annotation(x=tx.iloc[0], y=ty.iloc[0], text=f"{trail}天前", showarrow=False,
                           font=dict(color=MUTED, size=11), yshift=12)
        fig.add_annotation(x=tx.iloc[-1], y=ty.iloc[-1], text="<b>現在</b>", showarrow=False,
                           font=dict(color="white", size=13), yshift=16)
    dark(fig, 470)
    fig.update_layout(showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False))
    here = grid_value(xe, ye, m, tx.iloc[-1], ty.iloc[-1]) if len(tx) else np.nan
    before = grid_value(xe, ye, m, tx.iloc[0], ty.iloc[0]) if len(tx) else np.nan
    return fig, here, before


def neighbor_chart(f, g, nb, cur_date, up, down):
    fig = go.Figure()
    past = g[g["date"] <= cur_date].tail(30)
    base = past.close.iloc[-1]
    paths = []
    for _, r in nb.iterrows():
        s = f[f.ticker == r.ticker]
        i = s.index.get_loc(r.name)
        seg = s.iloc[i: i + 21]
        yy = (seg.close.values / s.close.iloc[i] - 1) * 100
        xx = np.arange(len(seg))
        paths.append(pd.Series(yy, index=xx))
        fig.add_trace(go.Scatter(x=xx, y=yy, mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color=up if yy[-1] > 0 else down, width=0.8),
                                 opacity=0.3))
    if paths:
        P = pd.concat(paths, axis=1)
        fig.add_trace(go.Scatter(x=P.index, y=P.quantile(0.75, axis=1), line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=P.index, y=P.quantile(0.25, axis=1), line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(255,255,255,0.10)",
                                 name="一半的情況落在這區"))
        fig.add_trace(go.Scatter(x=P.index, y=P.median(axis=1), line=dict(color="#F5C451", width=3),
                                 name="典型走勢（中位數）",
                                 hovertemplate="第 %{x} 天：%{y:+.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=np.arange(-len(past) + 1, 1), y=(past.close / base - 1) * 100,
                             line=dict(color="white", width=2.5), name="這檔最近 30 天"))
    fig.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.15)")
    dark(fig, 470)
    fig.update_layout(xaxis_title="交易日（0 ＝ 現在）", yaxis_title="相對現在 %",
                      legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"))
    return fig


def reasons(d, meta, target, ticker, cur_date, up, down, top=6):
    fo = fold_for(meta, target, cur_date.year)
    if fo is None:
        return None, None
    x = load_x(d, target, ticker)
    if cur_date not in x.index:
        return None, None
    bst, mu, sd = load_model(d, target, fo["start"])
    z = np.clip((x.loc[[cur_date]].values - mu) / sd, -5, 5)
    contrib = bst.predict(z, pred_contrib=True)[0][:-1]
    cols = meta[target]["features"]
    order = np.argsort(-np.abs(contrib))[:top]
    mx = np.abs(contrib[order]).max() + 1e-12
    good = "加分（偏強）" if target == "rel5" else "波動↑"
    bad = "扣分（偏弱）" if target == "rel5" else "波動↓"
    html = []
    for k in order:
        zz = z[0, k]
        lvl = "偏高" if zz > 0.5 else "偏低" if zz < -0.5 else "普通"
        c = contrib[k]
        col = up if c > 0 else down
        if target == "vol20":
            col = "#C792EA" if c > 0 else MUTED
        html.append(
            f'<div class="reason"><div style="width:42%">{zh(cols[k])}'
            f'<span class="hint">　目前{lvl}</span></div>'
            f'<div style="width:38%"><div class="bar" style="width:{abs(c) / mx * 100:.0f}%;'
            f'background:{col}"></div></div>'
            f'<div style="width:20%;color:{col};text-align:right">{good if c > 0 else bad}</div></div>')
    return "".join(html), fo


def card(label, big, sub, color=TEXT):
    return (f'<div class="vcard"><div class="lab">{label}</div>'
            f'<div class="big" style="color:{color}">{big}</div><div class="sub">{sub}</div></div>')


# --------------------------------------------------------------------------- 版面
def main():
    st.set_page_config(page_title="K 線規律視覺化", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    dirs = data_dirs()
    if not dirs:
        st.error("找不到預先計算的資料，請先執行 `.venv\\Scripts\\python app\\precompute.py`")
        return
    with st.sidebar:
        d = st.selectbox("資料集", list(dirs), format_func=dirs.get)
        has_alpha = (Path(d) / "alpha.parquet").exists()
        page = st.radio("頁面", ["個股分析", "今日選股"] if has_alpha else ["個股分析"], horizontal=True)
    if page == "今日選股":
        with st.sidebar:
            tw0 = st.toggle("台股配色（紅漲綠跌）", value=True, key="tw_picks")
        return picks_page(d, *colors(tw0))
    f, meta = load_frame(d)
    combo = len(meta["rel5"].get("models", ["lgbm"])) > 1

    with st.sidebar:
        tickers = sorted(f.ticker.unique())
        ticker = st.selectbox("股票", tickers, index=tickers.index("NVDA") if "NVDA" in tickers else 0)
        raw_dates = f.loc[(f.ticker == ticker) & f.p_rel.notna(), "date"]
        dates = raw_dates.dt.date.tolist() or f.loc[f.ticker == ticker, "date"].dt.date.tolist()
        key = f"di_{ticker}"
        if key not in st.session_state:
            st.session_state[key] = len(dates) - 1
        st.caption("往前／往後看（20 天、1 天）")
        cs = st.columns(4)
        step = {"◀◀": -20, "◀": -1, "▶": 1, "▶▶": 20}
        for col, lab in zip(cs, step):
            if col.button(lab, use_container_width=True):
                st.session_state[key] = int(np.clip(st.session_state[key] + step[lab], 0,
                                                    len(dates) - 1))
        st.slider("日期", 0, len(dates) - 1, key=key, label_visibility="collapsed")
        cur_date = pd.Timestamp(dates[st.session_state[key]])
        tw = st.toggle("台股配色（紅漲綠跌）", value=True)
        smooth = st.slider("平滑天數", 3, 20, 8, 1, help="越大越穩定、反應越慢")
        with st.expander("進階設定"):
            bars = st.slider("顯示幾根 K 棒", 60, 500, 160, 20)
            trail = st.slider("地圖軌跡天數", 10, 120, 40, 5)
            strict = st.checkbox("地圖只用當日以前的資料", value=True)
            excess = st.checkbox("地圖扣除同日大盤平均", value=True)
        st.caption(f"{f.ticker.nunique()} 檔；強弱判讀模型："
                   + ("LightGBM＋Logistic 合併" if combo else "LightGBM"))

    up, down = colors(tw)
    g = ticker_view(d, ticker, smooth)
    gi = g[g["date"] <= cur_date]
    cur = gi.iloc[-1]
    row_pos = f.index.get_loc(cur.name)
    nb = neighbors(f, d, row_pos, cur_date)
    fo_rel = fold_for(meta, "rel5", cur_date.year)
    fo_vol = fold_for(meta, "vol20", cur_date.year)

    st.markdown(f"## {ticker}　<span style='color:{MUTED};font-size:18px'>"
                f"{cur_date:%Y-%m-%d} 收盤後　收 {cur.close:,.2f}</span>", unsafe_allow_html=True)

    # ---------- 白話結論
    sc = cur.score
    prev = gi.score.iloc[-11] if len(gi) > 11 else np.nan
    dlt = sc - prev if pd.notna(sc) and pd.notna(prev) else np.nan
    if pd.isna(sc):
        s_big, s_col, s_sub = "—", MUTED, "此日期沒有樣本外模型"
    else:
        s_big, s_col = ("偏強", up) if sc >= 65 else ("偏弱", down) if sc <= 35 else ("中性", TEXT)
        s_sub = f"強弱分數 {sc:.0f}：比這檔過去 {sc:.0f}% 的日子強"
    if pd.isna(dlt):
        t_big, t_col, t_sub = "—", MUTED, ""
    else:
        t_big, t_col = ("轉強中 ↗", up) if dlt >= 10 else ("轉弱中 ↘", down) if dlt <= -10 \
            else ("持平 →", TEXT)
        t_sub = f"近 10 天強弱分數 {dlt:+.0f}"
    if len(nb):
        wr = (nb.fwd20 > 0).mean() * 100
        n_big = f"{int((nb.fwd20 > 0).sum())} / {len(nb)} 次上漲"
        n_col = up if wr >= 60 else down if wr <= 40 else TEXT
        n_sub = f"之後 20 日典型報酬 {nb.fwd20.median() * 100:+.1f}%"
    else:
        n_big, n_col, n_sub = "—", MUTED, ""
    pv = cur.vol_s
    v_big, v_col = ("可能放大", "#C792EA") if pv >= 0.6 else ("趨於平穩", TEXT) if pv <= 0.4 \
        else ("正常", TEXT)
    v_sub = f"未來 20 日波動放大機率 {pv * 100:.0f}%"
    us = cur.get("uscore", np.nan)
    if pd.isna(us):
        u_big, u_col, u_sub = "—", MUTED, "此日期沒有樣本外模型"
    else:
        u_big, u_col = ("偏強", up) if us >= 65 else ("偏弱", down) if us <= 35 else ("中性", TEXT)
        u_sub = f"扣掉反轉、動能、低波動等已知因子後：{us:.0f} 分"
    ls = cur.get("lscore", np.nan)
    if "p_lstm" not in f:
        l_big, l_col, l_sub = "—", MUTED, "這個資料集沒有 LSTM，請切到「美股大型股 127 檔」"
    elif pd.isna(ls):
        l_big, l_col, l_sub = "—", MUTED, "此日期沒有樣本外模型"
    else:
        l_big, l_col = ("偏強", up) if ls >= 65 else ("偏弱", down) if ls <= 35 else ("中性", TEXT)
        side = lambda v: 1 if v >= 65 else -1 if v <= 35 else 0
        agree = ("和左邊的強弱判讀同方向" if side(ls) == side(sc) and side(ls) != 0
                 else "和左邊的強弱判讀相反" if side(ls) * side(sc) == -1 else "")
        l_sub = f"看最近 30 根 K 棒＋量的序列：{ls:.0f} 分" + (f"，{agree}" if agree else "")
    # ---------- 最佳選股模型（歷史成分股驗證）
    alpha, ameta = load_alpha(d)
    if alpha is not None:
        asc = cur.get("ascore", np.nan)
        if pd.isna(asc):
            a_big, a_col = "—", MUTED
            a_sub = "這一天這檔不在當時的 S&P 500 成分股，或還沒有樣本外預測"
        else:
            a_big, a_col = (("買進名單", up) if asc >= 80 else ("偏強", up) if asc >= 60
                            else ("偏弱", down) if asc <= 40 else ("中段", TEXT))
            a_sub = f"當天在 S&P 500 成分股中排第 {asc:.0f} 百分位（前 20% 會被買進，每 5 天檢查）"
        ca, cb = st.columns([1, 2])
        ca.markdown(card("最佳選股模型（預測未來 5 日相對表現）", a_big, a_sub, a_col),
                    unsafe_allow_html=True)
        cb.markdown(card("這個模型的可信度（2018–2026 保留期，挑模型時沒用到）",
                         f"IC {ameta['hold_ic']:.3f}（t {ameta['hold_ic_t']:.1f}）",
                         f"只做多前 20%、扣成本後每年超額約 {ameta['hold_lo_cagr'] * 100:.1f}%"
                         f"（Sharpe {ameta['hold_lo_sharpe']:.2f}）。訊號微弱，"
                         "扣掉「試了很多組」的運氣後統計上不顯著，請當參考。"),
                    unsafe_allow_html=True)
        with st.expander(f"{cur_date:%Y-%m-%d} 的模型買進名單（成分股前 20%）"):
            day = alpha[alpha["date"] == cur_date].sort_values("p_alpha", ascending=False)
            top = day[day["p_alpha"] >= 0.8]
            if len(top):
                st.dataframe(top.assign(百分位=(top["p_alpha"] * 100).round(1))[["ticker", "百分位"]],
                             hide_index=True, height=300)
                st.caption(f"共 {len(top)} 檔（當天成分股 {len(day)} 檔）。實際持股會用 0.2 的緩衝帶，"
                           "已在名單上的股票掉到前 40% 以外才賣出，以減少換手。")
            else:
                st.info("這一天沒有模型預測。")
        st.markdown("")

    cols5 = st.columns(6)
    for col, args_ in zip(cols5, (("現在的型態", s_big, s_sub, s_col),
                                  ("LSTM 序列模型", l_big, l_sub, l_col),
                                  ("獨特訊號（教科書因子以外）", u_big, u_sub, u_col),
                                  ("最近的變化", t_big, t_sub, t_col),
                                  ("歷史上最像的 50 次", n_big, n_sub, n_col),
                                  ("接下來的波動", v_big, v_sub, v_col))):
        col.markdown(card(*args_), unsafe_allow_html=True)

    def badge(name, fo, good):
        if not fo:
            return ""
        a = fo["auc"]
        ok = a >= good
        bg, fg = ("rgba(38,166,154,0.18)", "#5FD3C4") if ok else ("rgba(245,196,81,0.15)", "#F5C451")
        word = "可信" if ok else "接近亂猜，僅供參考"
        return (f'<span class="badge" style="background:{bg};color:{fg}">'
                f'{name}：此期準確度 AUC {a:.2f}（{word}）</span>')
    fo_lstm = fold_for(meta, "lstm", cur_date.year) if "lstm" in meta else None
    st.markdown('<div style="margin:10px 0 4px">' + badge("強弱判讀", fo_rel, 0.53)
                + badge("LSTM", fo_lstm, 0.53)
                + badge("波動判讀", fo_vol, 0.6) + "</div>", unsafe_allow_html=True)

    # ---------- 主圖
    st.plotly_chart(main_chart(gi, bars, up, down), use_container_width=True)
    st.markdown(f'<div class="hint">K 線背景：<span style="color:{up}">■</span> 強弱分數 ≥ 70 的期間、'
                f'<span style="color:{down}">■</span> ≤ 30 的期間。'
                '下方白線是強弱分數，黃線是獨特訊號（扣掉已知因子），'
                + (f'<span style="color:{LSTM_C}">藍線是 LSTM</span>（直接讀 K 棒序列的神經網路），'
                   if "p_lstm" in f else "")
                + (f'<span style="color:{BEST_C}">橘線是最佳選股模型的成分股排名</span>（80 以上＝買進名單），'
                   if g.ascore.notna().any() else "")
                + '紫色虛線是波動放大機率。</div>',
                unsafe_allow_html=True)

    # ---------- 型態地圖 / 相似型態
    a, b = st.columns(2)
    with a:
        st.markdown("#### 型態地圖：現在往哪裡走")
        fig, here, before = pattern_map(d, gi, cur_date, strict, trail, smooth, excess, up, down)
        st.plotly_chart(fig, use_container_width=True)
        if pd.notna(here):
            word = "之後表現較好" if here > 0.3 else "之後表現較差" if here < -0.3 else "之後表現普通"
            mv = ""
            if pd.notna(before):
                mv = "，比 {} 天前的位置{}".format(
                    trail, "更好" if here - before > 0.3 else "更差" if here - before < -0.3 else "差不多")
            st.markdown(f'<div class="hint">把所有歷史 K 線＋量型態依相似度排成地圖，'
                        f'顏色是那類型態之後 20 日的平均表現。白色箭頭是這檔的移動軌跡。<br>'
                        f'<b style="color:{TEXT}">目前所在區域：{word}（{here:+.2f}%）{mv}。</b></div>',
                        unsafe_allow_html=True)
    with b:
        st.markdown("#### 歷史上最像的 50 次，後來怎麼走")
        if len(nb):
            st.plotly_chart(neighbor_chart(f, gi, nb, cur_date, up, down), use_container_width=True)
            st.markdown('<div class="hint">只從 35 天以前的歷史找（不偷看未來）。'
                        '細線是每一次的實際走勢，黃線是典型走勢。</div>', unsafe_allow_html=True)

    # ---------- 原因
    # ---------- 3D 因子空間
    st.markdown("#### 3D 因子空間：趨勢 × 量能 × 波動")
    fa, fb = st.columns([2.2, 1])
    with fa:
        ffig, finfo = factor_chart(d, ticker, cur_date, strict, trail, smooth, excess, up, down)
        st.plotly_chart(ffig, use_container_width=True, config={"scrollZoom": False})
    with fb:
        st.markdown(describe_factor(finfo, trail, up, down), unsafe_allow_html=True)
        st.markdown('<div class="hint" style="margin-top:10px">每個點是歷史上某檔股票的某一天，'
                    '位置由三個分數決定（0＝普通，往外越極端），顏色是之後 20 日的表現。'
                    '白線是這檔股票的軌跡。左鍵拖曳旋轉、右鍵拖曳平移；雙擊回到原本視角。</div>', unsafe_allow_html=True)
        with st.expander("三個軸怎麼算"):
            st.markdown("\n".join(f"- **{k}**：" + "、".join(zh(c) for c in v)
                                  for k, v in FACTORS.items()))
            st.caption("各特徵用 2010 年以前的資料做標準化（中位數／四分位距），同類取平均。")

    st.markdown("#### 為什麼這樣判斷")
    r1, r2 = st.columns(2)
    for col, target, title in ((r1, "rel5", "強弱判讀的主要原因" + ("（合併模型中的 LightGBM 部分）" if combo else "")), (r2, "vol20", "波動判讀的主要原因")):
        with col:
            html, fo = reasons(d, meta, target, ticker, cur_date, up, down)
            st.markdown(f"**{title}**", unsafe_allow_html=True)
            if html:
                st.markdown(html, unsafe_allow_html=True)
                st.markdown(f'<div class="hint" style="margin-top:6px">使用 {fo["start"]}–{fo["end"]} '
                            '期模型（只用之前的資料訓練）。長條越長影響越大。</div>',
                            unsafe_allow_html=True)
            else:
                st.info("此日期沒有樣本外模型（2010 年起才有）。")

    with st.expander("相似型態明細"):
        if len(nb):
            st.dataframe(nb.assign(日期=nb["date"].dt.strftime("%Y-%m-%d"), 相似距離=nb.dist.round(3),
                                   之後20日報酬=(nb.fwd20 * 100).round(2))
                         [["ticker", "日期", "相似距離", "之後20日報酬"]], hide_index=True)
    with st.expander("模型各期準確度（樣本外 AUC，0.5＝亂猜）"):
        label = {"rel5": "強弱", "lstm": "LSTM", "cnn": "CNN", "vol20": "波動"}
        rows = [{"模型": label[t], "期間": f"{fo['start']}-{fo['end']}", "AUC": round(fo["auc"], 3)}
                for t in label if t in meta for fo in meta[t]["folds"]]
        st.dataframe(pd.DataFrame(rows).pivot(index="期間", columns="模型", values="AUC"))
    if alpha is not None:
        with st.expander("最佳選股模型：怎麼來的、逐年 IC"):
            st.markdown(
                f"- **{ameta['name']}**：{len(ameta['members'])} 個 LightGBM 設定的排名平均："
                + "、".join(f"`{m}`" for m in ameta["members"]) + "\n"
                "- 股票池是 S&P 500 **歷史成分股**（每天只用當天在指數裡的股票），沒有倖存者偏差\n"
                "- 每 2 年重訓，只用過去資料；挑選規則事先固定，只看 2010–2017 開發期\n"
                f"- 開發期 IC {ameta['dev_ic']:.3f}；保留期 IC {ameta['hold_ic']:.3f}"
                f"（t {ameta['hold_ic_t']:.2f}）；只做多年換手約 {ameta['lo_turnover']:.0f} 次\n"
                "- 和上方「強弱分數」不同：強弱分數是和這檔自己的過去比，這裡是**當天和其他成分股比**")
            yic = pd.Series(ameta["yearly_ic"], name="IC（每日跨股相關的年平均）")
            st.dataframe(yic.round(4).to_frame())


main()
