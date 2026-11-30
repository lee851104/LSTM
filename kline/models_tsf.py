"""時間序列預測架構改成「漲跌分類」版本：DLinear、PatchTST、TFT（精簡版）。

輸入都是 (B, W, F)：W 根 K 棒、F 個已標準化特徵；輸出一個 logit（贏過同日中位數的機率）。
跟原論文的差別：原本是「預測未來 H 步的數值」，這裡把輸出頭換成二元分類，
其餘核心結構（DLinear 的趨勢/季節分解、PatchTST 的通道獨立 patch、TFT 的變數選擇 +
LSTM + 可解釋注意力）保留，才能放進同一套 walk-forward 跟 LSTM/CNN 公平比較。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- DLinear
class DLinearNet(nn.Module):
    """Zeng et al. 2023。移動平均把序列拆成趨勢 + 殘差，各自只做一層線性（跨通道共用權重）。
    用來檢驗：複雜的 Transformer 到底有沒有贏過「幾乎是線性」的模型。"""

    def __init__(self, f, w, kernel=5, k=4):
        super().__init__()
        self.kernel = kernel
        self.trend = nn.Linear(w, k)
        self.season = nn.Linear(w, k)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(f * k, 1))

    def forward(self, x):                              # (B,W,F)
        z = x.transpose(1, 2)                          # (B,F,W)
        p = self.kernel // 2
        zp = torch.cat([z[..., :1].expand(-1, -1, p), z, z[..., -1:].expand(-1, -1, p)], -1)
        trend = F.avg_pool1d(zp, self.kernel, stride=1)
        out = self.trend(trend) + self.season(z - trend)   # (B,F,k)
        return self.head(out.flatten(1)).squeeze(-1)


# --------------------------------------------------------------------------- PatchTST
class PatchTSTNet(nn.Module):
    """Nie et al. 2023。每個特徵（通道）各自切成重疊的小段 patch，當成 token 丟進共用的
    Transformer encoder（通道獨立）；最後把所有通道的表示接起來做分類。
    不用 RevIN：特徵已經全域標準化，而且水準值（例如乖離大小）本身就有資訊。
    為了 CPU 跑得動：patch=10、stride=5（30 根 → 5 個 token）、d=16、1 層。"""

    def __init__(self, f, w, patch=10, stride=5, d=16, heads=4, layers=1, dropout=0.2):
        super().__init__()
        self.patch, self.stride = patch, stride
        n = (w - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.randn(1, n, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        # 每個通道先壓成 8 維，避免 F*n*d 太大的分類頭過度擬合
        self.chan = nn.Linear(n * d, 8)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(f * 8, 1))

    def forward(self, x):                              # (B,W,F)
        B, W, Fn = x.shape
        z = x.transpose(1, 2).unfold(-1, self.patch, self.stride)   # (B,F,n,patch)
        n = z.shape[2]
        z = self.embed(z.reshape(B * Fn, n, self.patch)) + self.pos[:, :n]
        z = self.norm(self.enc(z))                     # (B*F,n,d)
        z = F.gelu(self.chan(z.reshape(B, Fn, -1)))    # (B,F,8)
        return self.head(z.flatten(1)).squeeze(-1)


# --------------------------------------------------------------------------- TFT（精簡）
class GRN(nn.Module):
    """Gated Residual Network：TFT 的基本積木。"""

    def __init__(self, d_in, d, d_out=None, dropout=0.1):
        super().__init__()
        d_out = d_out or d
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d)
        self.fc2 = nn.Linear(d, d)
        self.gate = nn.Linear(d, 2 * d_out)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        h = self.drop(self.fc2(F.elu(self.fc1(x))))
        return self.norm(self.skip(x) + F.glu(self.gate(h), -1))


class TFTNet(nn.Module):
    """Lim et al. 2021 的精簡版（沒有靜態共變數與已知未來輸入，因為這裡只有歷史 K 線特徵）：
    1. 變數選擇網路（VSN）：每根 K 棒對 F 個特徵算 softmax 權重 → 可以看出模型最依賴哪些特徵
       （原版每個變數各接一個 GRN；這裡改成每個變數各自線性嵌入、加權相加後再過一個共用 GRN，
        數學上可以寫成矩陣乘法，不用建 (B,W,F,d) 的大張量，CPU 快約 10 倍）
    2. LSTM 編碼局部時序 + 閘門殘差
    3. 可解釋多頭注意力（各頭共用 value），只看過去（因果遮罩）
    4. 取最後一根 K 棒的表示做分類
    """

    def __init__(self, f, w, d=32, heads=4, dropout=0.1):
        super().__init__()
        self.f, self.d, self.heads = f, d, heads
        # 每個變數各自一個 1→d 的嵌入（向量化成一個權重張量，比 F 個 nn.Linear 快）
        self.var_w = nn.Parameter(torch.randn(f, d) * 0.1)
        self.var_b = nn.Parameter(torch.zeros(f, d))
        self.var_grn = GRN(d, d, dropout=dropout)      # 加權相加後的共用 GRN
        self.select = GRN(f, d, f, dropout=dropout)    # 產生變數選擇權重
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.lstm_gate = nn.Linear(d, 2 * d)
        self.lstm_norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d // heads)              # 共用 value → 注意力權重可解釋
        self.attn_out = nn.Linear(d // heads, d)
        self.attn_gate = nn.Linear(d, 2 * d)
        self.attn_norm = nn.LayerNorm(d)
        self.post = GRN(d, d, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))
        self.register_buffer("mask", torch.triu(torch.ones(w, w, dtype=torch.bool), 1))
        self.last_weights = None

    def forward(self, x):                              # (B,W,F)
        B, W, _ = x.shape
        wts = torch.softmax(self.select(x), -1)                        # (B,W,F)
        self.last_weights = wts.detach()
        # Σ_f w_f·(x_f·W_f + b_f) = (w⊙x)@W + w@b
        h = self.var_grn((wts * x) @ self.var_w + wts @ self.var_b)    # (B,W,d)

        o, _ = self.lstm(h)
        h = self.lstm_norm(h + F.glu(self.lstm_gate(o), -1))

        dh = self.d // self.heads
        q = self.q(h).view(B, W, self.heads, dh).transpose(1, 2)       # (B,H,W,dh)
        k = self.k(h).view(B, W, self.heads, dh).transpose(1, 2)
        a = (q @ k.transpose(-1, -2)) / dh ** 0.5
        a = torch.softmax(a.masked_fill(self.mask[:W, :W], float("-inf")), -1).mean(1)  # (B,W,W)
        att = self.attn_out(a @ self.v(h))
        h = self.attn_norm(h + F.glu(self.attn_gate(att), -1))

        return self.head(self.post(h[:, -1])).squeeze(-1)
