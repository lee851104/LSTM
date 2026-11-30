"""模型：表格型（Logistic、LightGBM）與序列型（LSTM、1D-CNN、Transformer）。

統一介面：fit(train_idx, val_idx) / predict(idx) → 上漲機率。
idx 是 panel 的整數列位置；序列模型會自動往回取 window 根 K 棒。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

TABULAR = {"logreg", "lgbm", "lgbrank"}
SEQUENCE = {"lstm", "cnn", "transformer", "dlinear", "patchtst", "tft"}


# --------------------------------------------------------------------------- 表格型
class TabularModel:
    def __init__(self, kind: str, X: np.ndarray, y: np.ndarray, seed: int = 0, pca_k: int = 0,
                 group: np.ndarray | None = None, rel: np.ndarray | None = None):
        """pca_k > 0：標準化後先用 PCA 壓成 pca_k 個主成分再訓練（只用訓練集估計 PCA）。
        kind="lgbrank"：LightGBM LambdaRank，直接學「同一天裡誰排前面」。
          group＝每列的日期代碼，rel＝同日報酬五分位（0~4，越大越好）。"""
        self.kind, self.X, self.y, self.seed, self.pca_k = kind, X, y, seed, pca_k
        self.group, self.rel = group, rel
        self.feature_importance_ = None

    def fit(self, tr, va):
        X, y = self.X, self.y
        self.mu = X[tr].mean(0)
        self.sd = X[tr].std(0) + 1e-9
        Z0 = lambda i: np.clip((X[i] - self.mu) / self.sd, -5, 5).astype(np.float32)
        if self.pca_k:
            from sklearn.decomposition import PCA
            rs = np.random.default_rng(self.seed)
            samp = rs.choice(tr, min(len(tr), 200_000), replace=False)
            self.pca = PCA(self.pca_k, random_state=self.seed).fit(Z0(samp))
            Z = lambda i: self.pca.transform(Z0(i)).astype(np.float32)
        else:
            Z = Z0
        if self.kind == "logreg":
            self.m = LogisticRegression(C=0.05, max_iter=2000)
            self.m.fit(Z(tr), y[tr])
        elif self.kind == "lgbrank":
            import lightgbm as lgb

            def by_day(idx):
                idx = idx[np.argsort(self.group[idx], kind="stable")]
                return idx, np.unique(self.group[idx], return_counts=True)[1]
            tr2, gtr = by_day(tr)
            va2, gva = by_day(va)
            self.m = lgb.LGBMRanker(
                objective="lambdarank", n_estimators=2000, learning_rate=0.02, num_leaves=15,
                min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                reg_lambda=5.0, random_state=self.seed, verbose=-1)
            self.m.fit(Z(tr2), self.rel[tr2].astype(int), group=gtr,
                       eval_set=[(Z(va2), self.rel[va2].astype(int))], eval_group=[gva],
                       eval_at=[50], callbacks=[lgb.early_stopping(100, verbose=False)])
            self.feature_importance_ = self.m.booster_.feature_importance("gain")
        else:
            import lightgbm as lgb
            self.m = lgb.LGBMClassifier(
                n_estimators=2000, learning_rate=0.02, num_leaves=15,
                min_child_samples=300, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=5.0, random_state=self.seed, verbose=-1)
            self.m.fit(Z(tr), y[tr], eval_set=[(Z(va), y[va])], eval_metric="auc",
                       callbacks=[lgb.early_stopping(100, verbose=False)])
            if not self.pca_k:
                self.feature_importance_ = self.m.booster_.feature_importance("gain")
        self._Z = Z
        return self

    def predict(self, idx):
        if self.kind == "lgbrank":
            return self.m.predict(self._Z(idx))         # 排序分數（不是機率）
        return self.m.predict_proba(self._Z(idx))[:, 1]


# --------------------------------------------------------------------------- 序列型網路
class LSTMNet(nn.Module):
    def __init__(self, f, h=64):
        super().__init__()
        self.rnn = nn.LSTM(f, h, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


class CNNNet(nn.Module):
    """膨脹卷積（類 TCN）：一次看多根 K 棒的局部型態。"""
    def __init__(self, f, h=64):
        super().__init__()
        layers, c = [], f
        for d in (1, 2, 4):
            layers += [nn.Conv1d(c, h, 3, padding=d, dilation=d), nn.BatchNorm1d(h), nn.GELU(),
                       nn.Dropout(0.1)]
            c = h
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * h, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        z = self.conv(x.transpose(1, 2))            # (B,h,W)
        z = torch.cat([z.mean(-1), z[..., -1]], -1)
        return self.head(z).squeeze(-1)


class TransformerNet(nn.Module):
    def __init__(self, f, w, h=64):
        super().__init__()
        self.inp = nn.Linear(f, h)
        self.pos = nn.Parameter(torch.zeros(1, w, h))
        layer = nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0.1, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 1))

    def forward(self, x):
        z = self.enc(self.inp(x) + self.pos[:, -x.shape[1]:])
        return self.head(z[:, -1]).squeeze(-1)


class SequenceModel:
    """X: (N,F) 已依 (ticker, date) 排序的全部列；start: 每列所屬股票的第一列位置。"""

    def __init__(self, kind, X, y, start, window=30, seed=0, epochs=20, patience=3,
                 batch=512, lr=1e-3, device="cpu"):
        self.kind, self.X, self.y, self.start = kind, X, y, start
        self.w, self.seed, self.epochs, self.patience = window, seed, epochs, patience
        self.batch, self.lr, self.device = batch, lr, device
        self.offsets = np.arange(-window + 1, 1)

    def valid(self, idx):
        """序列要有完整 window 根 K 棒且不跨股票。"""
        idx = np.asarray(idx)
        return idx[idx - self.start[idx] >= self.w - 1]

    def _batch(self, Xn, idx):
        return torch.from_numpy(Xn[idx[:, None] + self.offsets]).to(self.device)

    def _net(self, f):
        if self.kind == "lstm":
            return LSTMNet(f)
        if self.kind == "cnn":
            return CNNNet(f)
        if self.kind in ("dlinear", "patchtst", "tft"):
            from kline.models_tsf import DLinearNet, PatchTSTNet, TFTNet
            return {"dlinear": DLinearNet, "patchtst": PatchTSTNet, "tft": TFTNet}[self.kind](f, self.w)
        return TransformerNet(f, self.w)

    def fit(self, tr, va):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        tr, va = self.valid(tr), self.valid(va)
        self.mu = self.X[tr].mean(0)
        self.sd = self.X[tr].std(0) + 1e-9
        self.Xn = np.clip((self.X - self.mu) / self.sd, -5, 5).astype(np.float32)
        self.net = self._net(self.X.shape[1]).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3)
        lossf = nn.BCEWithLogitsLoss()
        yt = torch.from_numpy(self.y.astype(np.float32))
        best, best_state, bad = -np.inf, None, 0
        for ep in range(self.epochs):
            self.net.train()
            perm = rng.permutation(tr)
            for s in range(0, len(perm), self.batch):
                b = perm[s:s + self.batch]
                opt.zero_grad()
                loss = lossf(self.net(self._batch(self.Xn, b)), yt[b].to(self.device))
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            auc = roc_auc_score(self.y[va], self._predict(va))
            if auc > best + 1e-4:
                best, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.best_val_auc, self.epochs_run = best, ep + 1
        self.feature_importance_ = self._var_importance(va) if self.kind == "tft" else None
        return self

    @torch.no_grad()
    def _var_importance(self, idx, n=20_000):
        """TFT 變數選擇權重：在驗證集上平均（所有時間步），代表模型最依賴哪些特徵。"""
        self.net.eval()
        idx = np.asarray(idx)[:: max(1, len(idx) // n)]
        acc = []
        for s in range(0, len(idx), 4096):
            self.net(self._batch(self.Xn, idx[s:s + 4096]))
            acc.append(self.net.last_weights.mean((0, 1)).cpu().numpy())
        return np.mean(acc, 0)

    @torch.no_grad()
    def _predict(self, idx):
        self.net.eval()
        out = []
        for s in range(0, len(idx), 4096):
            out.append(torch.sigmoid(self.net(self._batch(self.Xn, idx[s:s + 4096]))).cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def predict(self, idx):
        idx = np.asarray(idx)
        p = np.full(len(idx), np.nan)
        ok = idx - self.start[idx] >= self.w - 1
        p[ok] = self._predict(idx[ok])
        return p
