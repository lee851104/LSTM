# K 線特徵研究與模型驗證

用日 K（開高低收）＋成交量的特徵預測未來 N 日漲跌，比較多種模型，並用**不偷看未來**的方式量化「到底有沒有用」。

## 快速開始

```powershell
.venv\Scripts\python run.py --quick          # 5 檔、少 epoch，約 2 分鐘
.venv\Scripts\python run.py                  # 20 檔權值股，全部模型（CPU 約 30–60 分鐘）
```

結果在 `reports/<時間>/`：`report.md`（主報告）、`equity.png`、`feature_importance.png`、`summary.csv`、`yearly_*.csv`、`predictions.csv`。

常用參數：

| 參數 | 說明 |
|---|---|
| `--tickers 2330.TW,2317.TW` | 自訂股票（yfinance 代號，上櫃用 `.TWO`） |
| `--horizon 5` | 預測未來幾個交易日 |
| `--target abs / rel` | abs＝會不會漲（擇時）；rel＝會不會贏過同日其他股票（選股，去掉大盤漲跌） |
| `--models logreg,lgbm,lstm,cnn,transformer` | 要比較的模型 |
| `--seq-feats bar` | 序列模型只吃「單根 K 棒形狀＋量」，測試 LSTM 能不能自己學出型態 |
| `--window 30` | 序列模型看幾根 K 棒 |
| `--seeds 3` | 神經網路多種子平均（結果比較穩，時間 ×3） |
| `--cost 0.002925` | 單邊成本（預設＝手續費 0.1425%×2＋證交稅 0.3%，平均到單邊） |
| `--refresh` | 重新下載資料 |

## 視覺化介面（看 K 線的高維度規律）

```powershell
.venv\Scripts\python app\precompute.py          # 預先計算（127 檔約 30–60 分鐘；--quick 只用 10 檔）
.venv\Scripts\python app\attach_lstm.py         # 把 reports/us/e4_rel5_xs_nn 的 LSTM／CNN 預測接到 127 檔資料集
.venv\Scripts\streamlit run app\app.py          # 開啟 http://localhost:8501
```

| 面板 | 呈現什麼 |
|---|---|
| K 線＋量＋判讀色帶 | 每根 K 棒下方的色帶＝模型判斷相對強（綠）或弱（紅），深淺＝把握度；灰線＝未來 20 日波動放大機率 |
| 型態地圖 | 每段 K 線+量的 50 幾維特徵用 PCA+UMAP 壓成 2D；格子顏色＝該類型態之後 20 日（超額）報酬。黑線＝目前股票的軌跡（EMA 平滑），看它往綠區或紅區漂移 |
| 相似歷史型態 | 在 16 維型態空間找最像的 50 段（只找 35 天以前，不偷看未來），畫出它們之後的實際走勢與中位數 |
| 3D 因子空間 | 三個有意義的軸：趨勢（漲幅、乖離、距高低點、相對大盤）× 量能（量比、量能趨勢、OBV、MFI）× 波動（波動、ATR）。點＝歷史某天、顏色＝之後 20 日表現、白線＝目前軌跡；右側寫出現在位置、各軸移動方向與附近歷史統計。不需要模型 |
| 特徵貢獻 | 用當期 walk-forward 模型的 SHAP 拆解這次判讀：哪些 K 線/量特徵推高或拉低 |

模型都是 walk-forward 訓練，2010 年之後每個日期看到的判讀都是「只用之前資料」算出來的。

## 結構

```
kline/data.py      下載、快取（data/raw/*.csv）
kline/features.py  K 線 + 成交量特徵、標籤
kline/models.py    Logistic、LightGBM、LSTM、1D-CNN(膨脹卷積)、Transformer
kline/evaluate.py  walk-forward 切分、預測指標、回測、隨機對照檢定
run.py             串起來並產生報告
```

## 特徵（全部為無尺度，可跨股票合併訓練）

- **單根 K 棒**：報酬、跳空、實體、上/下影線、振幅、收盤位置 CLV、實體/振幅比
- **成交量**：量變化、量/5日均量、量/20日均量、量 z-score、量能趨勢(5/60)、價量相關、OBV 斜率、MFI、帶量紅黑K
- **趨勢/波動**：5/20/60 日報酬與均線乖離、波動率、ATR、RSI、離 20 日 / 250 日高低點距離
- **型態**：十字線、錘子、流星、多/空吞噬
- 表格模型另外加上前 1–3 根 K 棒的形狀與量（lag），序列模型直接看 `window` 根

## 驗證方法（為什麼可以相信這個數字）

1. **Walk-forward**：2016 年起，每次只用「之前」的資料訓練，測試接下來 2 年，再往前滾。
2. **Purge**：訓練集尾端砍掉 horizon+1 天，避免訓練標籤和測試期重疊。驗證集（early stopping 用）也取自訓練期尾端。
3. **可執行的成交假設**：第 t 天收盤後出訊號，t+1 開盤成交；每 horizon 天調倉一次，扣手續費與證交稅。
4. **指標**
   - 預測力：AUC、準確率 vs 多數類、LogLoss vs 常數、跨股 IC（含 Newey-West t 值）、個股時序 IC
   - 策略：擇時（機率>0.5 持有）、多空選股（前 20% 多/後 20% 空），含/不含成本的年化報酬、Sharpe、最大回撤
   - **隨機對照檢定**：把每檔股票的部位序列隨機循環平移 300 次（持有比例、換手率不變），模型 Sharpe 要贏過 95% 才算 p<0.05
   - 逐年表：看是不是只靠某一年賺錢
5. **基準**：買進持有（等權）。擇時策略 Sharpe 沒贏它就沒有價值。

## 判斷標準（經驗值）

- 日 K 資料的 AUC 多半 0.50–0.53。**AUC>0.52、IC>0.02、t>2、逐年多數為正、隨機對照 p<0.05、扣成本後 Sharpe 贏買進持有**，全部成立才算有可用的訊號。
- 只有其中一兩項好看，多半是過度擬合或運氣。
