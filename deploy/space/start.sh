#!/usr/bin/env bash
# 啟動時從私人資料集下載介面資料（需要 Space secret：HF_TOKEN；variable：HF_DATASET_REPO）
set -e
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["HF_DATASET_REPO"], repo_type="dataset",
                  local_dir=os.path.join(os.environ["STOCKS_DATA"], "app_sp500"))
print("資料下載完成")
PY
exec streamlit run app/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
