# 102MP NGC 7000 天文影像前處理管線 (LSM / MLE / LMS)

本專案針對 Fujifilm GFX100S 102MP (`11662 × 8746` RGGB) NGC 7000 北美洲星雲原始影像，實作完整的四階段數值前處理管線：

1. **Step 1 — 校準 (Calibration & LSM Dark Scaling)** (`src/step1_calibration_lsm.py`)
2. **Step 2 — 星點對齊 (Star Registration & Robust LSM)** (`src/step2_align_lsm.py`)
3. **Step 3 — 疊圖 (Inverse-Variance MLE Stacking)** (`src/step3_stack_mle.py`)
4. **Step 4 — 去噪 (2D-LMS / 2D-NLMS / Noise-Gated 2D-NLMS)** (`src/step4_denoise_lms.py`)

詳細背景、設計與實驗結果請見：
- [專案目標.md](專案目標.md)
- [修正計劃.md](修正計劃.md)
- [結果報告.md](結果報告.md)

---

## 環境建置與套件安裝

需求：**Python 3.12+**

### 方法 A：使用 `uv`（推薦，與原開發環境一致）

```bash
uv sync
```

執行時使用：

```bash
uv run python main.py
```

### 方法 B：使用標準 `venv` + `pip`

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

# 安裝完整鎖定版本（與原環境完全一致）
pip install -r requirements.txt
```

> 若在其他作業系統或新版 Python 上遇到鎖定版本相容性問題，可直接改用 `pyproject.toml` 中的相容版本範圍安裝：
> ```bash
> pip install astropy matplotlib numba numpy opencv-python pandas photutils rawpy scipy tabulate
> ```

---

## 資料準備（大型檔案未納入 Git）

因單檔超過 GitHub 100 MB 上限，以下檔案已由 `.gitignore` 排除，跨機重現時需自行將原始資料放入對應目錄：

| 路徑 / 檔案 | 說明 | 排除原因 |
|---|---|---|
| `data/lights/*.RAF` | 16 張 Light 原始檔（~121 MB/張） | 超過 GitHub 單檔上限 |
| `data/darks/*.RAF` | 9 張 Dark 原始檔（~103 MB/張） | 超過 GitHub 單檔上限 |
| `data/flats/*.RAF` | 14 張 Flat 原始檔（~135 MB/張） | 超過 GitHub 單檔上限 |
| `data/bias/*.RAF` | 18 張 Bias 原始檔（~85 MB/張，合計 ~1.5 GB） | 原始 RAW 資料集過大 |
| `data/siril_outputs/` | （選填）Siril 對照輸出 FITS | 超過上限 / 選填 |
| `backup.zip` | 本地備份壓縮檔（~6.25 GB） | 超過上限 |
| `results/fits/*.fits` | 管線輸出 FITS 檔（~1.17 GB/張） | 可由程式重算 |
| `results/cache/*.dat`, `*.npy` | 中間快取陣列（最高 18.7 GB） | 可由程式重算 |

> 圖表 (`results/figures/*.png`)、數據表 (`results/tables/*`) 與各階段統計中繼資料 (`results/cache/step*_meta.json`) 皆已保留於 Git 中，可直接檢視完整報告。

---

## 執行方式

將 `.RAF` 原始檔案放入 `data/{lights,darks,bias,flats}/` 後執行：

```bash
# 執行完整 4 階段管線並輸出圖表與報表（已有快取的階段會自動跳過）
python main.py

# 從指定階段開始強制重算（例如從 Step 3 開始）
python main.py --force --from-step 3

# 僅重新產生報表與 Siril 對照表（使用現有 cache 中的 meta.json）
python main.py --eval-siril
```
