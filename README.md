# PDF AI Reader

結合 Web 閱讀介面、RapidOCR 掃描檔辨識與 MCP Server 的 PDF AI 操作工具，支援讓 AI 逐頁閱讀、畫重點、劃刪除線、圈選、貼 Memo 便利貼與旋轉頁面。

## 功能特色

- **Web 閱讀器（`http://127.0.0.1:8765`）**
  - 開啟本機 PDF 或上傳 PDF、支援逐頁翻頁與縮放
  - 單頁 / 全份頁面旋轉（90° 倍數）
  - 一鍵 **OCR 補文字層**（使用 `RapidOCR`，中英混排並依框寬分區段縮放）
  - **圈選模式**：直接在頁面上拖曳繪製紅圈標註
  - 右側「筆記 / 重點」列表與可點擊展開的 Memo 便利貼圖釘
  - 右側「AI 助手」支援文字與頁面影像（Vision）並直接呼叫 PDF 標註工具
- **精準標註（支援掃描頁與旋轉頁）**
  - **螢光筆畫重點**（`add_highlight` / `add_highlight_region`）
  - **刪除線**（`add_strikeout`）
  - **圈選 / 橢圓框**（`add_circle`，支援文字定位或 `0~1` 相對座標）
  - **便利貼 Memo**（`add_memo`）
  - 自動處理旋轉頁面座標（`derotation_matrix`）、窄欄換行與 OCR 中英混排寬度
- **MCP Server（`mcp_server.py`）**
  - 提供工具：`pdf_upload`、`pdf_open`、`pdf_get_state`、`pdf_goto_page`、`pdf_read_page`、`pdf_render_page`、`pdf_search`、`pdf_highlight`、`pdf_highlight_region`、`pdf_strikeout`、`pdf_circle`、`pdf_add_memo`、`pdf_list_annotations`、`pdf_rotate`、`pdf_ocr_page`
  - 優先同步呼叫 Web 服務（畫面即時更新），離線時自動回退至本機 `PDFSession`
  - `pdf_upload` 讓 AI 直接交付 PDF（本機路徑 `file_path` 或內容 `base64`，二者並存時以 `base64` 優先），檔案落地 `uploads/`（預設上限 50 MB，见 `pdf_core.MAX_UPLOAD_BYTES`），回傳 `session_id` / `filename` / `page_count` / `ok`，之後所有工具皆可操作這份文件

## 快速開始

### 1. 安裝依賴

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 啟動 Web 服務

```bash
uvicorn web_server:app --host 127.0.0.1 --port 8765
```

可透過環境變數設定內建 AI 助手連接的 OpenAI 相容端點：

- `LLM_BASE_URL`（預設 `http://192.168.50.3:8080/v1`）
- `LLM_MODEL`（預設 `Swift-Qwen4-35B-A3B NVFP4`）
- `LLM_API_KEY`（預設 `local`）

### 3. 設定 MCP Server

在支援 MCP 的用戶端（例如 Qwen Code 的 `~/.qwen/settings.json`）加入：

```json
{
  "mcpServers": {
    "pdf-reader": {
      "command": "/path/to/pdf-ai-reader/.venv/bin/python",
      "args": ["/path/to/pdf-ai-reader/mcp_server.py"]
    }
  }
}
```

### 4. 驗證 `pdf_upload`

```bash
python verify_mcp_upload.py
```

會自建 3 頁測試 PDF，走真正的 MCP stdio 協定實測 `base64` 與 `file_path` 兩條上傳路徑、各拒絕案例，以及上傳後 `pdf_read_page` / `pdf_search` / `pdf_highlight` 可正常操作該份文件；本機模式與 Web 服務模式各跑一輪，結束自行清掉 `uploads/` 內的測試檔。
