from __future__ import annotations

import os
from typing import Any

import httpx
from mcp.server.mcpserver import Image, MCPServer

from pdf_core import PDFSession, load_upload_payload

WEB_URL = os.environ.get("PDF_READER_URL", "http://127.0.0.1:8765").rstrip("/")
mcp = MCPServer("pdf-reader")
_local = PDFSession()


def _web_request(
    method: str, path: str, raise_for_status: bool = True, **kwargs: Any
) -> httpx.Response | None:
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.request(method, f"{WEB_URL}{path}", **kwargs)
            if raise_for_status:
                resp.raise_for_status()
            return resp
    except httpx.ConnectError:
        return None


@mcp.tool()
def pdf_open(path: str) -> dict[str, Any]:
    """開啟本機 PDF 檔案，並同步顯示於網頁閱讀器。"""
    resp = _web_request("POST", "/api/open", json={"path": path})
    if resp is not None:
        return resp.json()
    return _local.open_pdf(path)


@mcp.tool()
def pdf_upload(
    file_path: str | None = None,
    base64: str | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    """上傳 PDF 並設為目前文件：給本機絕對路徑 file_path，或給 PDF 內容的 base64（可附 filename 當顯示名），兩者並存時以 base64 優先。檔案會存到專案 uploads/ 目錄（上限 50 MB），回傳 session_id、filename、page_count 與 ok。"""
    resp = _web_request(
        "POST",
        "/api/upload_pdf",
        json={"file_path": file_path, "base64": base64, "filename": filename},
        raise_for_status=False,
    )
    if resp is not None and resp.status_code < 400:
        return resp.json()
    # A web server older than this tool answers 404; it can still be driven locally.
    if resp is not None and resp.status_code != 404:
        try:
            detail = str(resp.json().get("detail", ""))
        except Exception:
            detail = resp.text
        return {"ok": False, "error": detail or f"HTTP {resp.status_code}"}
    try:
        data, name = load_upload_payload(file_path=file_path, base64_data=base64, filename=filename)
        return _local.upload_pdf(data, name)
    except (FileNotFoundError, ValueError) as e:
        return {"ok": False, "error": str(e)}


@mcp.tool()
def pdf_get_state() -> dict[str, Any]:
    """取得目前開啟的 PDF 檔案、頁數、目前頁碼與該頁註解清單。"""
    resp = _web_request("GET", "/api/state")
    if resp is not None:
        return resp.json()
    return _local.get_state()


@mcp.tool()
def pdf_goto_page(page: int) -> dict[str, Any]:
    """將閱讀器翻到指定頁碼（從 1 開始）。"""
    resp = _web_request("POST", "/api/page", json={"page": page})
    if resp is not None:
        return resp.json()
    return _local.set_page(page)


@mcp.tool()
def pdf_read_page(page: int | None = None) -> dict[str, Any]:
    """讀取指定頁碼（預設目前頁）的文字內容與是否為掃描頁（is_scanned）。"""
    if page is None:
        st = pdf_get_state()
        page = st.get("current_page") or 1
    resp = _web_request("GET", f"/api/page/{int(page)}/text")
    if resp is not None:
        return resp.json()
    return _local.read_page(page)


@mcp.tool()
def pdf_render_page(page: int | None = None, dpi: int = 150) -> Image:
    """將指定頁面渲染為 PNG 影像，供多模態模型閱讀掃描 PDF 或圖表。"""
    if page is None:
        st = pdf_get_state()
        page = st.get("current_page") or 1
    resp = _web_request("GET", f"/api/page/{int(page)}/image", params={"dpi": dpi})
    if resp is not None:
        return Image(data=resp.content, format="png")
    return Image(data=_local.render_page_png(page=page, dpi=dpi), format="png")


@mcp.tool()
def pdf_search(query: str) -> dict[str, Any]:
    """在整份 PDF 中搜尋關鍵字並回傳命中的頁碼與片段。"""
    resp = _web_request("GET", "/api/search", params={"q": query})
    if resp is not None:
        return resp.json()
    return {"query": query, "results": _local.search_text(query)}


@mcp.tool()
def pdf_highlight(page: int, text: str, color: str = "yellow", comment: str = "") -> dict[str, Any]:
    """在指定頁面依原文關鍵句畫上真正的 PDF 螢光筆重點並寫回檔案。"""
    resp = _web_request(
        "POST",
        "/api/highlight",
        json={"page": page, "text": text, "color": color, "comment": comment},
    )
    if resp is not None:
        return resp.json()
    return _local.add_highlight(page, text, color, comment)


@mcp.tool()
def pdf_highlight_region(
    page: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "yellow",
    comment: str = "",
) -> dict[str, Any]:
    """在掃描頁或指定相對座標區域（0~1）畫上 PDF 螢光筆重點。"""
    resp = _web_request(
        "POST",
        "/api/highlight_region",
        json={
            "page": page,
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "color": color,
            "comment": comment,
        },
    )
    if resp is not None:
        return resp.json()
    return _local.add_highlight_region(page, x0, y0, x1, y1, color, comment)


@mcp.tool()
def pdf_add_memo(
    page: int,
    content: str,
    anchor_text: str = "",
    x: float = 0.88,
    y: float = 0.15,
    color: str = "yellow",
    title: str = "AI Note",
) -> dict[str, Any]:
    """在指定頁面貼上真正的 PDF 便利貼（Memo）註解，可依 anchor_text 自動定位。"""
    resp = _web_request(
        "POST",
        "/api/memo",
        json={
            "page": page,
            "content": content,
            "anchor_text": anchor_text,
            "x": x,
            "y": y,
            "color": color,
            "title": title,
        },
    )
    if resp is not None:
        return resp.json()
    return _local.add_memo(page, content, anchor_text, x, y, color, title)


@mcp.tool()
def pdf_list_annotations(page: int | None = None) -> dict[str, Any]:
    """列出指定頁面或整份 PDF 的所有螢光筆重點與 Memo 註解。"""
    params = {"page": page} if page is not None else None
    resp = _web_request("GET", "/api/annotations", params=params)
    if resp is not None:
        return resp.json()
    return {"annotations": _local.list_annotations(page=page)}


@mcp.tool()
def pdf_rotate(angle: int = 90, page: int | None = None) -> dict[str, Any]:
    """旋轉 PDF 指定頁面或全部頁面（angle 必須為 90 的倍數，例如 90、180、270、-90；page 省略則旋轉全部頁面）。"""
    resp = _web_request("POST", "/api/rotate", json={"angle": angle, "page": page})
    if resp is not None:
        return resp.json()
    return _local.rotate_page(angle=angle, page=page)


@mcp.tool()
def pdf_ocr_page(page: int | None = None, language: str = "chi_tra+eng", dpi: int = 200) -> dict[str, Any]:
    """對掃描 PDF 頁面執行 Tesseract OCR 並寫入透明文字層，讓 pdf_highlight / pdf_add_memo / pdf_search 可以精準定位文字。"""
    resp = _web_request("POST", "/api/ocr", json={"page": page, "language": language, "dpi": dpi})
    if resp is not None:
        return resp.json()
    return _local.ocr_page(page=page, language=language, dpi=dpi)


@mcp.tool()
def pdf_circle(
    page: int,
    text: str = "",
    x0: float | None = None,
    y0: float | None = None,
    x1: float | None = None,
    y1: float | None = None,
    color: str = "red",
    width: float = 2.0,
    comment: str = "",
) -> dict[str, Any]:
    """在 PDF 指定頁面用橢圓/圓框圈選文字或區域（text 與 x0,y0,x1,y1 擇一提供，座標為 0~1 相對比例）。"""
    resp = _web_request(
        "POST",
        "/api/circle",
        json={
            "page": page,
            "text": text,
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "color": color,
            "width": width,
            "comment": comment,
        },
    )
    if resp is not None:
        return resp.json()
    return _local.add_circle(
        page=page,
        text=text,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        color=color,
        width=width,
        comment=comment,
    )


@mcp.tool()
def pdf_strikeout(
    page: int,
    text: str,
    color: str = "red",
    comment: str = "",
) -> dict[str, Any]:
    """在 PDF 指定頁面依文字內容劃刪除線（支援掃描頁自動 OCR 與跨行/旋轉頁面）。"""
    resp = _web_request(
        "POST",
        "/api/strikeout",
        json={"page": page, "text": text, "color": color, "comment": comment},
    )
    if resp is not None:
        return resp.json()
    return _local.add_strikeout(page=page, text=text, color=color, comment=comment)


if __name__ == "__main__":
    mcp.run()
