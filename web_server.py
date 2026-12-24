from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from pdf_core import PDFSession, load_upload_payload

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = BASE_DIR / "static"

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://192.168.50.3:8080/v1").rstrip("/")
LLM_MODEL = os.environ.get("LLM_MODEL", "Swift-Qwen4-35B-A3B NVFP4")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "local")

app = FastAPI(title="PDF AI Reader")
session = PDFSession()


class OpenReq(BaseModel):
    path: str


class UploadPdfReq(BaseModel):
    file_path: str | None = None
    base64: str | None = None
    filename: str | None = None


class PageReq(BaseModel):
    page: int


class RotateReq(BaseModel):
    angle: int = 90
    page: int | None = None


class OcrReq(BaseModel):
    page: int | None = None
    language: str = "chi_tra+eng"
    dpi: int = 200


class HighlightReq(BaseModel):
    page: int | None = None
    text: str
    color: str = "yellow"
    comment: str = ""


class StrikeoutReq(BaseModel):
    page: int | None = None
    text: str
    color: str = "red"
    comment: str = ""


class HighlightRegionReq(BaseModel):
    page: int | None = None
    x0: float
    y0: float
    x1: float
    y1: float
    color: str = "yellow"
    comment: str = ""


class CircleReq(BaseModel):
    page: int | None = None
    text: str = ""
    x0: float | None = None
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    color: str = "red"
    width: float = 2.0
    comment: str = ""


class MemoReq(BaseModel):
    page: int | None = None
    content: str
    anchor_text: str = ""
    x: float = 0.88
    y: float = 0.15
    color: str = "yellow"
    title: str = "AI Note"


class UpdateMemoReq(BaseModel):
    x: float | None = None
    y: float | None = None
    content: str | None = None
    color: str | None = None
    title: str | None = None


class ChatReq(BaseModel):
    message: str
    use_vision: bool = False
    history: list[dict[str, str]] = []


AI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_highlight",
            "description": "在 PDF 指定頁面依文字內容畫螢光筆重點",
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {"type": "integer", "description": "頁碼（從 1 開始）"},
                    "text": {"type": "string", "description": "必須完全符合頁面上的原文關鍵句"},
                    "color": {
                        "type": "string",
                        "enum": ["yellow", "green", "blue", "pink", "red", "orange", "purple"],
                    },
                    "comment": {"type": "string", "description": "重點說明（選填）"},
                },
                "required": ["page", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_strikeout",
            "description": "在 PDF 指定頁面依文字內容劃刪除線",
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {"type": "integer", "description": "頁碼（從 1 開始）"},
                    "text": {"type": "string", "description": "必須完全符合頁面上的原文關鍵句"},
                    "color": {
                        "type": "string",
                        "enum": ["red", "yellow", "green", "blue", "pink", "orange", "purple"],
                    },
                    "comment": {"type": "string", "description": "刪除線說明（選填）"},
                },
                "required": ["page", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_circle",
            "description": "在 PDF 指定頁面用橢圓框/紅圈圈選文字或區域（text 與 x0,y0,x1,y1 擇一）",
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {"type": "integer", "description": "頁碼（從 1 開始）"},
                    "text": {"type": "string", "description": "要圈選的頁面原文關鍵詞（選填）"},
                    "x0": {"type": "number", "description": "0~1 左上 X 相對座標（選填）"},
                    "y0": {"type": "number", "description": "0~1 左上 Y 相對座標（選填）"},
                    "x1": {"type": "number", "description": "0~1 右下 X 相對座標（選填）"},
                    "y1": {"type": "number", "description": "0~1 右下 Y 相對座標（選填）"},
                    "color": {
                        "type": "string",
                        "enum": ["red", "yellow", "green", "blue", "pink", "orange", "purple"],
                    },
                    "width": {"type": "number", "description": "線條粗細（預設 2.0）"},
                    "comment": {"type": "string", "description": "圈選說明（選填）"},
                },
                "required": ["page"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_memo",
            "description": "在 PDF 指定頁面貼上便利貼（Memo）筆記",
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {"type": "integer", "description": "頁碼（從 1 開始）"},
                    "content": {"type": "string", "description": "便利貼筆記內容"},
                    "anchor_text": {"type": "string", "description": "要貼在旁邊的原文關鍵詞（選填）"},
                    "x": {"type": "number", "description": "0~1 橫向相對座標（預設 0.88）"},
                    "y": {"type": "number", "description": "0~1 縱向相對座標（預設 0.15）"},
                    "color": {
                        "type": "string",
                        "enum": ["yellow", "green", "blue", "pink", "red", "orange", "purple"],
                    },
                },
                "required": ["page", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "goto_page",
            "description": "切換閱讀器到指定頁碼",
            "parameters": {
                "type": "object",
                "properties": {"page": {"type": "integer", "description": "頁碼（從 1 開始）"}},
                "required": ["page"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rotate_page",
            "description": "旋轉 PDF 指定頁面或全部頁面（角度須為 90 的倍數）",
            "parameters": {
                "type": "object",
                "properties": {
                    "angle": {"type": "integer", "description": "旋轉角度（例如 90、180、270、-90）"},
                    "page": {"type": "integer", "description": "頁碼（從 1 開始）；省略則旋轉全部頁面"},
                },
                "required": ["angle"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ocr_page",
            "description": "對掃描 PDF 指定頁面執行 Tesseract OCR 並寫入透明文字層，以便精準搜尋、畫重點與貼 Memo",
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {"type": "integer", "description": "頁碼（從 1 開始）；省略則為目前頁"},
                    "language": {"type": "string", "description": "OCR 語言（預設 chi_tra+eng）"},
                    "dpi": {"type": "integer", "description": "OCR 辨識解析度（預設 200）"},
                },
            },
        },
    },
]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
def api_state() -> dict[str, Any]:
    return session.get_state()


@app.post("/api/open")
def api_open(req: OpenReq) -> dict[str, Any]:
    try:
        return session.open_pdf(req.path)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/upload_pdf")
def api_upload_pdf(req: UploadPdfReq) -> dict[str, Any]:
    try:
        data, name = load_upload_payload(req.file_path, req.base64, req.filename)
        return session.upload_pdf(data, name)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    name = os.path.basename(file.filename or "uploaded.pdf")
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    dest = UPLOAD_DIR / name
    data = await file.read()
    dest.write_bytes(data)
    try:
        return session.open_pdf(str(dest))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/page")
def api_page(req: PageReq) -> dict[str, Any]:
    try:
        return session.set_page(req.page)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/rotate")
def api_rotate(req: RotateReq) -> dict[str, Any]:
    try:
        return session.rotate_page(angle=req.angle, page=req.page)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/ocr")
def api_ocr(req: OcrReq) -> dict[str, Any]:
    try:
        return session.ocr_page(page=req.page, language=req.language, dpi=req.dpi)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/page/{page}/image")
def api_page_image(page: int, dpi: int = Query(default=150, ge=72, le=300)) -> Response:
    try:
        png = session.render_page_png(page=page, dpi=dpi)
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/page/{page}/text")
def api_page_text(page: int) -> dict[str, Any]:
    try:
        return session.read_page(page=page)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/search")
def api_search(q: str = Query(..., min_length=1)) -> dict[str, Any]:
    try:
        return {"query": q, "results": session.search_text(q)}
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/highlight")
def api_highlight(req: HighlightReq) -> dict[str, Any]:
    try:
        state = session.get_state()
        target = req.page if req.page is not None else state["current_page"]
        return session.add_highlight(target, req.text, req.color, req.comment)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/strikeout")
def api_strikeout(req: StrikeoutReq) -> dict[str, Any]:
    try:
        state = session.get_state()
        target = req.page if req.page is not None else state["current_page"]
        return session.add_strikeout(target, req.text, req.color, req.comment)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/highlight_region")
def api_highlight_region(req: HighlightRegionReq) -> dict[str, Any]:
    try:
        state = session.get_state()
        target = req.page if req.page is not None else state["current_page"]
        return session.add_highlight_region(target, req.x0, req.y0, req.x1, req.y1, req.color, req.comment)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/circle")
def api_circle(req: CircleReq) -> dict[str, Any]:
    try:
        state = session.get_state()
        target = req.page if req.page is not None else state["current_page"]
        return session.add_circle(
            target,
            text=req.text,
            x0=req.x0,
            y0=req.y0,
            x1=req.x1,
            y1=req.y1,
            color=req.color,
            width=req.width,
            comment=req.comment,
        )
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/memo")
def api_memo(req: MemoReq) -> dict[str, Any]:
    try:
        state = session.get_state()
        target = req.page if req.page is not None else state["current_page"]
        return session.add_memo(target, req.content, req.anchor_text, req.x, req.y, req.color, req.title)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.patch("/api/memo/{page}/{index}")
def api_update_memo(page: int, index: int, req: UpdateMemoReq) -> dict[str, Any]:
    try:
        return session.update_memo(
            page,
            index,
            x=req.x,
            y=req.y,
            content=req.content,
            color=req.color,
            title=req.title,
        )
    except IndexError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/annotations")
def api_annotations(page: int | None = Query(default=None)) -> dict[str, Any]:
    try:
        return {"annotations": session.list_annotations(page=page)}
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/annotation/{page}/{index}")
def api_delete_annotation(page: int, index: int) -> dict[str, Any]:
    try:
        return session.delete_annotation(page, index)
    except (FileNotFoundError, ValueError, IndexError) as e:
        raise HTTPException(status_code=400, detail=str(e))


def _execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    state = session.get_state()
    default_page = state["current_page"] or 1
    if name == "add_highlight":
        return session.add_highlight(
            page=int(args.get("page", default_page)),
            text=str(args.get("text", "")),
            color=str(args.get("color", "yellow")),
            comment=str(args.get("comment", "")),
        )
    if name == "add_strikeout":
        return session.add_strikeout(
            page=int(args.get("page", default_page)),
            text=str(args.get("text", "")),
            color=str(args.get("color", "red")),
            comment=str(args.get("comment", "")),
        )
    if name == "add_circle":
        return session.add_circle(
            page=int(args.get("page", default_page)),
            text=str(args.get("text", "")),
            x0=float(args["x0"]) if args.get("x0") is not None else None,
            y0=float(args["y0"]) if args.get("y0") is not None else None,
            x1=float(args["x1"]) if args.get("x1") is not None else None,
            y1=float(args["y1"]) if args.get("y1") is not None else None,
            color=str(args.get("color", "red")),
            width=float(args.get("width", 2.0)),
            comment=str(args.get("comment", "")),
        )
    if name == "add_memo":
        return session.add_memo(
            page=int(args.get("page", default_page)),
            content=str(args.get("content", "")),
            anchor_text=str(args.get("anchor_text", "")),
            x=float(args.get("x", 0.88)),
            y=float(args.get("y", 0.15)),
            color=str(args.get("color", "yellow")),
        )
    if name == "goto_page":
        st = session.set_page(int(args.get("page", default_page)))
        return {"ok": True, "current_page": st["current_page"]}
    if name == "rotate_page":
        target_page = args.get("page")
        return session.rotate_page(
            angle=int(args.get("angle", 90)),
            page=int(target_page) if target_page is not None else None,
        )
    if name == "ocr_page":
        target_page = args.get("page")
        return session.ocr_page(
            page=int(target_page) if target_page is not None else default_page,
            language=str(args.get("language", "chi_tra+eng")),
            dpi=int(args.get("dpi", 200)),
        )
    return {"ok": False, "error": f"Unknown tool: {name}"}


@app.post("/api/ai/chat")
async def api_ai_chat(req: ChatReq) -> dict[str, Any]:
    try:
        info = session.read_page()
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    use_image = req.use_vision or info["is_scanned"]
    sys_prompt = (
        "你是一位精準的 PDF 閱讀助手，請使用繁體中文回覆。"
        f"目前開啟檔案：{info['filename']}，第 {info['page']} / {info['page_count']} 頁。"
        "當使用者要求畫重點時，請呼叫 add_highlight 工具（text 必須完全複製頁面原文）；"
        "當使用者要求貼便利貼/做筆記/Memo 時，請呼叫 add_memo 工具；"
        "當使用者要求翻頁時，請呼叫 goto_page 工具。"
    )

    page_context = f"[第 {info['page']} 頁文字內容]\n{info['text'][:12000]}"
    if info["is_scanned"]:
        page_context += "\n（偵測到本頁可能為掃描頁，文字極少，已附上頁面影像供辨識。）"

    user_content: Any
    if use_image:
        png_bytes = session.render_page_png(info["page"], dpi=130)
        b64 = base64.b64encode(png_bytes).decode("ascii")
        user_content = [
            {"type": "text", "text": f"{page_context}\n\n使用者指令：{req.message}"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
    else:
        user_content = f"{page_context}\n\n使用者指令：{req.message}"

    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    for h in req.history[-6:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user_content})

    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    actions: list[dict[str, Any]] = []
    reply = ""

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            payload: dict[str, Any] = {
                "model": LLM_MODEL,
                "messages": messages,
                "tools": AI_TOOLS,
                "tool_choice": "auto",
                "max_tokens": 2048,
            }
            resp = await client.post(f"{LLM_BASE_URL}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            reply = msg.get("content") or ""

            if tool_calls:
                messages.append(msg)
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name", "")
                    try:
                        fn_args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        fn_args = {}
                    result = _execute_tool(fn_name, fn_args)
                    actions.append({"tool": fn_name, "args": fn_args, "result": result})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", fn_name),
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                if not reply.strip():
                    follow = await client.post(
                        f"{LLM_BASE_URL}/chat/completions",
                        headers=headers,
                        json={"model": LLM_MODEL, "messages": messages, "max_tokens": 1024},
                    )
                    follow.raise_for_status()
                    reply = follow.json()["choices"][0]["message"].get("content") or "已完成標註操作。"
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"呼叫 AI 模型失敗：{e}")

    return {"reply": reply, "actions": actions, "used_vision": use_image, "state": session.get_state()}
