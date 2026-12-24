"""Verify the pdf_upload MCP tool over the real MCP stdio protocol.

Covers both input modes (base64 / file_path), the rejection cases, and follow-on
tools acting on the uploaded document, in local mode and in web-server mode.

Run:  <venv>/bin/python verify_mcp_upload.py
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import fitz
import httpx
from mcp import Client, StdioServerParameters

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
SAMPLE_TEXT = "UPLOAD VERIFY PAGE"
KEEP_UPLOADS = "--keep-uploads" in sys.argv

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  -> ' + detail) if detail else ''}")


def make_sample_pdf(target: Path, pages: int = 3) -> bytes:
    doc = fitz.open()
    for i in range(1, pages + 1):
        page = doc.new_page()
        page.insert_text((72, 72), f"{SAMPLE_TEXT} {i} procurement contract sample")
    data = doc.tobytes()
    doc.close()
    target.write_bytes(data)
    return data


class MCP:
    """Thin wrapper around one MCP stdio session."""

    def __init__(self, url: str) -> None:
        env = dict(os.environ)
        env["PDF_READER_URL"] = url
        self.params = StdioServerParameters(
            command=sys.executable,
            args=[str(BASE_DIR / "mcp_server.py")],
            cwd=str(BASE_DIR),
            env=env,
        )
        self.client: Client[Any] | None = None

    async def __aenter__(self) -> "MCP":
        self.client = await Client(self.params).__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.client.__aexit__(*exc)

    async def call(self, tool: str, **args: Any) -> dict[str, Any]:
        res = await self.client.call_tool(tool, args)  # type: ignore[union-attr]
        return dict(res.structured_content or {})


async def tool_names(mcp: MCP) -> list[str]:
    res = await mcp.client.list_tools()  # type: ignore[union-attr]
    return [t.name for t in res.tools]


def uploads_snapshot() -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(UPLOAD_DIR.glob("*")) if p.is_file()}


async def run_local(sample: bytes) -> None:
    print("\n== local mode (PDF_READER_URL points at a dead port) ==")
    async with MCP("http://127.0.0.1:1") as mcp:
        names = await tool_names(mcp)
        check("pdf_upload registered", "pdf_upload" in names, f"{len(names)} tools")

        first = await mcp.call("pdf_upload", base64=base64.b64encode(sample).decode(), filename="verify-sample.pdf")
        check(
            "base64 upload",
            first.get("ok") is True and first.get("page_count") == 3 and bool(first.get("session_id")),
            json.dumps({k: first.get(k) for k in ("ok", "session_id", "filename", "page_count")}, ensure_ascii=False),
        )

        state = await mcp.call("pdf_read_page", page=1)
        check("read_page on uploaded file", SAMPLE_TEXT in state.get("text", ""), state.get("filename", ""))

        found = await mcp.call("pdf_search", query=SAMPLE_TEXT)
        check("search on uploaded file", len(found.get("results", [])) == 3, f"{len(found.get('results', []))} hits")

        marked = await mcp.call("pdf_highlight", page=1, text=f"{SAMPLE_TEXT} 1")
        check("highlight on uploaded file", marked.get("ok") is True, f"matches={marked.get('matches')}")

        tmp_dir = BASE_DIR / "uploads" / "_verify_src"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        src = tmp_dir / "from_path.pdf"
        make_sample_pdf(src)
        second = await mcp.call("pdf_upload", file_path=str(src), filename="verify-sample.pdf")
        check(
            "file_path upload reuses base name without overwriting",
            second.get("ok") is True
            and second.get("filename") == "verify-sample-1.pdf"
            and second.get("session_id") != first.get("session_id"),
            json.dumps({k: second.get(k) for k in ("ok", "filename", "page_count")}, ensure_ascii=False),
        )

        for name, args, want in (
            ("missing both inputs", {}, "file_path"),
            ("nonexistent path", {"file_path": "/tmp/definitely-missing-9d3.pdf"}, "找不到檔案"),
        ):
            res = await mcp.call("pdf_upload", **args)
            check(name, res.get("ok") is False and want in res.get("error", ""), res.get("error", ""))

        bad_dir = BASE_DIR / "uploads" / "_verify_bad"
        bad_dir.mkdir(parents=True, exist_ok=True)
        (bad_dir / "not_pdf.pdf").write_bytes(b"this is plain text, not a PDF")
        (bad_dir / "empty.pdf").write_bytes(b"")
        (bad_dir / "corrupt.pdf").write_bytes(b"%PDF-1.7\n" + b"\x00garbage" * 64)
        huge = bad_dir / "huge.pdf"
        huge.write_bytes(b"%PDF-1.7\n" + b"x" * (51 * 1024 * 1024))
        for fname, want in (
            ("not_pdf.pdf", "不是有效的 PDF"),
            ("empty.pdf", "為空"),
            ("corrupt.pdf", "損毀"),
            ("huge.pdf", "超過大小上限"),
        ):
            res = await mcp.call("pdf_upload", file_path=str(bad_dir / fname))
            check(f"reject {fname}", res.get("ok") is False and want in res.get("error", ""), res.get("error", ""))
        huge.unlink(missing_ok=True)


async def run_web(sample: bytes) -> None:
    print("\n== web-server mode ==")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "web_server:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(BASE_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            try:
                httpx.get(f"{url}/api/state", timeout=1.0).raise_for_status()
                break
            except Exception:
                time.sleep(0.5)
        else:
            check("web server started", False, f"no response on {url}")
            return
        check("web server started", True, url)

        async with MCP(url) as mcp:
            res = await mcp.call("pdf_upload", base64=base64.b64encode(sample).decode(), filename="web-sample.pdf")
            check(
                "web: base64 upload",
                res.get("ok") is True and res.get("page_count") == 3,
                json.dumps({k: res.get(k) for k in ("ok", "filename", "page_count")}, ensure_ascii=False),
            )
            state = await mcp.call("pdf_get_state")
            check(
                "web: state follows upload",
                state.get("filename") == "web-sample.pdf" and state.get("page_count") == 3,
                json.dumps({k: state.get(k) for k in ("filename", "page_count", "session_id")}, ensure_ascii=False),
            )
            res = await mcp.call("pdf_upload")
            check("web: missing both inputs", res.get("ok") is False and "file_path" in res.get("error", ""), res.get("error", ""))
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def main() -> int:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    before = uploads_snapshot()
    tmp_dir = BASE_DIR / "uploads" / "_verify_src"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sample = make_sample_pdf(tmp_dir / "sample.pdf")

    asyncio.run(run_local(sample))
    asyncio.run(run_web(sample))

    if not KEEP_UPLOADS:
        for path in sorted(UPLOAD_DIR.rglob("*")):
            if path.is_file() and "_verify" in str(path):
                path.unlink()
        for path in sorted(UPLOAD_DIR.iterdir(), reverse=True):
            if path.is_dir() and "_verify" in path.name:
                path.rmdir()
        for name in ("verify-sample.pdf", "verify-sample-1.pdf", "web-sample.pdf"):
            (UPLOAD_DIR / name).unlink(missing_ok=True)

    print(f"\nuploads/ after cleanup: {sorted(uploads_snapshot())} (before: {sorted(before)})")
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())