from __future__ import annotations

import base64
import binascii
import itertools
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import fitz

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

COLOR_MAP: dict[str, tuple[float, float, float]] = {
    "yellow": (1.0, 0.92, 0.23),
    "green": (0.4, 0.87, 0.45),
    "blue": (0.35, 0.72, 1.0),
    "pink": (1.0, 0.55, 0.75),
    "red": (1.0, 0.42, 0.42),
    "orange": (1.0, 0.68, 0.25),
    "purple": (0.76, 0.52, 0.98),
}

_OCR_ENGINE = None
_OCR_LOCK = threading.Lock()


def _get_rapidocr():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        with _OCR_LOCK:
            if _OCR_ENGINE is None:
                from rapidocr_onnxruntime import RapidOCR

                _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _resolve_color(color: str) -> tuple[float, float, float]:
    return COLOR_MAP.get((color or "yellow").strip().lower(), COLOR_MAP["yellow"])


def _color_name(rgb: list[float] | tuple[float, ...] | None) -> str:
    if not rgb or len(rgb) < 3:
        return "yellow"
    best_name = "yellow"
    best_dist = float("inf")
    for name, ref in COLOR_MAP.items():
        d = sum((rgb[i] - ref[i]) ** 2 for i in range(3))
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


def _mb(size: int) -> float:
    return size / (1024 * 1024)


def _sanitize_upload_name(filename: str | None) -> str:
    stem, ext = os.path.splitext(os.path.basename((filename or "").strip()) or "uploaded.pdf")
    stem = "".join(ch for ch in stem if ch not in '\\/:*?"<>|').strip() or "uploaded"
    return f"{stem}{'.pdf' if ext.lower() != '.pdf' else ext}"


def _unique_upload_path(filename: str) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stem, ext = os.path.splitext(_sanitize_upload_name(filename))
    candidate = UPLOAD_DIR / f"{stem}{ext}"
    for seq in itertools.count(1):
        if not candidate.exists():
            return candidate
        candidate = UPLOAD_DIR / f"{stem}-{seq}{ext}"


def load_upload_payload(
    file_path: str | None = None,
    base64_data: str | None = None,
    filename: str | None = None,
) -> tuple[bytes, str]:
    """Validate upload inputs and return (pdf_bytes, display_filename). base64 wins."""
    b64 = "".join((base64_data or "").split())
    if b64:
        try:
            data = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as e:
            raise ValueError(f"base64 內容無法解碼：{e}") from e
        return data, (filename or "uploaded.pdf").strip() or "uploaded.pdf"

    raw_path = (file_path or "").strip()
    if not raw_path:
        raise ValueError("請提供 file_path 或 base64 其中一種上傳來源")
    resolved = Path(raw_path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"找不到檔案：{resolved}")
    size = resolved.stat().st_size
    if size > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"檔案超過大小上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB"
            f"（實收 {_mb(size):.1f} MB）"
        )
    return resolved.read_bytes(), (filename or resolved.name).strip() or resolved.name


def ingest_upload(data: bytes, filename: str | None = None) -> Path:
    """Store validated upload bytes under uploads/ (never overwriting) and return the path."""
    if not data:
        raise ValueError("上傳內容為空（0 bytes）")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"檔案超過大小上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB"
            f"（實收 {_mb(len(data)):.1f} MB）"
        )
    if b"%PDF-" not in data[:1024]:
        raise ValueError("內容不是有效的 PDF 檔案（缺少 %PDF- 標頭）")

    dest = _unique_upload_path(filename)
    dest.write_bytes(data)
    try:
        with fitz.open(dest) as doc:
            if doc.needs_pass:
                raise ValueError("此 PDF 受密碼保護，無法上傳")
            page_count = len(doc)
            if page_count <= 0:
                raise ValueError("PDF 沒有頁面")
    except ValueError:
        dest.unlink(missing_ok=True)
        raise
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise ValueError(f"PDF 檔案損毀，無法解析：{e}") from e
    return dest


class PDFSession:
    """Thread-safe PDF state and PyMuPDF annotation manager."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.session_id: str = ""
        self.path: str | None = None
        self.page_count: int = 0
        self.current_page: int = 1
        self.revision: int = 0

    def _require_path(self) -> str:
        if not self.path:
            raise ValueError("尚未開啟任何 PDF 檔案")
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"找不到 PDF 檔案：{self.path}")
        return self.path

    def _clamp_page(self, page: int, page_count: int) -> int:
        if page_count <= 0:
            raise ValueError("PDF 沒有頁面")
        return max(1, min(int(page), page_count))

    def _atomic_save(self, doc: fitz.Document, target_path: str) -> None:
        target_dir = os.path.dirname(os.path.abspath(target_path))
        fd, tmp_path = tempfile.mkstemp(prefix=".pdf_ai_", suffix=".pdf", dir=target_dir)
        os.close(fd)
        try:
            doc.save(tmp_path, deflate=True, garbage=2)
            doc.close()
            os.replace(tmp_path, target_path)
        except Exception:
            try:
                if not doc.is_closed:
                    doc.close()
            except Exception:
                pass
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def _collect_page_annotations(self, page_obj: fitz.Page, page_num: int) -> list[dict[str, Any]]:
        rect = page_obj.rect
        w = float(rect.width) or 1.0
        h = float(rect.height) or 1.0
        # annot.rect is stored in unrotated space; the reader positions notes on the
        # rotated page image, so convert before normalizing.
        rot_mat = page_obj.rotation_matrix if page_obj.rotation % 360 else None
        items: list[dict[str, Any]] = []
        annots = page_obj.annots()
        if not annots:
            return items
        for idx, annot in enumerate(annots):
            info = annot.info or {}
            a_type = (annot.type[1] if annot.type and len(annot.type) > 1 else "Unknown")
            ar = annot.rect * rot_mat if rot_mat is not None else annot.rect
            colors = annot.colors or {}
            stroke = colors.get("stroke") or colors.get("fill")
            items.append(
                {
                    "page": page_num,
                    "index": idx,
                    "type": a_type,
                    "title": info.get("title") or "",
                    "content": info.get("content") or "",
                    "color": _color_name(stroke),
                    "x": round(max(0.0, min(1.0, ar.x0 / w)), 4),
                    "y": round(max(0.0, min(1.0, ar.y0 / h)), 4),
                    "rect": [
                        round(max(0.0, min(1.0, ar.x0 / w)), 4),
                        round(max(0.0, min(1.0, ar.y0 / h)), 4),
                        round(max(0.0, min(1.0, ar.x1 / w)), 4),
                        round(max(0.0, min(1.0, ar.y1 / h)), 4),
                    ],
                }
            )
        return items

    def open_pdf(self, path: str) -> dict[str, Any]:
        resolved = str(Path(path).expanduser().resolve())
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"找不到 PDF 檔案：{resolved}")
        with self._lock:
            with fitz.open(resolved) as doc:
                if doc.needs_pass:
                    raise ValueError("此 PDF 受密碼保護，目前無法開啟")
                count = len(doc)
            self.path = resolved
            self.page_count = count
            self.current_page = 1
            self.session_id = uuid.uuid4().hex[:12]
            self.revision += 1
            return self.get_state()

    def upload_pdf(self, data: bytes, filename: str | None = None) -> dict[str, Any]:
        """Land an uploaded PDF under uploads/ and open it as the active document."""
        dest = ingest_upload(data, filename)
        state = self.open_pdf(str(dest))
        state["ok"] = True
        state["size_bytes"] = len(data)
        return state

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            if not self.path or not os.path.isfile(self.path):
                return {
                    "session_id": self.session_id or None,
                    "path": None,
                    "filename": None,
                    "page_count": 0,
                    "current_page": 0,
                    "revision": self.revision,
                    "annotations": [],
                }
            with fitz.open(self.path) as doc:
                self.page_count = len(doc)
                self.current_page = self._clamp_page(self.current_page, self.page_count)
                page_obj = doc[self.current_page - 1]
                annots = self._collect_page_annotations(page_obj, self.current_page)
            return {
                "session_id": self.session_id or None,
                "path": self.path,
                "filename": os.path.basename(self.path),
                "page_count": self.page_count,
                "current_page": self.current_page,
                "revision": self.revision,
                "annotations": annots,
            }

    def set_page(self, page: int) -> dict[str, Any]:
        with self._lock:
            path = self._require_path()
            with fitz.open(path) as doc:
                self.page_count = len(doc)
            new_page = self._clamp_page(page, self.page_count)
            if new_page != self.current_page:
                self.current_page = new_page
                self.revision += 1
            return self.get_state()

    def read_page(self, page: int | None = None) -> dict[str, Any]:
        with self._lock:
            path = self._require_path()
            with fitz.open(path) as doc:
                self.page_count = len(doc)
                target = self._clamp_page(self.current_page if page is None else page, self.page_count)
                page_obj = doc[target - 1]
                text = page_obj.get_text("text") or ""
                annots = self._collect_page_annotations(page_obj, target)
                rect = page_obj.rect
            return {
                "path": path,
                "filename": os.path.basename(path),
                "page": target,
                "page_count": self.page_count,
                "width": round(float(rect.width), 2),
                "height": round(float(rect.height), 2),
                "text": text,
                "is_scanned": len(text.strip()) < 30,
                "annotations": annots,
            }

    def render_page_png(self, page: int | None = None, dpi: int = 150) -> bytes:
        with self._lock:
            path = self._require_path()
            safe_dpi = max(72, min(int(dpi), 300))
            with fitz.open(path) as doc:
                self.page_count = len(doc)
                target = self._clamp_page(self.current_page if page is None else page, self.page_count)
                page_obj = doc[target - 1]
                # The web UI renders its own expanded memo notes on top of the PNG, so
                # hide the native Text icons in this in-memory render only (never saved).
                for annot in page_obj.annots() or []:
                    if annot.type and len(annot.type) > 1 and annot.type[1] == "Text":
                        annot.set_flags(annot.flags | fitz.PDF_ANNOT_IS_HIDDEN)
                pix = page_obj.get_pixmap(dpi=safe_dpi, annots=True)
                return pix.tobytes("png")

    def search_text(self, query: str) -> list[dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return []
        with self._lock:
            path = self._require_path()
            results: list[dict[str, Any]] = []
            with fitz.open(path) as doc:
                for i, page_obj in enumerate(doc):
                    rects = page_obj.search_for(q)
                    if not rects:
                        continue
                    text = page_obj.get_text("text") or ""
                    low = text.lower()
                    q_low = q.lower()
                    snippets: list[str] = []
                    pos = 0
                    while len(snippets) < 3:
                        idx = low.find(q_low, pos)
                        if idx == -1:
                            break
                        start = max(0, idx - 30)
                        end = min(len(text), idx + len(q) + 30)
                        snippets.append(text[start:end].replace("\n", " ").strip())
                        pos = idx + len(q)
                    results.append({"page": i + 1, "count": len(rects), "snippets": snippets})
            return results

    @staticmethod
    def _norm_token(s: str) -> str:
        return "".join(ch for ch in s.lower() if not ch.isspace() and ch not in "-‐‑‒–—−_")

    def _find_text_quads(self, page_obj: fitz.Page, needle: str) -> list[Any]:
        quads = page_obj.search_for(needle, quads=True)
        if quads:
            return quads
        collapsed = " ".join(needle.split())
        if collapsed != needle:
            quads = page_obj.search_for(collapsed, quads=True)
            if quads:
                return quads
        # Fallback: space/hyphen-tolerant contiguous word-sequence match
        norm_needle = self._norm_token(needle)
        if not norm_needle:
            return []
        words = page_obj.get_text("words") or []
        norm_words = [(self._norm_token(str(w[4])), fitz.Rect(w[0], w[1], w[2], w[3])) for w in words]
        norm_words = [(nw, r) for nw, r in norm_words if nw]
        for i in range(len(norm_words)):
            buf = ""
            rect: fitz.Rect | None = None
            for j in range(i, min(i + 12, len(norm_words))):
                nw, wr = norm_words[j]
                buf += nw
                rect = wr if rect is None else (rect | wr)
                if norm_needle in buf:
                    return [rect] if rect is not None else []
                if len(buf) > len(norm_needle) + 16:
                    break
        # Fallback 2: column-wrapped multi-line match (e.g. narrow table cell,
        # including OCR spans where adjacent column text is glued to the prefix)
        def _match_below(start_rect: fitz.Rect, rem_norm: str, used: set[int]) -> list[fitz.Rect] | None:
            matched: list[fitz.Rect] = [start_rect]
            cur = start_rect
            rem = rem_norm
            while rem:
                x_tol = max(50.0, start_rect.width)
                y_tol = max(35.0, start_rect.height * 3.0)
                candidates = [
                    (or_, ow, idx)
                    for idx, (ow, or_) in enumerate(norm_words)
                    if idx not in used
                    and (rem.startswith(ow) or ow.startswith(rem))
                    and abs(or_.x0 - start_rect.x0) <= x_tol
                    and -4.0 <= (or_.y0 - cur.y1) <= y_tol
                ]
                if not candidates:
                    return None
                candidates.sort(key=lambda item: (item[0].y0, abs(item[0].x0 - start_rect.x0)))
                next_rect, next_word, next_idx = candidates[0]
                matched.append(next_rect)
                used.add(next_idx)
                cur = next_rect
                rem = rem[len(next_word) :] if rem.startswith(next_word) else ""
            return matched

        for start_idx, (nw, wr) in enumerate(norm_words):
            if len(nw) < 3 or not norm_needle.startswith(nw):
                continue
            res = _match_below(wr, norm_needle[len(nw) :], {start_idx})
            if res:
                return res

        # Sub-span prefix fallback: handles RapidOCR gluing adjacent column text
        # onto the end of a wrapped ID (e.g. "3140103-01-A-建築物管理系" + "001")
        for split in range(len(needle) - 1, 2, -1):
            head = needle[:split].strip()
            tail_norm = self._norm_token(needle[split:])
            head_norm = self._norm_token(head)
            if len(head_norm) < 3 or not tail_norm:
                continue
            if not any(head_norm in nw for nw, _ in norm_words):
                continue
            head_rects = page_obj.search_for(head)
            for hr in head_rects:
                # Exclude the exact word(s) containing this head rect from being re-matched
                used = {
                    idx
                    for idx, (_, wr) in enumerate(norm_words)
                    if wr.intersects(hr) and abs(wr.y0 - hr.y0) < 4.0
                }
                res = _match_below(hr, tail_norm, used)
                if res:
                    return res
        return []

    @staticmethod
    def _to_annot_quads(page_obj: fitz.Page, items: list[Any]) -> list[fitz.Quad]:
        quads: list[fitz.Quad] = []
        rot_mat = page_obj.derotation_matrix if page_obj.rotation != 0 else None
        for item in items:
            q = item.quad if isinstance(item, fitz.Rect) else item
            if rot_mat is not None:
                q = q * rot_mat
            quads.append(q)
        return quads

    def add_highlight(
        self,
        page: int,
        text: str,
        color: str = "yellow",
        comment: str = "",
    ) -> dict[str, Any]:
        needle = (text or "").strip()
        if not needle:
            raise ValueError("畫重點文字不可為空")
        with self._lock:
            path = self._require_path()
            auto_ocr = False
            doc = fitz.open(path)
            try:
                self.page_count = len(doc)
                target = self._clamp_page(page, self.page_count)
                page_obj = doc[target - 1]
                if len((page_obj.get_text("text") or "").strip()) < 30:
                    doc.close()
                    self.ocr_page(page=target)
                    auto_ocr = True
                    doc = fitz.open(path)
                    page_obj = doc[target - 1]
                quads = self._find_text_quads(page_obj, needle)
                if not quads:
                    doc.close()
                    return {
                        "ok": False,
                        "page": target,
                        "auto_ocr": auto_ocr,
                        "error": f"在第 {target} 頁找不到文字：{needle}",
                    }
                annot = page_obj.add_highlight_annot(self._to_annot_quads(page_obj, quads))
                annot.set_colors(stroke=_resolve_color(color))
                annot.set_info(title="AI", content=(comment or "").strip())
                annot.update()
                self._atomic_save(doc, path)
                self.revision += 1
                return {
                    "ok": True,
                    "page": target,
                    "text": needle,
                    "color": (color or "yellow").lower(),
                    "comment": (comment or "").strip(),
                    "matches": len(quads),
                    "auto_ocr": auto_ocr,
                    "revision": self.revision,
                }
            finally:
                if not doc.is_closed:
                    doc.close()

    def add_strikeout(
        self,
        page: int,
        text: str,
        color: str = "red",
        comment: str = "",
    ) -> dict[str, Any]:
        needle = (text or "").strip()
        if not needle:
            raise ValueError("刪除線文字不可為空")
        with self._lock:
            path = self._require_path()
            auto_ocr = False
            doc = fitz.open(path)
            try:
                self.page_count = len(doc)
                target = self._clamp_page(page, self.page_count)
                page_obj = doc[target - 1]
                if len((page_obj.get_text("text") or "").strip()) < 30:
                    doc.close()
                    self.ocr_page(page=target)
                    auto_ocr = True
                    doc = fitz.open(path)
                    page_obj = doc[target - 1]
                quads = self._find_text_quads(page_obj, needle)
                if not quads:
                    doc.close()
                    return {
                        "ok": False,
                        "page": target,
                        "auto_ocr": auto_ocr,
                        "error": f"在第 {target} 頁找不到文字：{needle}",
                    }
                annot = page_obj.add_strikeout_annot(self._to_annot_quads(page_obj, quads))
                annot.set_colors(stroke=_resolve_color(color))
                annot.set_info(title="AI", content=(comment or "").strip())
                annot.update()
                self._atomic_save(doc, path)
                self.revision += 1
                return {
                    "ok": True,
                    "page": target,
                    "text": needle,
                    "color": (color or "red").lower(),
                    "comment": (comment or "").strip(),
                    "matches": len(quads),
                    "auto_ocr": auto_ocr,
                    "revision": self.revision,
                }
            finally:
                if not doc.is_closed:
                    doc.close()

    def add_highlight_region(
        self,
        page: int,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: str = "yellow",
        comment: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            path = self._require_path()
            doc = fitz.open(path)
            try:
                self.page_count = len(doc)
                target = self._clamp_page(page, self.page_count)
                page_obj = doc[target - 1]
                pr = page_obj.rect
                rx0 = max(0.0, min(1.0, float(x0))) * pr.width
                ry0 = max(0.0, min(1.0, float(y0))) * pr.height
                rx1 = max(0.0, min(1.0, float(x1))) * pr.width
                ry1 = max(0.0, min(1.0, float(y1))) * pr.height
                rect = fitz.Rect(min(rx0, rx1), min(ry0, ry1), max(rx0, rx1), max(ry0, ry1))
                annot = page_obj.add_highlight_annot(self._to_annot_quads(page_obj, [rect]))
                annot.set_colors(stroke=_resolve_color(color))
                annot.set_info(title="AI", content=(comment or "").strip())
                annot.update()
                self._atomic_save(doc, path)
                self.revision += 1
                return {
                    "ok": True,
                    "page": target,
                    "rect": [x0, y0, x1, y1],
                    "color": (color or "yellow").lower(),
                    "comment": (comment or "").strip(),
                    "revision": self.revision,
                }
            finally:
                if not doc.is_closed:
                    doc.close()

    def add_circle(
        self,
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
        needle = (text or "").strip()
        has_coords = all(v is not None for v in (x0, y0, x1, y1))
        if not needle and not has_coords:
            raise ValueError("請提供要圈選的文字或座標範圍 (x0, y0, x1, y1)")
        with self._lock:
            path = self._require_path()
            auto_ocr = False
            doc = fitz.open(path)
            try:
                self.page_count = len(doc)
                target = self._clamp_page(page, self.page_count)
                page_obj = doc[target - 1]
                pr = page_obj.rect
                if needle:
                    if len((page_obj.get_text("text") or "").strip()) < 30:
                        doc.close()
                        self.ocr_page(page=target)
                        auto_ocr = True
                        doc = fitz.open(path)
                        page_obj = doc[target - 1]
                        pr = page_obj.rect
                    quads = self._find_text_quads(page_obj, needle)
                    if not quads:
                        doc.close()
                        return {
                            "ok": False,
                            "page": target,
                            "auto_ocr": auto_ocr,
                            "error": f"在第 {target} 頁找不到文字：{needle}",
                        }
                    merged: fitz.Rect | None = None
                    for item in quads:
                        r = item.rect if hasattr(item, "rect") else fitz.Rect(item)
                        merged = r if merged is None else (merged | r)
                    assert merged is not None
                    pad = 3.0
                    rect = fitz.Rect(
                        max(float(pr.x0), float(merged.x0) - pad),
                        max(float(pr.y0), float(merged.y0) - pad),
                        min(float(pr.x1), float(merged.x1) + pad),
                        min(float(pr.y1), float(merged.y1) + pad),
                    )
                else:
                    rx0 = max(0.0, min(1.0, float(x0))) * float(pr.width)  # type: ignore[arg-type]
                    ry0 = max(0.0, min(1.0, float(y0))) * float(pr.height)  # type: ignore[arg-type]
                    rx1 = max(0.0, min(1.0, float(x1))) * float(pr.width)  # type: ignore[arg-type]
                    ry1 = max(0.0, min(1.0, float(y1))) * float(pr.height)  # type: ignore[arg-type]
                    rect = fitz.Rect(min(rx0, rx1), min(ry0, ry1), max(rx0, rx1), max(ry0, ry1))

                annot_rect = rect * page_obj.derotation_matrix if page_obj.rotation != 0 else rect
                annot_rect.normalize()
                safe_width = max(0.5, min(10.0, float(width)))
                annot = page_obj.add_circle_annot(annot_rect)
                annot.set_colors(stroke=_resolve_color(color))
                annot.set_border(width=safe_width)
                annot.set_info(title="AI", content=(comment or "").strip())
                annot.update()
                self._atomic_save(doc, path)
                self.revision += 1
                return {
                    "ok": True,
                    "page": target,
                    "text": needle,
                    "rect": [
                        round(float(rect.x0) / float(pr.width), 4),
                        round(float(rect.y0) / float(pr.height), 4),
                        round(float(rect.x1) / float(pr.width), 4),
                        round(float(rect.y1) / float(pr.height), 4),
                    ],
                    "color": (color or "red").lower(),
                    "width": safe_width,
                    "comment": (comment or "").strip(),
                    "auto_ocr": auto_ocr,
                    "revision": self.revision,
                }
            finally:
                if not doc.is_closed:
                    doc.close()

    def add_memo(
        self,
        page: int,
        content: str,
        anchor_text: str = "",
        x: float = 0.88,
        y: float = 0.15,
        color: str = "yellow",
        title: str = "AI Note",
    ) -> dict[str, Any]:
        body = (content or "").strip()
        if not body:
            raise ValueError("Memo 內容不可為空")
        with self._lock:
            path = self._require_path()
            doc = fitz.open(path)
            try:
                self.page_count = len(doc)
                target = self._clamp_page(page, self.page_count)
                page_obj = doc[target - 1]
                anchor = (anchor_text or "").strip()
                if anchor and len((page_obj.get_text("text") or "").strip()) < 30:
                    doc.close()
                    try:
                        self.ocr_page(page=target)
                    except (ImportError, RuntimeError):
                        pass
                    doc = fitz.open(path)
                    page_obj = doc[target - 1]
                pr = page_obj.rect
                px = max(0.02, min(0.96, float(x))) * pr.width
                py = max(0.02, min(0.96, float(y))) * pr.height
                matched_anchor = False
                if anchor:
                    hits = page_obj.search_for(anchor)
                    if not hits and " " in anchor:
                        hits = page_obj.search_for(" ".join(anchor.split()))
                    if not hits:
                        quads = self._find_text_quads(page_obj, anchor)
                        if quads:
                            q = quads[0]
                            hits = [q.rect if hasattr(q, "rect") else fitz.Rect(q)]
                    if hits:
                        r = hits[0]
                        px = min(pr.width - 28.0, r.x1 + 10.0)
                        py = max(16.0, min(pr.height - 28.0, r.y0))
                        matched_anchor = True
                point = fitz.Point(px, py)
                if page_obj.rotation % 360:
                    point *= page_obj.derotation_matrix
                annot = page_obj.add_text_annot(point, body, icon="Note")
                annot.set_rect(self._memo_rect(page_obj, px, py))
                annot.set_colors(stroke=_resolve_color(color))
                annot.set_info(title=(title or "AI Note"), content=body)
                annot.update()
                self._atomic_save(doc, path)
                self.revision += 1
                return {
                    "ok": True,
                    "page": target,
                    "content": body,
                    "title": title or "AI Note",
                    "color": (color or "yellow").lower(),
                    "matched_anchor": matched_anchor,
                    "x": round(px / float(pr.width), 4),
                    "y": round(py / float(pr.height), 4),
                    "revision": self.revision,
                }
            finally:
                if not doc.is_closed:
                    doc.close()

    @staticmethod
    def _is_text_annot(annot: fitz.Annot) -> bool:
        return bool(annot.type and len(annot.type) > 1 and annot.type[1] == "Text")

    def _memo_rect(self, page_obj: fitz.Page, px: float, py: float, size: float = 20.0) -> fitz.Rect:
        """Build an annot rect whose top-left corner is (px, py) in rotated display space."""
        rect = fitz.Rect(px, py, px + size, py + size)
        if page_obj.rotation % 360:
            rect *= page_obj.derotation_matrix
            rect.normalize()
        return rect

    def update_memo(
        self,
        page: int,
        index: int,
        x: float | None = None,
        y: float | None = None,
        content: str | None = None,
        color: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            path = self._require_path()
            doc = fitz.open(path)
            try:
                self.page_count = len(doc)
                target = self._clamp_page(page, self.page_count)
                if target != int(page):
                    raise IndexError(f"找不到第 {page} 頁（本份 PDF 共 {self.page_count} 頁）")
                page_obj = doc[target - 1]
                annots = list(page_obj.annots() or [])
                if index < 0 or index >= len(annots):
                    raise IndexError(f"找不到第 {target} 頁索引 {index} 的註解")
                annot = annots[index]
                if not self._is_text_annot(annot):
                    raise IndexError(f"第 {target} 頁索引 {index} 不是 Memo（Text）註解")

                info = annot.info or {}
                new_info: dict[str, str] = {}
                if content is not None:
                    body = content.strip()
                    if not body:
                        raise ValueError("Memo 內容不可為空")
                    new_info["content"] = body
                if title is not None:
                    new_info["title"] = title.strip() or "AI Note"

                if x is not None or y is not None:
                    pr = page_obj.rect
                    cur = annot.rect * page_obj.rotation_matrix if page_obj.rotation % 360 else annot.rect
                    nx = max(0.0, min(1.0, float(cur.x0) / float(pr.width))) if x is None else max(0.0, min(1.0, float(x)))
                    ny = max(0.0, min(1.0, float(cur.y0) / float(pr.height))) if y is None else max(0.0, min(1.0, float(y)))
                    annot.set_rect(
                        self._memo_rect(page_obj, nx * float(pr.width), ny * float(pr.height))
                    )

                if new_info:
                    annot.set_info(**new_info)
                if color is not None:
                    annot.set_colors(stroke=_resolve_color(color))
                if x is None and y is None and not new_info and color is None:
                    raise ValueError("請至少提供 x、y、content、color 或 title 其中之一")

                annot.update()
                # _atomic_save() closes the document, so read the result while it is open.
                updated = self._collect_page_annotations(page_obj, target)[index]
                self._atomic_save(doc, path)
                self.revision += 1
                updated.update({"ok": True, "revision": self.revision})
                return updated
            finally:
                if not doc.is_closed:
                    doc.close()

    def list_annotations(self, page: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            path = self._require_path()
            items: list[dict[str, Any]] = []
            with fitz.open(path) as doc:
                self.page_count = len(doc)
                if page is not None:
                    target = self._clamp_page(page, self.page_count)
                    items.extend(self._collect_page_annotations(doc[target - 1], target))
                else:
                    for i, page_obj in enumerate(doc):
                        items.extend(self._collect_page_annotations(page_obj, i + 1))
            return items

    def delete_annotation(self, page: int, index: int) -> dict[str, Any]:
        with self._lock:
            path = self._require_path()
            doc = fitz.open(path)
            try:
                self.page_count = len(doc)
                target = self._clamp_page(page, self.page_count)
                page_obj = doc[target - 1]
                annots = list(page_obj.annots() or [])
                if index < 0 or index >= len(annots):
                    doc.close()
                    raise IndexError(f"找不到第 {target} 頁索引 {index} 的註解")
                page_obj.delete_annot(annots[index])
                self._atomic_save(doc, path)
                self.revision += 1
                return {"ok": True, "page": target, "deleted_index": index, "revision": self.revision}
            finally:
                if not doc.is_closed:
                    doc.close()

    def rotate_page(self, angle: int = 90, page: int | None = None) -> dict[str, Any]:
        if int(angle) % 90 != 0:
            raise ValueError("旋轉角度必須為 90 的倍數（例如 90、180、270 或 -90）")
        step = int(angle) % 360
        with self._lock:
            path = self._require_path()
            doc = fitz.open(path)
            try:
                self.page_count = len(doc)
                if page is None:
                    new_rot = None
                    for p in doc:
                        p.set_rotation((p.rotation + step) % 360)
                        new_rot = p.rotation
                    target_label: int | None = None
                else:
                    target = self._clamp_page(page, self.page_count)
                    p = doc[target - 1]
                    p.set_rotation((p.rotation + step) % 360)
                    new_rot = p.rotation
                    target_label = target
                self._atomic_save(doc, path)
                self.revision += 1
                return {
                    "ok": True,
                    "page": target_label,
                    "angle": int(angle),
                    "rotation": new_rot,
                    "revision": self.revision,
                }
            finally:
                if not doc.is_closed:
                    doc.close()

    def ocr_page(
        self,
        page: int | None = None,
        language: str = "chi_tra+eng",
        dpi: int = 200,
    ) -> dict[str, Any]:
        safe_dpi = max(100, min(int(dpi), 300))
        with self._lock:
            path = self._require_path()
            doc = fitz.open(path)
            try:
                self.page_count = len(doc)
                target = self._clamp_page(self.current_page if page is None else page, self.page_count)
                page_obj = doc[target - 1]
                pr = page_obj.rect
                pix = page_obj.get_pixmap(dpi=safe_dpi, annots=False)
                png_bytes = pix.tobytes("png")
                sx = float(pr.width) / max(1, pix.width)
                sy = float(pr.height) / max(1, pix.height)

                ocr_engine = _get_rapidocr()
                result, _ = ocr_engine(png_bytes)
                # Replace old text layer cleanly without touching the scanned image or vector lines
                page_obj.add_redact_annot(page_obj.rect)
                page_obj.apply_redactions(
                    images=fitz.PDF_REDACT_IMAGE_NONE,
                    graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                )
                words_added = 0
                texts: list[str] = []
                for item in (result or []):
                    if not item or len(item) < 2:
                        continue
                    box, raw_text = item[0], item[1]
                    text = str(raw_text or "").strip()
                    if not text:
                        continue
                    xs = [pt[0] for pt in box]
                    ys = [pt[1] for pt in box]
                    x0 = min(xs) * sx
                    x1 = max(xs) * sx
                    y0 = min(ys) * sy
                    y1 = max(ys) * sy
                    box_w = max(1.0, x1 - x0)
                    fontsize = max(4.0, (y1 - y0) * 0.85)
                    # Split contiguous ASCII ("helv", proportional halfwidth) and non-ASCII
                    # ("china-ts", fullwidth CJK) runs so mixed ID+CJK boxes align accurately.
                    runs: list[tuple[str, str, float]] = []
                    buf: list[str] = []
                    cur_ascii: bool | None = None
                    for ch in text:
                        is_asc = ch.isascii()
                        if cur_ascii is None or is_asc == cur_ascii:
                            buf.append(ch)
                            cur_ascii = is_asc
                        else:
                            seg = "".join(buf)
                            font = "helv" if cur_ascii else "china-ts"
                            runs.append((seg, font, fitz.get_text_length(seg, fontname=font, fontsize=fontsize)))
                            buf = [ch]
                            cur_ascii = is_asc
                    if buf:
                        seg = "".join(buf)
                        font = "helv" if cur_ascii else "china-ts"
                        runs.append((seg, font, fitz.get_text_length(seg, fontname=font, fontsize=fontsize)))
                    total_w = sum(w for _, _, w in runs)
                    scale_x = max(0.2, min(2.0, box_w / total_w)) if total_w > 0 else 1.0
                    cur_x = x0
                    for seg, font, seg_w in runs:
                        page_obj.insert_text(
                            fitz.Point(cur_x, y1),
                            seg,
                            fontsize=fontsize,
                            fontname=font,
                            render_mode=3,
                            morph=(fitz.Point(cur_x, y1), fitz.Matrix(scale_x, 1.0)),
                        )
                        cur_x += seg_w * scale_x
                    words_added += 1
                    texts.append(text)
                self._atomic_save(doc, path)
                self.revision += 1
                sample_text = " ".join(texts)[:300]
                return {
                    "ok": True,
                    "page": target,
                    "engine": "rapidocr",
                    "words_added": words_added,
                    "sample_text": sample_text,
                    "revision": self.revision,
                }
            finally:
                if not doc.is_closed:
                    doc.close()
