"""SciGraph v3.0 Web Server (FastAPI primary, stdlib ThreadingHTTPServer fallback).

Run anywhere:
    python scripts/web_server.py
    # or directly via uvicorn when installed:
    uvicorn scripts.web_server:app --host 0.0.0.0 --port 6006

Binds to 0.0.0.0:6006 by default (matches AutoDL custom service port).
Override via SCI_HOST / SCI_PORT environment variables.
"""

from __future__ import annotations

import json
import mimetypes
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
STATIC_DIR = BASE_DIR / "static"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmarks_v4 import get_benchmarks_payload  # noqa: E402
from paper_engine import (  # noqa: E402
    LIBRARY,
    analyze_paper,
    answer_papers_question,
    build_library_graph,
    generate_proposal_markdown,
    generate_related_work,
    generate_slides_outline,
    get_paper_sections_payload,
    handle_pdf_or_txt_upload,
    mine_research_ideas,
    search_arxiv,
)
from research_agent import (  # noqa: E402
    list_registered_tools,
    reset_research_session,
    run_research_chat,
    run_research_chat_stream,
)
from sci_agent import (  # noqa: E402
    CORPUS_STORE,
    ENGINE_CONFIG,
    extract_single_sentence,
    run_agent_query,
    test_engine_connection,
)

MAX_JSON_BODY = 28 * 1024 * 1024  # Allow base64-encoded PDFs up to ~20 MB


# ==================== Shared Route Handlers ====================

def handle_status(force_probe: bool = False) -> Dict[str, Any]:
    return {
        "engine": ENGINE_CONFIG.status_dict(force_probe=force_probe),
        "corpus": CORPUS_STORE.info(),
        "library_count": len(LIBRARY.papers),
        "server_backend": "FastAPI + Uvicorn" if HAS_FASTAPI else "Python stdlib HTTP (fallback)",
    }


def _auto_resolve_local_model_id(api_url: Optional[str], model_name: Optional[str]) -> Optional[str]:
    """Auto-discover served model ID on local llama-server / Ollama / vLLM (/v1/models) when needed."""
    u = str(api_url or "").strip()
    m = str(model_name or "").strip()
    if not u or "/chat/completions" not in u:
        return model_name
    models_url = u.split("/chat/completions")[0].rstrip("/") + "/models"
    try:
        import requests as _req

        r = _req.get(models_url, timeout=2.5)
        if r.ok:
            ids = [str(item.get("id") or "").strip() for item in (r.json().get("data") or []) if item.get("id")]
            if ids and (not m or m not in ids):
                # Prefer our trained SciGraph model if multiple models are hosted (e.g., Ollama)
                preferred = next((x for x in ids if "scigraph" in x.lower() or "qwen2.5-7b" in x.lower()), ids[0])
                return preferred
    except Exception:
        pass
    return model_name


def handle_config_update(body: Dict[str, Any]) -> Dict[str, Any]:
    mode = body.get("mode")
    api_url = body.get("api_url")
    model_name = body.get("model_name")
    if mode == "vllm":
        model_name = _auto_resolve_local_model_id(api_url, model_name)
    ok, msg = ENGINE_CONFIG.update(
        mode=mode,
        api_url=api_url,
        api_key=body.get("api_key"),
        model_name=model_name,
    )
    return {"ok": ok, "message": msg, "engine": ENGINE_CONFIG.status_dict(force_probe=True)}


def handle_test_connection(body: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(body.get("mode", ENGINE_CONFIG.mode))
    api_url = str(body.get("api_url", ENGINE_CONFIG.api_url))
    model_name = str(body.get("model_name", ENGINE_CONFIG.model_name))
    if mode == "vllm":
        model_name = str(_auto_resolve_local_model_id(api_url, model_name) or model_name)
    res = test_engine_connection(
        mode=mode,
        api_url=api_url,
        api_key=str(body.get("api_key", "")),
        model_name=model_name,
    )
    if mode == "vllm" and model_name:
        res["resolved_model"] = model_name
    return res


def handle_agent(body: Dict[str, Any]) -> Dict[str, Any]:
    return run_agent_query(
        query=str(body.get("query", "")),
        top_k=int(body.get("top_k", 5) or 5),
        corpus_key=body.get("corpus_key"),
        simulate_retry=bool(body.get("simulate_retry", False)),
    )


def handle_extract(body: Dict[str, Any]) -> Dict[str, Any]:
    return extract_single_sentence(
        sentence=str(body.get("sentence", "")),
        head=body.get("head"),
        tail=body.get("tail"),
        simulate_hallucination=bool(body.get("simulate_hallucination", False)),
    )


def handle_papers_list() -> Dict[str, Any]:
    return LIBRARY.summary_list()


def handle_papers_load_pack(body: Dict[str, Any]) -> Dict[str, Any]:
    return LIBRARY.load_pack(
        pack_id=str(body.get("pack_id", "")),
        replace=bool(body.get("replace", True)),
    )


def handle_papers_add(body: Dict[str, Any]) -> Dict[str, Any]:
    title = str(body.get("title", "")).strip()
    abstract = str(body.get("abstract", "")).strip()
    if not title and len(abstract) < 20:
        return {"ok": False, "error": "请至少填写论文标题或粘贴一段摘要内容。"}
    try:
        year = int(body.get("year") or 2026)
    except (TypeError, ValueError):
        year = 2026
    card, mode_tag = analyze_paper(
        title=title,
        abstract=abstract,
        full_text=str(body.get("full_text", "")),
        authors=str(body.get("authors", "")),
        year=year,
        venue=str(body.get("venue", "")),
        arxiv_id=str(body.get("arxiv_id", "")),
        url=str(body.get("url", "")),
        source_type=str(body.get("source_type", "paste")),
    )
    saved = LIBRARY.add_paper(card)
    safe = {k: v for k, v in saved.items() if k != "full_text"}
    safe["has_full_text"] = bool(saved.get("full_text"))
    safe["full_text_chars"] = len(saved.get("full_text", ""))
    return {"ok": True, "paper": safe, "engine_used": mode_tag}


def handle_papers_upload(body: Dict[str, Any]) -> Dict[str, Any]:
    try:
        year = int(body.get("year") or 2026)
    except (TypeError, ValueError):
        year = 2026
    return handle_pdf_or_txt_upload(
        filename=str(body.get("filename", "")),
        content_base64=str(body.get("content_base64", "")),
        title=str(body.get("title", "")),
        authors=str(body.get("authors", "")),
        year=year,
    )


def handle_papers_select(body: Dict[str, Any]) -> Dict[str, Any]:
    if body.get("all"):
        LIBRARY.select_all(bool(body.get("selected", True)))
        return {"ok": True}
    ok = LIBRARY.set_selected(str(body.get("paper_id", "")), bool(body.get("selected", True)))
    return {"ok": ok}


def handle_papers_delete(body: Dict[str, Any]) -> Dict[str, Any]:
    ok = LIBRARY.delete_paper(str(body.get("paper_id", "")))
    return {"ok": ok, **LIBRARY.summary_list()}


def handle_papers_graph(body: Dict[str, Any]) -> Dict[str, Any]:
    return build_library_graph(paper_ids=body.get("paper_ids"))


def handle_arxiv_search(body: Dict[str, Any]) -> Dict[str, Any]:
    return search_arxiv(
        query=str(body.get("query", "")),
        max_results=int(body.get("max_results", 6) or 6),
    )


def handle_qa(body: Dict[str, Any]) -> Dict[str, Any]:
    return answer_papers_question(
        question=str(body.get("question", "")),
        paper_ids=body.get("paper_ids"),
    )


def handle_review(body: Dict[str, Any]) -> Dict[str, Any]:
    return generate_related_work(
        paper_ids=body.get("paper_ids"),
        language=str(body.get("language", "zh")),
        style=str(body.get("style", "thematic")),
        topic_hint=str(body.get("topic_hint", "")),
    )


def handle_ideas(body: Dict[str, Any]) -> Dict[str, Any]:
    return mine_research_ideas(
        paper_ids=body.get("paper_ids"),
        user_focus=str(body.get("user_focus", "")),
    )


def handle_paper_sections(body: Dict[str, Any]) -> Dict[str, Any]:
    return get_paper_sections_payload(
        paper_id=str(body.get("paper_id", "")),
        query=str(body.get("query", "")),
        category=str(body.get("category", "all")),
    )


def handle_export_proposal(body: Dict[str, Any]) -> Dict[str, Any]:
    return generate_proposal_markdown(
        paper_ids=body.get("paper_ids"),
        topic_hint=str(body.get("topic_hint", "")),
        user_focus=str(body.get("user_focus", "")),
    )


def handle_export_slides(body: Dict[str, Any]) -> Dict[str, Any]:
    return generate_slides_outline(
        paper_ids=body.get("paper_ids"),
        deck_type=str(body.get("deck_type", "group_meeting")),
        topic_hint=str(body.get("topic_hint", "")),
        user_focus=str(body.get("user_focus", "")),
    )


def handle_agent_tools() -> Dict[str, Any]:
    return {"ok": True, "tools": list_registered_tools()}


def handle_agent_chat(body: Dict[str, Any]) -> Dict[str, Any]:
    enabled = body.get("enabled_tools")
    enabled_list = [str(x) for x in enabled] if isinstance(enabled, list) else None
    return run_research_chat(
        message=str(body.get("message", "")),
        session_id=body.get("session_id"),
        paper_ids=body.get("paper_ids"),
        enabled_tools=enabled_list,
        max_steps=int(body.get("max_steps", 3) or 3),
    )


def _iter_agent_sse_bytes(body: Dict[str, Any]):
    enabled = body.get("enabled_tools")
    enabled_list = [str(x) for x in enabled] if isinstance(enabled, list) else None
    try:
        for ev in run_research_chat_stream(
            message=str(body.get("message", "")),
            session_id=body.get("session_id"),
            paper_ids=body.get("paper_ids"),
            enabled_tools=enabled_list,
            max_steps=int(body.get("max_steps", 3) or 3),
        ):
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
    except Exception as exc:
        err = {"type": "error", "error": f"流式处理异常：{exc}"}
        yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")


def handle_agent_session_reset(body: Dict[str, Any]) -> Dict[str, Any]:
    return reset_research_session(str(body.get("session_id", "")))


POST_ROUTES = {
    "/api/config": handle_config_update,
    "/api/test-connection": handle_test_connection,
    "/api/agent": handle_agent,
    "/api/agent/chat": handle_agent_chat,
    "/api/agent/sessions/reset": handle_agent_session_reset,
    "/api/extract": handle_extract,
    "/api/papers/load-pack": handle_papers_load_pack,
    "/api/papers/add": handle_papers_add,
    "/api/papers/upload": handle_papers_upload,
    "/api/papers/select": handle_papers_select,
    "/api/papers/delete": handle_papers_delete,
    "/api/papers/graph": handle_papers_graph,
    "/api/papers/sections": handle_paper_sections,
    "/api/arxiv/search": handle_arxiv_search,
    "/api/qa": handle_qa,
    "/api/review": handle_review,
    "/api/ideas": handle_ideas,
    "/api/export/proposal": handle_export_proposal,
    "/api/export/slides": handle_export_slides,
}


try:
    from fastapi import Body, FastAPI
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


if HAS_FASTAPI:
    app = FastAPI(
        title="SciGraph Research Assistant",
        description="真实论文阅读、横向对比、综述写作与开题创新点挖掘助手（大小模型协同）",
        version="3.0.0",
    )

    @app.get("/api/health")
    def api_health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def api_status(probe: bool = False) -> Dict[str, Any]:
        return handle_status(force_probe=probe)

    @app.get("/api/benchmarks")
    def api_benchmarks() -> Dict[str, Any]:
        return get_benchmarks_payload()

    @app.get("/api/papers")
    def api_papers() -> Dict[str, Any]:
        return handle_papers_list()

    @app.get("/api/agent/tools")
    def api_agent_tools() -> Dict[str, Any]:
        return handle_agent_tools()

    @app.post("/api/config")
    def api_config(body: Dict[str, Any] = Body(default={})) -> JSONResponse:
        res = handle_config_update(body)
        return JSONResponse(res, status_code=200 if res["ok"] else 400)

    @app.post("/api/test-connection")
    def api_test_connection(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_test_connection(body)

    @app.post("/api/agent")
    def api_agent(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_agent(body)

    @app.post("/api/extract")
    def api_extract(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_extract(body)

    @app.post("/api/papers/load-pack")
    def api_load_pack(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_papers_load_pack(body)

    @app.post("/api/papers/add")
    def api_papers_add(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_papers_add(body)

    @app.post("/api/papers/upload")
    def api_papers_upload(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_papers_upload(body)

    @app.post("/api/papers/select")
    def api_papers_select(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_papers_select(body)

    @app.post("/api/papers/delete")
    def api_papers_delete(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_papers_delete(body)

    @app.post("/api/papers/graph")
    def api_papers_graph(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_papers_graph(body)

    @app.post("/api/arxiv/search")
    def api_arxiv_search(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_arxiv_search(body)

    @app.post("/api/qa")
    def api_qa(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_qa(body)

    @app.post("/api/review")
    def api_review(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_review(body)

    @app.post("/api/ideas")
    def api_ideas(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_ideas(body)

    @app.post("/api/agent/chat")
    def api_agent_chat(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_agent_chat(body)

    @app.post("/api/agent/chat/stream")
    def api_agent_chat_stream(body: Dict[str, Any] = Body(default={})):
        return StreamingResponse(
            _iter_agent_sse_bytes(body),
            media_type="text/event-stream; charset=utf-8",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/agent/sessions/reset")
    def api_agent_session_reset(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_agent_session_reset(body)

    @app.post("/api/papers/sections")
    def api_paper_sections(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_paper_sections(body)

    @app.post("/api/export/proposal")
    def api_export_proposal(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_export_proposal(body)

    @app.post("/api/export/slides")
    def api_export_slides(body: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return handle_export_slides(body)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")
else:
    app = None


def _run_stdlib_server(host: str, port: int) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, data: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path) -> None:
            resolved = path.resolve()
            if not str(resolved).startswith(str(STATIC_DIR.resolve())) or not resolved.is_file():
                self.send_error(404, "Not Found")
                return
            mime, _ = mimetypes.guess_type(str(resolved))
            if resolved.suffix == ".css":
                mime = "text/css; charset=utf-8"
            elif resolved.suffix == ".js":
                mime = "application/javascript; charset=utf-8"
            elif resolved.suffix == ".html":
                mime = "text/html; charset=utf-8"
            elif not mime:
                mime = "application/octet-stream"
            data = resolved.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            p = parsed.path
            qs = parse_qs(parsed.query)
            if p == "/api/health":
                self._send_json({"status": "ok"})
            elif p == "/api/status":
                probe = qs.get("probe", ["false"])[0].lower() in ("1", "true", "yes")
                self._send_json(handle_status(force_probe=probe))
            elif p == "/api/benchmarks":
                self._send_json(get_benchmarks_payload())
            elif p == "/api/papers":
                self._send_json(handle_papers_list())
            elif p == "/api/agent/tools":
                self._send_json(handle_agent_tools())
            elif p in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html")
            elif p.startswith("/static/"):
                self._send_file(STATIC_DIR / p[len("/static/") :])
            else:
                self.send_error(404, "Not Found")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            is_stream = parsed.path == "/api/agent/chat/stream"
            fn = POST_ROUTES.get(parsed.path)
            if not is_stream and fn is None:
                self._send_json({"ok": False, "error": "Unknown API endpoint"}, code=404)
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > MAX_JSON_BODY:
                self._send_json({"ok": False, "error": "上传文件过大（上限 20 MB）"}, code=413)
                return
            try:
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, code=400)
                return

            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                try:
                    for chunk in _iter_agent_sse_bytes(body):
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return

            try:
                res = fn(body)
            except Exception as exc:
                self._send_json({"ok": False, "error": f"服务端处理异常：{exc}"}, code=500)
                return
            code = 400 if (parsed.path == "/api/config" and not res.get("ok", True)) else 200
            self._send_json(res, code=code)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stdout.write(f"[SciGraph HTTP] {self.address_string()} - {format % args}\n")
            sys.stdout.flush()

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[SciGraph v3.0] Running with stdlib HTTP fallback on http://{host}:{port}")
    print(f"[SciGraph v3.0] Open locally: http://127.0.0.1:{port}")
    print("[SciGraph v3.0] Tip: pip install -r requirements.txt for FastAPI + Uvicorn + LangGraph + pypdf.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SciGraph v3.0] Shutting down...")
    finally:
        server.server_close()


def main() -> None:
    host = os.getenv("SCI_HOST", "0.0.0.0")
    port = int(os.getenv("SCI_PORT", "6006"))
    if HAS_FASTAPI:
        import uvicorn

        print(f"[SciGraph v3.0] Starting FastAPI + Uvicorn on http://{host}:{port}")
        uvicorn.run(app, host=host, port=port)
    else:
        _run_stdlib_server(host, port)


if __name__ == "__main__":
    main()
