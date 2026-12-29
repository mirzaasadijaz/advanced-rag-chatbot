"""
Offline regression tests: no API keys, model downloads or network access.
Run from backend/:  python -m pytest
"""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import app.main as main
from app.graph import nodes
from app.ingestion import safe_fetch
from app.ingestion.web import scrape_website
from app.tools import web_search

THREAD = "thread-0001"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "add_documents", len)
    return TestClient(main.app, raise_server_exceptions=False)


def test_health_and_frontend_agree_on_field_names(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["gemini_model"]
    script = (Path(main.FRONTEND_DIR) / "app.js").read_text(encoding="utf-8")
    assert "data.gemini_model" in script and "groq" not in script.lower()


def test_reranker_import_resolves_with_the_installed_langchain():
    """The old path (langchain.retrievers) is gone, which silently disabled reranking."""
    source = Path(main.__file__).with_name("retrieval") / "reranker.py"
    line = next(x.strip() for x in source.read_text(encoding="utf-8").splitlines() if "import CrossEncoderReranker" in x)
    exec(line, {})


@pytest.mark.parametrize("payload", [
    {"message": "hi"}, {"message": "", "thread_id": THREAD}, {"message": "x" * 4001, "thread_id": THREAD}])
def test_chat_input_is_validated(client, payload):
    assert client.post("/api/chat", json=payload).status_code == 422
    assert client.get("/api/chat/stream", params=payload).status_code == 422


def test_errors_do_not_leak_details(client, monkeypatch):
    class Broken:
        def invoke(self, *a, **k):
            raise RuntimeError("secret detail")

    monkeypatch.setattr(main, "rag_graph", Broken())
    r = client.post("/api/chat", json={"message": "hi", "thread_id": THREAD})
    assert r.status_code == 500 and "secret detail" not in r.text


def test_upload_limits(client, monkeypatch):
    def send(*files):
        return client.post("/api/ingest/documents", files=[("files", f) for f in files])

    ok = send(("../notes.txt", b"Some text"))
    assert ok.json() == {"status": "ok", "chunks_added": 1, "details": None}
    assert "unsupported" in send(("run.exe", b"MZ")).json()["details"]
    monkeypatch.setattr(main.settings, "max_upload_mb", 0)
    assert "limit" in send(("big.txt", b"x")).json()["details"]
    monkeypatch.setattr(main.settings, "max_upload_files", 1)
    assert send(("a.txt", b"a"), ("b.txt", b"b")).status_code == 413


def test_failed_web_search_is_not_a_source(monkeypatch):
    class Broken:
        def invoke(self, query):
            raise RuntimeError("quota")

    monkeypatch.setattr(web_search.settings, "tavily_api_key", "x")
    monkeypatch.setattr(web_search, "_get_tool", Broken)
    assert web_search.web_search_documents("q") == []


def test_rejected_draft_is_reset_in_the_stream(client, monkeypatch):
    """Tokens of a rejected answer used to be joined to those of the next one."""
    answers = iter([AIMessage("wrong"), AIMessage("right")])
    grades = iter([{"is_grounded": False, "addresses_question": True},
                   {"is_grounded": True, "addresses_question": True}])
    from app.graph import build
    monkeypatch.setattr(build, "route_question", lambda s: {"route": "vectorstore"})
    monkeypatch.setattr(build, "retrieve", lambda s: {"documents": [Document("fact", metadata={"source": "a.md"})]})
    monkeypatch.setattr(build, "grade_documents", lambda s: {"web_search_needed": False})
    monkeypatch.setattr(build, "grade_generation", lambda s: next(grades))
    model = GenericFakeChatModel(messages=answers)
    monkeypatch.setattr(nodes, "get_llm", lambda **kw: model.with_config(tags=kw.get("tags")))
    monkeypatch.setattr(main, "rag_graph", build.build_graph())

    text = client.get("/api/chat/stream", params={"message": "q", "thread_id": THREAD}).text
    shown = ""
    for block in text.replace("\r\n", "\n").strip().split("\n\n"):
        name, data = [line.split(": ", 1)[1] for line in block.split("\n")]
        if name == "reset":
            shown = ""
        elif name == "token":
            shown += json.loads(data)["content"]
    assert shown == "right"


# --------------------------------------------------------- web page fetching


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://localhost/", "http://10.0.0.1/", "http://169.254.169.254/latest/meta-data/",
    "http://[::1]/", "http://[::ffff:127.0.0.1]/", "http://2130706433/", "file:///etc/passwd",
    "http://user:pw@8.8.8.8/", "http://8.8.8.8:6379/"])
def test_private_and_odd_urls_are_refused(client, url):
    assert client.post("/api/ingest/url", json={"url": url}).status_code == 422


class Site(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        redirect = {"/private": "http://10.0.0.5/"}.get(self.path)
        body = {"/": b"<title>Home</title><p>Hello</p><a href='/two'>2</a>", "/two": b"<p>Second</p>",
                "/big": b"x" * 2000}.get(self.path, b"")
        self.send_response(302 if redirect else 200)
        if redirect:
            self.send_header("Location", redirect)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_public_site_is_scraped_with_checked_redirects_and_size(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    port, public = server.server_port, safe_fetch.is_public_address
    monkeypatch.setattr(safe_fetch, "ALLOWED_PORTS", {80, port})
    monkeypatch.setattr(safe_fetch, "is_public_address", lambda a: a == "127.0.0.1" or public(a))
    monkeypatch.setattr(safe_fetch.socket, "getaddrinfo", lambda host, port, *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1" if host == "site.test" else host, port))])
    base = f"http://site.test:{port}"
    try:
        assert [d.metadata["title"] for d in scrape_website(base + "/", crawl=True)] == ["Home", base + "/two"]
        with pytest.raises(safe_fetch.FetchError, match="not a public website"):
            scrape_website(base + "/private")
        monkeypatch.setattr(safe_fetch, "MAX_BYTES", 1000)
        with pytest.raises(safe_fetch.FetchError, match="too large"):
            scrape_website(base + "/big")
    finally:
        server.shutdown()
        server.server_close()
