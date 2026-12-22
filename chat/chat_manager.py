#!/usr/bin/env python3
"""
chat_manager.py — per-paper opencode chat pool + persistence.

One opencode ACP process per paper (LRU cap of 5). Each paper keeps a persistent
opencode session and a JSON history on disk. The paper PDF is exported to markdown
+ images once (via pymupdf4llm); the opencode agent reads those and calls
chat/extract_image.py for any figure it needs to understand.

Storage (all under the mirror root):
    chat/md/<id>.md               exported markdown (never auto-deleted)
    chat/images/<id>/*.png        figures extracted from the PDF
    chat/sessions/<id>.json       {"sessionId": str, "messages": [...]}  (cleared on reset)
"""

import glob
import json
import os
import shutil
import sys
import threading
import zipfile

from acp_client import ACPClient, find_free_port

CHAT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CHAT_DIR)

# docs_registry lives at the project root (one level above chat/)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
import docs_registry  # noqa: E402
MD_DIR = os.path.join(CHAT_DIR, "md")
IMAGES_DIR = os.path.join(CHAT_DIR, "images")
SESSIONS_DIR = os.path.join(CHAT_DIR, "sessions")
PDF_DIR = os.path.join(ROOT_DIR, "pdf")

OPENCODE_BIN = os.environ.get("OPENCODE_BIN", "opencode")
CHAT_MODEL = "deepseek/deepseek-v4-pro"
MAX_LIVE = 5  # LRU cap on concurrent opencode processes


def _latest_pdf(paper_id: str) -> str | None:
    matches = sorted(glob.glob(os.path.join(PDF_DIR, f"{paper_id}*.pdf")))
    return matches[-1] if matches else None


def _source_pdf(paper_id: str) -> str | None:
    """Resolve the doc's PDF path from the registry, falling back to a glob."""
    doc = docs_registry.get_doc(paper_id)
    src = (doc or {}).get("source")
    if src:
        full = os.path.join(ROOT_DIR, src)
        if full.lower().endswith(".pdf") and os.path.exists(full):
            return full
    return _latest_pdf(paper_id)


def _import_page_zip(archive: str, paper_id: str, md_path: str, img_dir: str) -> tuple[str, str]:
    """Materialize a zipped page archive into the chat tree (md + images)."""
    zip_full = os.path.join(ROOT_DIR, archive)
    md = f"# {paper_id}\n\n_No markdown found for this page._\n"
    try:
        with zipfile.ZipFile(zip_full) as z:
            names = [n for n in z.namelist() if "__MACOSX" not in n]
            idx = next((n for n in names if n.endswith("index.md")), None)
            if idx is None:
                raise FileNotFoundError
            text = z.read(idx).decode("utf-8", "ignore")
            if text.startswith("---"):
                end = text.find("\n---", 3)
                if end != -1:
                    text = text[end + 4:].lstrip("\n")
            rel = f"../images/{paper_id}/"
            text = text.replace("](images/", f"]({rel}")
            md = text
            idx_dir = idx.rsplit("/", 1)[0] + "/" if "/" in idx else ""
            img_prefix = idx_dir + "images/"
            for n in names:
                if not n.startswith(img_prefix):
                    continue
                base = n[len(img_prefix):]
                if not base or base.endswith("/"):
                    continue
                bname = os.path.basename(base)
                if bname in (".DS_Store",) or bname.startswith("._"):
                    continue
                target = os.path.join(img_dir, base)
                if "/" in base:
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                with z.open(n) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    except Exception:
        pass
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    return md_path, img_dir


def _import_page(paper_id: str, doc: dict, md_path: str, img_dir: str) -> tuple[str, str]:
    """Copy a MarkDownload-style page export into the chat tree.

    The source is either a folder (misc/<dir>/index.md with images in
    misc/<dir>/images/) or a zipped archive (misc/<dir>.zip). We strip the YAML
    frontmatter, rewrite image links from `images/...` to `../images/<id>/...`,
    and copy the images across."""
    archive = doc.get("archive")
    if archive:
        return _import_page_zip(archive, paper_id, md_path, img_dir)
    src_md = doc.get("md")
    src_md = os.path.join(ROOT_DIR, src_md) if src_md else ""
    if not src_md or not os.path.exists(src_md):
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# {paper_id}\n\n_No markdown found for this page._\n")
        return md_path, img_dir
    with open(src_md, "r", encoding="utf-8", errors="ignore") as f:
        md = f.read()
    if md.startswith("---"):
        end = md.find("\n---", 3)
        if end != -1:
            md = md[end + 4:].lstrip("\n")
    rel = f"../images/{paper_id}/"
    md = md.replace("](images/", f"]({rel}")
    src_img = doc.get("images")
    if src_img:
        src_img_full = os.path.join(ROOT_DIR, src_img)
        if os.path.isdir(src_img_full):
            for name in os.listdir(src_img_full):
                p = os.path.join(src_img_full, name)
                if os.path.isfile(p):
                    shutil.copy2(p, os.path.join(img_dir, name))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    return md_path, img_dir


def ensure_markdown(paper_id: str) -> tuple[str, str]:
    """Export the doc's source to markdown + images once. Returns (md_path, img_dir).

    Handles all three kinds via docs_registry:
        arxiv/pdf -> pymupdf4llm on the source PDF
        page      -> copy the exported markdown + images into the chat tree
    """
    md_path = os.path.join(MD_DIR, f"{paper_id}.md")
    img_dir = os.path.join(IMAGES_DIR, paper_id)
    if os.path.exists(md_path):
        return md_path, img_dir
    os.makedirs(MD_DIR, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    doc = docs_registry.get_doc(paper_id)
    kind = (doc or {}).get("kind")

    if kind == "page":
        return _import_page(paper_id, doc, md_path, img_dir)

    pdf_path = _source_pdf(paper_id)
    if not pdf_path:
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# {paper_id}\n\n_No source found for this document._\n")
        return md_path, img_dir
    import pymupdf4llm
    md = pymupdf4llm.to_markdown(
        pdf_path,
        write_images=True,
        image_path=img_dir,
        image_format="png",
        use_glyphs=True,   # keep ligatures/superscripts intact (clean math text)
    )
    # pymupdf4llm writes image links relative to the CWD (project root), e.g.
    # `chat/images/<id>/foo.png`. Rewrite them relative to the md file's own location
    # (chat/md/) as `../images/<id>/foo.png`, so links resolve both in a human markdown
    # preview and for the agent. Also handle an absolute-path form defensively.
    rel_prefix = f"../images/{paper_id}/"
    cwd_prefix = f"chat/images/{paper_id}/"
    abs_prefix = img_dir.replace("\\", "/").rstrip("/") + "/"
    md = md.replace(abs_prefix, rel_prefix).replace(cwd_prefix, rel_prefix)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    return md_path, img_dir


def _opening_prompt(paper_id: str, md_path: str, img_dir: str) -> str:
    rel_md = os.path.relpath(md_path, ROOT_DIR)
    rel_img = os.path.relpath(img_dir, ROOT_DIR)
    return (
        f"You are a research assistant helping discuss arXiv paper {paper_id}.\n"
        f"The full paper text is at `{rel_md}` — read it before answering.\n"
        f"Figures are PNGs under `{rel_img}/`. In the markdown, image links are written "
        f"relative to the md file as `../images/{paper_id}/<name>.png`; the real path "
        f"from the project root is `{rel_img}/<name>.png`.\n"
        f"You CANNOT view images directly. To understand any figure, run this from the "
        f"project root:\n"
        f'  python3.12 chat/extract_image.py {rel_img}/<name>.png "<what to extract>"\n'
        f"Craft the prompt dynamically for exactly what you need: transcribe text, "
        f"read a chart's axes/values/trend, identify the image type, or describe how "
        f"elements relate. Only extract a figure when a question actually needs it.\n\n"
        f"Code downloads: when a task needs external code (mainly a GitHub repo), clone "
        f"it into `./workspace/<org>/<repo>` under the project root, mirroring the repo "
        f"URL structure. Example: `https://github.com/huggingface/trl.git` → "
        f"`workspace/huggingface/trl` (i.e. `git clone https://github.com/huggingface/trl.git "
        f"workspace/huggingface/trl`). Never clone outside `./workspace`.\n"
        f"Answer in GitHub-flavored markdown. Be concise and precise.\n"
        f"Math: use LaTeX for ALL math — `$...$` inline, `$$...$$` block. Keep every "
        f"subscript/superscript brace-wrapped (`\\pi_{{\\theta}}`, `\\mathbb{{E}}_{{x "
        f"\\sim D}}`) so it survives even if markdown eats a bare `_`. NEVER put math "
        f"inside backticks or a code fence — a renderer can mistake a fenced block for "
        f"a diagram and that crash hides the formula.\n"
        f"Diagrams: use ```mermaid fenced blocks only for actual diagrams, never for "
        f"math or prose. You MUST validate every diagram before sending it. Pipe the "
        f"diagram body (without the ``` fences) into the checker and only include it if "
        f"it prints `OK`:\n"
        f"  printf '%s' \"$DIAGRAM\" | node chat/check_mermaid.mjs\n"
        f"It runs the real renderer in headless Chrome: exit 0 + `OK` means valid; "
        f"exit 1 + `ERR: ...` gives the exact parse error — fix it and re-check, or "
        f"drop the diagram and describe it in text. Never emit a diagram you have not "
        f"confirmed prints `OK`.\n\n"
        f"Reply with a one-line ready confirmation and wait for the user's question."
    )


class PaperChat:
    """Owns one opencode process + session + history for a single paper."""

    def __init__(self, paper_id: str):
        self.paper_id = paper_id
        self.session_path = os.path.join(SESSIONS_DIR, f"{paper_id}.json")
        self.messages: list[dict] = []
        self.session_id: str | None = None
        self._load()
        self.client: ACPClient | None = None
        self._subscribers: list = []
        self._sub_lock = threading.Lock()
        self._prompt_lock = threading.Lock()
        self.started = False

    # ── persistence ──

    def _load(self):
        if os.path.exists(self.session_path):
            try:
                with open(self.session_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.session_id = data.get("sessionId")
                self.messages = data.get("messages", [])
            except Exception:
                self.session_id, self.messages = None, []

    def _save(self):
        os.makedirs(SESSIONS_DIR, exist_ok=True)
        tmp = self.session_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"sessionId": self.session_id, "messages": self.messages},
                      f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.session_path)

    # ── live event fan-out ──

    def _broadcast(self, event: dict):
        with self._sub_lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put(event)
            except Exception:
                pass

    def subscribe(self, q):
        with self._sub_lock:
            self._subscribers.append(q)

    def unsubscribe(self, q):
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    # ── lifecycle ──

    def start(self):
        if self.started:
            return
        md_path, img_dir = ensure_markdown(self.paper_id)
        self.client = ACPClient(
            OPENCODE_BIN, ROOT_DIR, find_free_port(), emit=self._broadcast,
        )
        self.client.start()
        self.client.initialize()
        if self.session_id:
            try:
                self.client.load_session(self.session_id)
            except RuntimeError:
                self.session_id = None
        fresh = self.session_id is None
        if fresh:
            self.session_id = self.client.new_session()
        self.client.set_model(CHAT_MODEL)
        self.started = True
        if fresh:
            # Prime the fresh session with paper context (not stored, not streamed).
            self.client.set_emit(lambda ev: None)
            try:
                self.client.prompt(_opening_prompt(self.paper_id, md_path, img_dir))
            except Exception:
                pass
            finally:
                self.client.set_emit(self._broadcast)
            self._save()

    def stop(self):
        if self.client:
            try:
                self.client.stop()
            except Exception:
                pass
        self.client = None
        self.started = False

    def send(self, text: str) -> None:
        """Run one prompt turn, collecting assistant output into history. Blocks."""
        with self._prompt_lock:
            if not self.started:
                self.start()
            self.messages.append({"role": "user", "text": text})
            self._save()

            collected = {"text": [], "thought": [], "tools": []}

            def collector(ev: dict):
                self._broadcast(ev)
                t = ev.get("type")
                if t == "text":
                    collected["text"].append(ev.get("text", ""))
                elif t == "thought":
                    collected["thought"].append(ev.get("text", ""))
                elif t == "tool":
                    collected["tools"].append(ev)

            self.client.set_emit(collector)
            try:
                self.client.prompt(text)
            finally:
                self.client.set_emit(self._broadcast)

            assistant = {
                "role": "assistant",
                "text": "".join(collected["text"]),
                "thought": "".join(collected["thought"]),
                "tools": _dedupe_tools(collected["tools"]),
            }
            self.messages.append(assistant)
            self._save()
            self._broadcast({"type": "done"})

    def clear_session(self):
        """Reset the conversation: stop process, drop session + history. Keeps md/images."""
        self.stop()
        self.session_id = None
        self.messages = []
        if os.path.exists(self.session_path):
            os.remove(self.session_path)

    def delete_message(self, index: int) -> bool:
        if 0 <= index < len(self.messages):
            self.messages.pop(index)
            self._save()
            return True
        return False


def _dedupe_tools(tools: list[dict]) -> list[dict]:
    """Keep the last event per tool id (final status wins)."""
    by_id: dict[str, dict] = {}
    order: list[str] = []
    for ev in tools:
        tid = ev.get("id", "")
        if tid not in by_id:
            order.append(tid)
        by_id[tid] = ev
    return [by_id[t] for t in order]


class ChatManager:
    """One PaperChat instance per paper (shared across stream/message/history),
    with an LRU cap of MAX_LIVE on how many run a live opencode process."""

    def __init__(self):
        self._chats: "dict[str, PaperChat]" = {}  # all known instances
        self._lru: "list[str]" = []               # paper_ids with a live process, LRU first
        self._lock = threading.Lock()

    def _instance(self, paper_id: str) -> PaperChat:
        chat = self._chats.get(paper_id)
        if chat is None:
            chat = PaperChat(paper_id)
            self._chats[paper_id] = chat
        return chat

    def _mark_live(self, paper_id: str):
        """Record paper_id as most-recently-used; evict LRU process if over cap.
        Returns a chat to stop (outside the lock), or None."""
        if paper_id in self._lru:
            self._lru.remove(paper_id)
        self._lru.append(paper_id)
        if len(self._lru) > MAX_LIVE:
            old_id = self._lru.pop(0)
            return self._chats.get(old_id)
        return None

    def get_loaded(self, paper_id: str) -> PaperChat:
        """Shared instance for reading history / subscribing — no process spawn."""
        with self._lock:
            return self._instance(paper_id)

    def ensure(self, paper_id: str) -> PaperChat:
        with self._lock:
            chat = self._instance(paper_id)
            to_stop = self._mark_live(paper_id)
            if to_stop is chat:
                to_stop = None
        if to_stop is not None:
            to_stop.stop()
        if not chat.started:
            chat.start()
        return chat

    def send(self, paper_id: str, text: str) -> PaperChat:
        chat = self.ensure(paper_id)
        chat.send(text)
        return chat

    def clear_session(self, paper_id: str):
        with self._lock:
            chat = self._instance(paper_id)
            if paper_id in self._lru:
                self._lru.remove(paper_id)
        chat.clear_session()

    def live_ids(self) -> list[str]:
        with self._lock:
            return list(self._lru)

    def stop_all(self):
        with self._lock:
            chats = list(self._chats.values())
            self._lru.clear()
        for c in chats:
            c.stop()


def list_chats() -> list[dict]:
    """Papers that have a saved session file (for the history index)."""
    out = []
    if not os.path.isdir(SESSIONS_DIR):
        return out
    for name in sorted(os.listdir(SESSIONS_DIR)):
        if not name.endswith(".json"):
            continue
        paper_id = name[:-5]
        path = os.path.join(SESSIONS_DIR, name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            msgs = data.get("messages", [])
        except Exception:
            msgs = []
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0
        out.append({"paper_id": paper_id, "count": len(msgs), "mtime": mtime})
    out.sort(key=lambda c: c["mtime"], reverse=True)
    return out


