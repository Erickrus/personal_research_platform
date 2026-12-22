#!/usr/bin/env python3
"""
docs_registry.py — single source of truth for every document in the platform.

Replaces three ad-hoc stores:
    abs/abs.json   (title + added, keyed by abs file)
    visits.json    (visit timestamps, keyed by paper id)
    filesystem     (pdf/*.pdf, misc/*.pdf, misc/<folder>/index.md)

Every doc is one entry keyed by a human-readable id:

    id -> {
        "kind":    "arxiv" | "pdf" | "page",
        "source":  relative file path (arxiv/pdf) or URL (page),
        "title":   display title,
        "added":   first-seen timestamp,
        "visits":  [timestamp, ...],
        # per-kind extras:
        "abstract": "abs/<id>.html"            (arxiv)
        "md":       "misc/<dir>/index.md"      (page)
        "images":   "misc/<dir>/images"        (page)
    }

Id rules (deterministic, stable):
    arxiv  -> arxiv id stripped of version suffix ("1706.03762v7.pdf" -> "1706.03762")
    pdf    -> md5(file bytes)[:10]               (stable under rename, dedupes)
    page   -> md5(source url)[:10], or md5(title) if no source url
"""

import glob
import hashlib
import json
import os
import re
import threading
import time
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS_PATH = os.path.join(ROOT, "docs.json")
ABS_REPO = os.path.join(ROOT, "abs", "abs.json")
VISITS_PATH = os.path.join(ROOT, "visits.json")
PDF_DIR = os.path.join(ROOT, "pdf")
MISC_DIR = os.path.join(ROOT, "misc")

_lock = threading.Lock()


# ── low-level storage ────────────────────────────────────────────────────

def _read_unlocked():
    if os.path.exists(DOCS_PATH):
        with open(DOCS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _write_unlocked(docs):
    tmp = DOCS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    os.replace(tmp, DOCS_PATH)


def load_docs():
    with _lock:
        return _read_unlocked()


def save_docs(docs):
    with _lock:
        _write_unlocked(docs)


# ── id helpers ───────────────────────────────────────────────────────────

def _arxiv_id(fname):
    stem = os.path.splitext(fname)[0]
    v = stem.find("v")
    if v >= 0:
        stem = stem[:v]
    return stem


def _pdf_hash_id(path):
    """id = first 10 hex chars of md5(file bytes). Stable under rename; dedupes."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


def _page_hash_id(meta, folder_name):
    """id = first 10 hex chars of md5(source url); fall back to md5(title)."""
    src = (meta.get("source") or "").strip()
    if src:
        return hashlib.md5(src.encode("utf-8")).hexdigest()[:10]
    key = (meta.get("title") or folder_name).strip().lower()
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:10]


def _page_stem(e):
    """Recover the misc/ folder stem from a page entry's md or archive path."""
    md = e.get("md") or ""
    archive = e.get("archive") or ""
    if md:
        return os.path.basename(os.path.dirname(md))
    if archive:
        return os.path.splitext(os.path.basename(archive))[0]
    return ""


# ── metadata extraction ──────────────────────────────────────────────────

def _parse_frontmatter(text):
    meta = {}
    if not text.startswith("---"):
        return meta
    end = text.find("\n---", 3)
    if end == -1:
        return meta
    for line in text[3:end].splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    return meta


def _frontmatter(md_path):
    try:
        with open(md_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except Exception:
        return {}
    return _parse_frontmatter(text)


def _zip_index_meta(zip_path):
    """Read a MarkDownload zip's index.md frontmatter without extracting."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            for name in z.namelist():
                if "__MACOSX" in name:
                    continue
                if name.endswith("index.md"):
                    return _parse_frontmatter(z.read(name).decode("utf-8", "ignore"))
    except Exception:
        pass
    return {}


def _pdf_title(path):
    try:
        import pymupdf
        doc = pymupdf.open(path)
        try:
            meta = doc.metadata or {}
            t = (meta.get("title") or "").strip()
            if t:
                return t
        finally:
            doc.close()
    except Exception:
        pass
    return ""


def _abs_title(doc_id):
    """Extract the paper title from the mirrored abstract page.

    Mirrors the legacy `_get_title_direct` behaviour: read the abs HTML and
    pull the text of the `<h1 class="title ...">` element, stripping the
    "Title:" descriptor. Falls back to "" when the page is absent/unparsable.
    """
    abs_file = os.path.join(ROOT, "abs", f"{doc_id}.html")
    if not os.path.exists(abs_file):
        return ""
    try:
        with open(abs_file, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()
    except Exception:
        return ""
    m = re.search(r'<h1\s+class="title[^"]*"[^>]*>(.*?)</h1>', html, re.S)
    if not m:
        return ""
    text = re.sub(r"<[^>]+>", "", m.group(1))
    text = re.sub(r"\s+", " ", text).replace("Title:", " ").strip()
    return text


# ── one-time migration from the old stores ───────────────────────────────

def migrate():
    """Seed docs.json from abs.json + visits.json. Only runs when absent."""
    if os.path.exists(DOCS_PATH):
        return
    docs = {}
    if os.path.exists(ABS_REPO):
        try:
            with open(ABS_REPO, "r", encoding="utf-8") as f:
                abs_data = json.load(f)
            for abs_file, val in abs_data.items():
                doc_id = os.path.splitext(os.path.basename(abs_file))[0]
                if isinstance(val, str):
                    title, added = val, None
                else:
                    title = val.get("title", "")
                    added = val.get("added")
                entry = docs.setdefault(doc_id, {})
                entry["title"] = title
                if added:
                    entry["added"] = added
        except Exception:
            pass
    if os.path.exists(VISITS_PATH):
        try:
            with open(VISITS_PATH, "r", encoding="utf-8") as f:
                visits = json.load(f)
            for doc_id, ts in visits.items():
                docs.setdefault(doc_id, {}).setdefault("visits", list(ts))
        except Exception:
            pass
    with _lock:
        _write_unlocked(docs)


# ── scan: discover new docs, refresh source paths ────────────────────────

def scan():
    """Add new docs (and refresh source paths) from pdf/ and misc/. Returns docs.

    Idempotent. Ids:
        arxiv -> arxiv id (stable across versions)
        pdf   -> md5(file bytes)[:10]
        page  -> md5(source url, or title if absent)[:10]

    Existing pdf/page entries are matched by filesystem identity (source path /
    index.md path) and re-keyed to their hash id if they still carry a legacy id."""
    with _lock:
        docs = _read_unlocked()
        changed = False

        # cleanup: drop entries whose backing file/folder has disappeared
        for doc_id in list(docs.keys()):
            e = docs.get(doc_id) or {}
            kind = e.get("kind")
            if kind == "arxiv":
                # any pdf/<id>*.pdf (version suffix optional) keeps the entry alive
                if not (glob.glob(os.path.join(PDF_DIR, doc_id + ".pdf"))
                        or glob.glob(os.path.join(PDF_DIR, doc_id + "v*.pdf"))):
                    del docs[doc_id]
                    changed = True
            elif kind == "pdf":
                src = e.get("source")
                if src and not os.path.exists(os.path.join(ROOT, src)):
                    del docs[doc_id]
                    changed = True
            elif kind == "page":
                md = e.get("md")
                archive = e.get("archive")
                md_ok = bool(md) and os.path.exists(os.path.join(ROOT, md))
                arc_ok = bool(archive) and os.path.exists(os.path.join(ROOT, archive))
                if md_ok or arc_ok:
                    continue
                stem = _page_stem(e)
                if stem:
                    if (not md_ok) and os.path.exists(os.path.join(MISC_DIR, stem + ".zip")):
                        continue
                    if (not arc_ok) and os.path.isdir(os.path.join(MISC_DIR, stem)):
                        continue
                del docs[doc_id]
                changed = True

        # reverse lookups: existing filesystem identity -> id
        pdf_by_src = {}
        page_by_md = {}
        page_by_archive = {}
        for doc_id, e in docs.items():
            if e.get("kind") == "pdf" and e.get("source"):
                pdf_by_src[e["source"]] = doc_id
            if e.get("kind") == "page":
                if e.get("md"):
                    page_by_md[e["md"]] = doc_id
                if e.get("archive"):
                    page_by_archive[e["archive"]] = doc_id

        def _entry(doc_id, kind):
            nonlocal changed
            e = docs.get(doc_id)
            if e is None:
                e = {"kind": kind, "visits": []}
                docs[doc_id] = e
                changed = True
            e["kind"] = kind
            e.setdefault("visits", [])
            e.setdefault("added", time.strftime("%Y-%m-%d %H:%M:%S"))
            return e

        def _rekey(old_id, new_id):
            """Move an entry to its derived hash id, merging if both exist."""
            nonlocal changed
            if old_id is None or old_id == new_id:
                return new_id
            src = docs.pop(old_id, None)
            if src is None:
                return new_id
            if new_id in docs:
                tgt = docs[new_id]
                tgt.setdefault("visits", [])
                tgt["visits"] = sorted(set(tgt.get("visits", [])) | set(src.get("visits", [])))
                for k in ("title", "added", "source", "md", "images", "archive", "abstract", "exported"):
                    if k in src and k not in tgt:
                        tgt[k] = src[k]
            else:
                docs[new_id] = src
            changed = True
            return new_id

        # arxiv PDFs (flat in pdf/)
        for path in sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf"))):
            doc_id = _arxiv_id(os.path.basename(path))
            e = _entry(doc_id, "arxiv")
            e["source"] = os.path.relpath(path, ROOT)
            title = _abs_title(doc_id)
            if title:
                if e.get("title") != title:
                    e["title"] = title
                    changed = True
            else:
                e.setdefault("title", doc_id)
            abs_file = os.path.join(ROOT, "abs", f"{doc_id}.html")
            if os.path.exists(abs_file):
                e["abstract"] = os.path.relpath(abs_file, ROOT)

        # misc: flat PDFs, page folders, and zipped page archives
        for path in sorted(glob.glob(os.path.join(MISC_DIR, "*"))):
            if os.path.isdir(path):
                idx = os.path.join(path, "index.md")
                if not os.path.exists(idx):
                    continue
                md_rel = os.path.relpath(idx, ROOT)
                meta = _frontmatter(idx)
                doc_id = _rekey(page_by_md.get(md_rel), _page_hash_id(meta, os.path.basename(path)))
                e = _entry(doc_id, "page")
                e["md"] = md_rel
                e.pop("archive", None)
                img = os.path.join(path, "images")
                if os.path.isdir(img):
                    e["images"] = os.path.relpath(img, ROOT)
                e["source"] = meta.get("source", "")
                e.setdefault("title", meta.get("title") or doc_id)
                if meta.get("exported"):
                    e.setdefault("exported", meta["exported"])
            elif path.lower().endswith(".zip"):
                stem = os.path.splitext(os.path.basename(path))[0]
                if os.path.isdir(os.path.join(MISC_DIR, stem)):
                    continue  # folder form present; it wins
                rel = os.path.relpath(path, ROOT)
                meta = _zip_index_meta(path)
                doc_id = _rekey(page_by_archive.get(rel), _page_hash_id(meta, stem))
                e = _entry(doc_id, "page")
                e["archive"] = rel
                e.pop("md", None)
                e.pop("images", None)
                e["source"] = meta.get("source", "")
                e.setdefault("title", meta.get("title") or doc_id)
                if meta.get("exported"):
                    e.setdefault("exported", meta["exported"])
            elif path.lower().endswith(".pdf"):
                rel = os.path.relpath(path, ROOT)
                stem = os.path.splitext(os.path.basename(path))[0]
                doc_id = _rekey(pdf_by_src.get(rel), _pdf_hash_id(path))
                e = _entry(doc_id, "pdf")
                e["source"] = rel
                e.setdefault("title", _pdf_title(path) or stem)

        if changed:
            _write_unlocked(docs)
        return docs


# ── runtime helpers ──────────────────────────────────────────────────────

def record_visit(doc_id):
    """Append a visit timestamp, return the new count."""
    with _lock:
        docs = _read_unlocked()
        entry = docs.setdefault(doc_id, {})
        entry.setdefault("visits", [])
        entry["visits"].append(time.strftime("%Y-%m-%d %H:%M:%S"))
        _write_unlocked(docs)
        return len(entry["visits"])


def get_doc(doc_id):
    return load_docs().get(doc_id)


def get_title(doc_id):
    doc = get_doc(doc_id)
    return (doc or {}).get("title", "") if doc else ""


def get_visits(doc_id):
    doc = get_doc(doc_id)
    return (doc or {}).get("visits", []) if doc else []


def ensure_initialized():
    """Idempotent startup: migrate once, then scan for new files."""
    migrate()
    return scan()


if __name__ == "__main__":
    ensure_initialized()
    docs = load_docs()
    print(f"{len(docs)} docs in {os.path.relpath(DOCS_PATH, ROOT)}")
    for doc_id, e in sorted(docs.items()):
        print(f"  [{e.get('kind','?'):5}] {doc_id:30} {e.get('title','')[:60]}")
