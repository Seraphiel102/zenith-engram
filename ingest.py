#!/usr/bin/env python3
"""
Generic CLI Ingestor for Zenith External-Engram.

Extracts clean, deduplicated functions, classes, C/C++ routines, TypeScript/Go/Java
symbols, shell pipelines, and Markdown sections into Postgres (`engram_library`),
with optional 768-dim embeddings from any OpenAI-compatible `/v1/embeddings` endpoint.

Usage:
  python ingest.py /path/to/repo --tag my-repo --category backend
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import psycopg

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://engram:engram@127.0.0.1:5435/engram")
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:11434/v1/embeddings")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env", "build", "dist",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "site-packages", "target",
}

CPP_FUNC_RE = re.compile(
    r"^(?:template\s*<[^>]+>\s*\n)?(?:static\s+|inline\s+|virtual\s+|constexpr\s+)*"
    r"[\w:*&<>\s]+\s+([\w:~]+)\s*\([^;{}]*\)\s*(?:const\s*)?\{",
    re.MULTILINE,
)

TS_GO_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\s+([\w$]+)|const\s+([\w$]+)\s*=\s*(?:async\s+)?\([^)]*\)\s*(?::[^=]+)?=>\s*\{|func\s+(?:\([^)]*\)\s+)?([\w]+)\s*\([^)]*\)[^{]*\{)",
    re.MULTILINE,
)


def extract_python(src: str, rel: str, tag: str, category: str) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(src)
    except Exception:
        return []
    lines = src.splitlines()
    imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    imports = sorted(set(imports))[:20]

    items = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if node.name.startswith("_") and not node.name.startswith("__"):
            continue
        start = getattr(node, "lineno", 1) - 1
        end = getattr(node, "end_lineno", start + 1)
        if not (5 <= (end - start) <= 160):
            continue
        code = "\n".join(lines[start:end]).strip()
        if not (100 <= len(code) <= 5500):
            continue
        doc = (ast.get_docstring(node) or "").strip()
        first_doc = doc.splitlines()[0][:240] if doc else f"{type(node).__name__.replace('Def', '')} `{node.name}` from `{rel}`"
        items.append({
            "problem": f"[{tag}] {first_doc}",
            "solution": code,
            "reasoning": f"Pattern `{node.name}` from `{rel}`." + (f" {doc[:300]}" if doc else ""),
            "language": "python",
            "source": f"{tag}:{rel}",
            "category": category,
            "tags": [tag, category, "python", node.name],
            "imports": imports,
        })
    return items


def extract_cpp(src: str, rel: str, tag: str, category: str) -> list[dict[str, Any]]:
    items = []
    for m in CPP_FUNC_RE.finditer(src):
        sym = m.group(1)
        start = m.start()
        depth = 0
        end = start
        for pos in range(m.end() - 1, min(len(src), m.end() + 5200)):
            if src[pos] == "{":
                depth += 1
            elif src[pos] == "}":
                depth -= 1
                if depth == 0:
                    end = pos + 1
                    break
        if end <= start:
            continue
        code = src[start:end].strip()
        n_lines = code.count("\n") + 1
        if not (6 <= n_lines <= 140) or not (140 <= len(code) <= 5000):
            continue
        items.append({
            "problem": f"[{tag}] C/C++ implementation of `{sym}` in `{rel}`",
            "solution": code,
            "reasoning": f"C/C++ routine `{sym}` extracted from `{rel}`.",
            "language": "cpp",
            "source": f"{tag}:{rel}",
            "category": category,
            "tags": [tag, category, "cpp", sym],
            "imports": [],
        })
        if len(items) >= 25:
            break
    return items


def extract_ts_go_java(src: str, rel: str, suffix: str, tag: str, category: str) -> list[dict[str, Any]]:
    lang = {".ts": "typescript", ".tsx": "tsx", ".js": "javascript", ".go": "go", ".java": "java"}.get(suffix, "text")
    items = []
    for m in TS_GO_RE.finditer(src):
        sym = m.group(1) or m.group(2) or m.group(3) or Path(rel).stem
        brace_pos = src.find("{", m.start())
        if brace_pos == -1 or brace_pos > m.end() + 120:
            continue
        depth = 0
        end = m.start()
        for pos in range(brace_pos, min(len(src), brace_pos + 5000)):
            if src[pos] == "{":
                depth += 1
            elif src[pos] == "}":
                depth -= 1
                if depth == 0:
                    end = pos + 1
                    break
        if end <= m.start():
            continue
        code = src[m.start():end].strip()
        n_lines = code.count("\n") + 1
        if not (5 <= n_lines <= 140) or not (120 <= len(code) <= 5000):
            continue
        items.append({
            "problem": f"[{tag}] {lang} implementation of `{sym}` in `{rel}`",
            "solution": code,
            "reasoning": f"{lang} symbol `{sym}` from `{rel}`.",
            "language": lang,
            "source": f"{tag}:{rel}",
            "category": category,
            "tags": [tag, category, lang, sym],
            "imports": [],
        })
        if len(items) >= 15:
            break
    return items


def extract_markdown(src: str, rel: str, tag: str, category: str) -> list[dict[str, Any]]:
    sections = re.split(r"(?m)^(#{1,3}\s+.+)$", src)
    items = []
    for i in range(1, len(sections) - 1, 2):
        heading = sections[i].lstrip("#").strip()
        body = sections[i + 1].strip()
        if not (180 <= len(body) <= 3500):
            continue
        items.append({
            "problem": f"[{tag}] Documentation: {heading} ({rel})",
            "solution": f"# {heading}\n\n{body}",
            "reasoning": f"Technical section `{heading}` from `{rel}`.",
            "language": "markdown",
            "source": f"{tag}:{rel}",
            "category": category,
            "tags": [tag, category, "markdown"],
            "imports": [],
        })
        if len(items) >= 12:
            break
    return items


def embed_batch(texts: list[str]) -> list[list[float] | None]:
    if not EMBED_URL or not texts:
        return [None] * len(texts)
    try:
        req = urllib.request.Request(
            EMBED_URL,
            data=json.dumps({"model": EMBED_MODEL, "input": [t[:2000] for t in texts]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out: list[list[float] | None] = [None] * len(texts)
        for item in data.get("data", []):
            idx = int(item.get("index", 0))
            if 0 <= idx < len(out):
                vec = item.get("embedding")
                if isinstance(vec, list) and len(vec) == 768:
                    out[idx] = vec
        return out
    except Exception:
        return [None] * len(texts)


def walk_repo(root: Path, tag: str, category: str, max_items: int) -> list[dict[str, Any]]:
    exts = {".py", ".c", ".cpp", ".h", ".ts", ".tsx", ".js", ".go", ".java", ".md", ".sh"}
    out: list[dict[str, Any]] = []
    for f in sorted(root.rglob("*")):
        if len(out) >= max_items:
            break
        if not f.is_file() or f.suffix.lower() not in exts:
            continue
        if any(part in SKIP_DIRS for part in f.parts):
            continue
        rel = str(f.relative_to(root))
        src = f.read_text(encoding="utf-8", errors="ignore")
        suf = f.suffix.lower()
        if suf == ".py":
            out.extend(extract_python(src, rel, tag, category))
        elif suf in (".c", ".cpp", ".h"):
            out.extend(extract_cpp(src, rel, tag, category))
        elif suf in (".ts", ".tsx", ".js", ".go", ".java"):
            out.extend(extract_ts_go_java(src, rel, suf, tag, category))
        elif suf == ".md":
            out.extend(extract_markdown(src, rel, tag, category))
        elif suf == ".sh" and 100 <= len(src.strip()) <= 5000:
            out.append({
                "problem": f"[{tag}] Shell workflow `{rel}`",
                "solution": src.strip(),
                "reasoning": f"Shell script `{rel}` from `{tag}`.",
                "language": "bash",
                "source": f"{tag}:{rel}",
                "category": category,
                "tags": [tag, category, "bash"],
                "imports": [],
            })
    return out[:max_items]


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest a codebase into Zenith External-Engram")
    p.add_argument("path", help="Directory path to ingest")
    p.add_argument("--tag", required=True, help="Short source tag (e.g. my-repo)")
    p.add_argument("--category", default="general", help="Category label")
    p.add_argument("--max-items", type=int, default=500)
    p.add_argument("--no-embed", action="store_true", help="Skip dense embeddings (trigram + FTS only)")
    args = p.parse_args()

    t0 = time.time()
    items = walk_repo(Path(args.path).resolve(), args.tag, args.category, args.max_items)
    print(f"Extracted {len(items)} candidate entries from {args.path}", flush=True)

    inserted = 0
    with psycopg.connect(DATABASE_URL) as conn:
        for i in range(0, len(items), 32):
            chunk = items[i : i + 32]
            vecs = [None] * len(chunk) if args.no_embed else embed_batch(
                [f"{r['problem']}\n{r['reasoning']}\n{r['solution'][:1200]}" for r in chunk]
            )
            with conn.cursor() as cur:
                for r, v in zip(chunk, vecs):
                    ch = hashlib.sha256((r["source"] + "\n" + r["solution"]).encode("utf-8", errors="ignore")).hexdigest()
                    eid = f"eng_{ch[:16]}"
                    cur.execute(
                        """
                        INSERT INTO engram_library
                          (id, problem, solution, reasoning, language, source, category, tags, imports, content_hash, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s::vector(768))
                        ON CONFLICT (content_hash) DO NOTHING
                        """,
                        (
                            eid, r["problem"], r["solution"], r["reasoning"], r["language"],
                            r["source"], r["category"], json.dumps(r["tags"]), json.dumps(r["imports"]),
                            ch, json.dumps(v) if v else None,
                        ),
                    )
                    inserted += cur.rowcount
            conn.commit()
    print(f"Done: inserted {inserted} new entries in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
