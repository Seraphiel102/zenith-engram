from ingest import extract_cpp, extract_markdown, extract_python, extract_ts_go_java
from server import format_engram_context


def test_extract_python():
    src = '''
import math

def compute_rrf(ranks: list[int], k: int = 60) -> float:
    """Compute Reciprocal Rank Fusion score across multiple rank lists."""
    total = 0.0
    for r in ranks:
        if r > 0:
            total += 1.0 / (k + r)
    return total
'''
    items = extract_python(src, "rrf.py", "demo", "search")
    assert len(items) == 1
    assert "compute_rrf" in items[0]["tags"]
    assert "Reciprocal Rank Fusion" in items[0]["problem"]


def test_extract_cpp():
    src = """
static int compute_ngram_hash(int a, int b, int mod) {
    long long h = (long long)a * 1315423911LL ^ (long long)b;
    if (h < 0) {
        h = -h;
    }
    return (int)(h % mod);
}
"""
    items = extract_cpp(src, "engram.cpp", "demo", "kernels")
    assert len(items) == 1
    assert "compute_ngram_hash" in items[0]["problem"]


def test_extract_ts():
    src = """
export async function fetchEngram(query: string, topK: number = 5) {
    const resp = await fetch("/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: topK }),
    });
    return resp.json();
}
"""
    items = extract_ts_go_java(src, "client.ts", ".ts", "demo", "frontend")
    assert len(items) == 1
    assert "fetchEngram" in items[0]["tags"]


def test_extract_markdown():
    src = "# Architecture\n\n" + ("Hybrid N-gram + FTS + vector lookup fuses exact symbol recall with semantic recall. " * 4)
    items = extract_markdown(src, "DESIGN.md", "demo", "docs")
    assert len(items) == 1
    assert "Architecture" in items[0]["problem"]


def test_format_engram_context():
    ctx = format_engram_context([{
        "id": "eng_1234",
        "category": "search",
        "language": "python",
        "source": "demo:rrf.py",
        "problem": "Compute RRF score",
        "solution": "def compute_rrf(ranks): return sum(1/(60+r) for r in ranks)",
    }])
    assert "<engram_memory>" in ctx and "eng_1234" in ctx and "</engram_memory>" in ctx
