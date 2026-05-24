import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cohere_rerank_search import Retriever  # noqa: E402
from cohere_rerank_search.retriever import Doc  # noqa: E402


def _docs():
    return [
        Doc(id="a", text="design patterns assignment two GoF UML"),
        Doc(id="b", text="midterm exam chapters one through six"),
        Doc(id="c", text="group project teams of four sprint demos"),
    ]


def test_search_returns_k():
    r = Retriever(_docs())
    out = r.search("design patterns", k=2)
    assert len(out) == 2


def test_rerank_keeps_relevant_first():
    r = Retriever(_docs())
    out = r.search("design patterns GoF UML", k=1, rerank=True)
    assert out[0].doc.id == "a"
