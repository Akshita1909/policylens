"""PolicyLens agent: a LangGraph workflow on top of the existing Chroma index.

Flow:
    retrieve -> grade -> (good)  -> answer -> guard -> END
                      -> (weak, retries left) -> rewrite -> retrieve
                                                 (same query again -> human_review)
                      -> (weak, no retries)   -> human_review -> answer -> guard -> END

Run from the policylens folder:
    export GROQ_API_KEY=...
    python agent.py "What is the KYC requirement for walk-in customers?"
    python agent.py --graph        # prints the graph as a mermaid diagram
"""
import json
import os
import sys
import time
import uuid
from typing import List, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

EMBED_MODEL = "all-MiniLM-L6-v2"
DB_PATH = "chroma_db"
COLLECTION = "doc_800_100"
LLM_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
NOT_FOUND = "Not found in the document."
TOP_K = 4
MIN_SIM = 0.30
MAX_RETRIES = 2
TRACE_FILE = "agent_trace.jsonl"

ANSWER_PROMPT = """You answer questions using ONLY the context excerpts provided.
Rules:
- If the answer is not in the context, reply exactly: "Not found in the document."
- Do not use outside knowledge and do not guess.
- Cite the page number after each claim using plain square brackets like [p.12].
- Keep the answer short and specific."""

GRADER_PROMPT = (
    "You check whether context excerpts can answer a question. "
    "Reply with exactly one word: YES if the excerpts contain the answer, NO if they do not."
)

REWRITE_PROMPT = """You turn a user's question into a search query for a regulatory document.
Rules:
- Do NOT answer the question. Output only a search query of 3 to 8 words.
- Use formal terms the document would likely contain.
- The query must be different from every query listed as already tried.
- If the question has nothing to do with banking or regulation, output the question unchanged."""

RUN_ID = uuid.uuid4().hex[:8]


class State(TypedDict, total=False):
    question: str
    query: str
    chunks: List[dict]
    best: float
    attempts: int
    grade: str
    review: str
    answer: str
    guard: str
    tried: List[str]
    repeat: bool


# ---------- resources (loaded only when first used) ----------
_cache = {}


def _embedder():
    if "embedder" not in _cache:
        from sentence_transformers import SentenceTransformer
        _cache["embedder"] = SentenceTransformer(EMBED_MODEL)
    return _cache["embedder"]


def _collection():
    if "collection" not in _cache:
        import chromadb
        _cache["collection"] = chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)
    return _cache["collection"]


def retrieve_chunks(query, top_k=TOP_K):
    q_emb = _embedder().encode([query]).tolist()
    res = _collection().query(query_embeddings=q_emb, n_results=top_k)
    chunks = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        chunks.append({"text": doc, "page": meta["page"], "score": 1 - dist})
    return chunks


def call_llm(system, user):
    from groq import Groq
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    text = resp.choices[0].message.content or ""
    return text.replace("\u3010", "[").replace("\u3011", "]").strip()


def format_context(chunks):
    return "\n\n".join(f"[p.{c['page']}] {c['text']}" for c in chunks)


# ---------- tracing ----------
def summarise(update):
    out = {}
    for key, value in update.items():
        if key == "chunks":
            out["pages"] = [c["page"] for c in value]
        elif key == "answer":
            out["answer"] = value[:120]
        elif isinstance(value, float):
            out[key] = round(value, 3)
        else:
            out[key] = value
    return out


def log_event(node, status, detail, started):
    event = {
        "run": RUN_ID,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "node": node,
        "status": status,
        "ms": int((time.time() - started) * 1000),
        "detail": detail,
    }
    with open(TRACE_FILE, "a") as f:
        f.write(json.dumps(event) + "\n")


def traced(name, fn):
    def wrapper(state):
        started = time.time()
        try:
            update = fn(state)
        except GraphInterrupt:
            log_event(name, "paused_for_human", {}, started)
            raise
        except Exception as e:
            log_event(name, "error", {"error": str(e)}, started)
            raise
        log_event(name, "ok", summarise(update), started)
        return update
    return wrapper


# ---------- nodes ----------
def retrieve_node(state):
    query = state.get("query") or state["question"]
    chunks = retrieve_chunks(query)
    best = chunks[0]["score"] if chunks else 0.0
    return {"query": query, "chunks": chunks, "best": best}


def grade_node(state):
    if state["best"] < MIN_SIM:
        return {"grade": "weak"}
    verdict = call_llm(
        GRADER_PROMPT,
        f"Context:\n{format_context(state['chunks'])}\n\nQuestion: {state['question']}",
    )
    return {"grade": "good" if verdict.strip().upper().startswith("YES") else "weak"}


def clean_query(text):
    text = text.strip().strip('"').strip()
    for prefix in ("search query:", "query:", "question:"):
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
    return text


def same_query(a, b):
    return a.lower().rstrip("?. ") == b.lower().rstrip("?. ")


def rewrite_node(state):
    tried = state.get("tried", [])
    new_query = call_llm(
        REWRITE_PROMPT,
        f"Question: {state['question']}\nAlready tried: {'; '.join(tried)}",
    )
    new_query = clean_query(new_query)
    repeat = any(same_query(new_query, t) for t in tried)
    return {
        "query": new_query,
        "tried": tried + [new_query],
        "repeat": repeat,
        "attempts": state.get("attempts", 0) + 1,
    }


def human_review_node(state):
    preview = [
        {"page": c["page"], "score": round(c["score"], 2), "text": c["text"][:200]}
        for c in state["chunks"]
    ]
    decision = interrupt({"question": state["question"], "best": round(state["best"], 2), "chunks": preview})
    approved = str(decision).strip().lower() in ("y", "yes", "use")
    return {"review": "use" if approved else "refuse"}


def answer_node(state):
    if state.get("review") == "refuse" or not state.get("chunks"):
        return {"answer": NOT_FOUND}
    text = call_llm(
        ANSWER_PROMPT,
        f"Context:\n{format_context(state['chunks'])}\n\nQuestion: {state['question']}",
    )
    return {"answer": text}


def guard_node(state):
    answer = state["answer"]
    if answer.strip() != NOT_FOUND and "[p." not in answer:
        return {"answer": NOT_FOUND, "guard": "blocked_uncited_answer"}
    return {"guard": "passed"}


def route_after_rewrite(state):
    return "human_review" if state.get("repeat") else "retrieve"


def route_after_grade(state):
    if state["grade"] == "good":
        return "answer"
    if state.get("attempts", 0) < MAX_RETRIES:
        return "rewrite"
    return "human_review"


# ---------- graph ----------
def build_graph():
    g = StateGraph(State)
    g.add_node("retrieve", traced("retrieve", retrieve_node))
    g.add_node("grade", traced("grade", grade_node))
    g.add_node("rewrite", traced("rewrite", rewrite_node))
    g.add_node("human_review", traced("human_review", human_review_node))
    g.add_node("answer", traced("answer", answer_node))
    g.add_node("guard", traced("guard", guard_node))

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade, ["answer", "rewrite", "human_review"])
    g.add_conditional_edges("rewrite", route_after_rewrite, ["retrieve", "human_review"])
    g.add_edge("human_review", "answer")
    g.add_edge("answer", "guard")
    g.add_edge("guard", END)
    return g.compile(checkpointer=MemorySaver())


def run(question):
    graph = build_graph()
    config = {"configurable": {"thread_id": RUN_ID}}
    result = graph.invoke({"question": question, "attempts": 0, "tried": [question]}, config)

    snapshot = graph.get_state(config)
    while snapshot.next:
        payload = snapshot.tasks[0].interrupts[0].value
        print("\nThe agent is not confident and needs a human decision.")
        print(f"Question: {payload['question']}  (best similarity {payload['best']})")
        for c in payload["chunks"]:
            print(f"  - page {c['page']} (sim {c['score']}): {c['text']}...")
        choice = input("Use these chunks to answer anyway? (y/n): ")
        result = graph.invoke(Command(resume=choice), config)
        snapshot = graph.get_state(config)
    return result


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--graph":
        print(build_graph().get_graph().draw_mermaid())
        return
    if len(sys.argv) < 2:
        print('Usage: python agent.py "your question"   or   python agent.py --graph')
        return
    if not os.environ.get("GROQ_API_KEY"):
        print("GROQ_API_KEY is not set. Run: export GROQ_API_KEY=your_key")
        return

    result = run(" ".join(sys.argv[1:]))
    print("\nAnswer:", result["answer"])
    print(f"Guardrail: {result.get('guard')}  |  retries used: {result.get('attempts', 0)}")
    print(f"Trace written to {TRACE_FILE} (run {RUN_ID})")


if __name__ == "__main__":
    main()
