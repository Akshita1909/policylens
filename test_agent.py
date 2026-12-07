"""Tests for agent.py. They replace retrieval and the LLM with fakes, so they run
without a Groq key or the Chroma index:

    python test_agent.py
"""
import builtins
import os
import tempfile

import agent

agent.TRACE_FILE = os.path.join(tempfile.gettempdir(), "policylens_test_trace.jsonl")


def chunks(score):
    return [{"text": "sample passage " * 4, "page": 12, "score": score}]


def llm_for(grade="YES", rewrite="kyc documents list", answer="Answer [p.12]."):
    def fake(system, user):
        if system.startswith("You check"):
            return grade
        if system.startswith("You turn"):
            return rewrite
        return answer
    return fake


def run_case(retrieve, llm, human_inputs=()):
    calls = {"retrieve": 0}

    def fake_retrieve(query, top_k=4):
        calls["retrieve"] += 1
        return retrieve(calls["retrieve"])

    agent.retrieve_chunks = fake_retrieve
    agent.call_llm = llm
    answers = iter(human_inputs)
    builtins.input = lambda *_: next(answers)
    agent.RUN_ID = f"test{calls}"
    result = agent.run("test question")
    return result, calls["retrieve"]


def test_good_first_try():
    result, n = run_case(lambda i: chunks(0.6), llm_for())
    assert result["answer"] == "Answer [p.12]."
    assert result["guard"] == "passed"
    assert result["attempts"] == 0 and n == 1


def test_retry_then_answer():
    result, n = run_case(lambda i: chunks(0.1 if i == 1 else 0.6), llm_for())
    assert result["answer"] == "Answer [p.12]."
    assert result["attempts"] == 1 and n == 2


def test_human_refuses():
    result, n = run_case(lambda i: chunks(0.1), llm_for(rewrite="new query"), ["n"])
    assert result["answer"] == agent.NOT_FOUND
    assert result["attempts"] == agent.MAX_RETRIES


def test_human_approves():
    llm = llm_for(rewrite="new query", answer="Approved answer [p.12].")
    result, n = run_case(lambda i: chunks(0.1), llm, ["y"])
    assert result["answer"] == "Approved answer [p.12]."


def test_guard_blocks_uncited_answer():
    result, n = run_case(lambda i: chunks(0.6), llm_for(answer="No citation here."))
    assert result["answer"] == agent.NOT_FOUND
    assert result["guard"] == "blocked_uncited_answer"


def test_repeated_query_goes_to_human():
    result, n = run_case(lambda i: chunks(0.1), llm_for(rewrite="same query"), ["n"])
    assert n == 2  # no third retrieval with a query that was already tried
    assert result["answer"] == agent.NOT_FOUND


def test_echoed_question_counts_as_repeat():
    result, n = run_case(lambda i: chunks(0.1), llm_for(rewrite="Question: test question"), ["n"])
    assert n == 1 and result["attempts"] == 1


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("passed:", t.__name__)
    print(f"all {len(tests)} scenarios passed")
