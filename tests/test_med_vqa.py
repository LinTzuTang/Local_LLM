"""Medical image questions (local_llm/med_vqa.py and the Medical images tab): answers are scored the
way a reader would, each model gets its own endpoint and sampling, and the tab draws in both
languages even when the medical models cannot be reached."""

import base64
from pathlib import Path

from streamlit.testing.v1 import AppTest

from local_llm import med_vqa

APP = Path(__file__).resolve().parents[1] / "app"
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16
JPG = b"\xff\xd8\xff" + b"0" * 16


def test_letter_takes_the_last_answer_line():
    assert med_vqa.letter("A looks likely but...\nAnswer: C") == "C"
    assert med_vqa.letter("**Answer: (B)**") == "B"
    assert med_vqa.letter("答案：D") == "D"
    assert med_vqa.letter("B") == "B"
    assert med_vqa.letter("I cannot tell from this image.") is None
    # 12-04: MedGemma 1.5 4B answers in LaTeX and was scored wrong
    assert med_vqa.letter("Final Answer: The final answer is $\\boxed{C}$") == "C"


def test_a_model_that_cannot_load_says_so():
    """12-03: the platform run showed only '500 Internal Server Error' when the GPU was full."""
    import httpx
    import pytest

    full = httpx.Response(
        500, json={"error": {"code": 500, "message": "model name=lingshu-32b failed to load"}}
    )
    with pytest.raises(med_vqa.ServerError) as e:
        med_vqa.raise_for(full)
    assert "failed to load" in str(e.value) and med_vqa.load_failed(str(e.value))
    with pytest.raises(med_vqa.ServerError, match="model not found"):
        med_vqa.raise_for(httpx.Response(404, json={"error": "model not found"}))  # Ollama's shape
    with pytest.raises(med_vqa.ServerError, match="Bad Gateway"):
        med_vqa.raise_for(httpx.Response(502, text="Bad Gateway"))
    med_vqa.raise_for(httpx.Response(200, json={}))


def test_yes_no_in_english_and_chinese():
    assert med_vqa.yes_no("No — this is a CT scan, not an MRI.") == "no"
    assert med_vqa.yes_no("Yes.") == "yes"
    assert med_vqa.yes_no("不是，這是胸部。") == "no"
    assert med_vqa.yes_no("是") == "yes"
    assert med_vqa.yes_no("The liver") is None


def test_correct_by_kind():
    assert med_vqa.correct("choice", "C", "Answer: C")
    assert not med_vqa.correct("choice", "C", "Answer: A")
    assert med_vqa.correct("closed", "不是", "否，影像在胸部")
    assert not med_vqa.correct("closed", "yes", "It is hard to say.")
    assert med_vqa.correct(
        "open", "anterior mediastinum", "The mass is in the anterior mediastinum."
    )
    assert not med_vqa.correct("open", "anterior mediastinum", "The left lung.")
    assert med_vqa.correct("open", "X-Ray", "x-ray")


def test_prompts():
    assert med_vqa.prompt("Which?", {"A": "x", "B": "y"}).endswith("End with a line 'Answer: X'.")
    assert "A. x\nB. y" in med_vqa.prompt("Which?", {"A": "x", "B": "y"})
    assert "簡短" in med_vqa.prompt("這是什麼？", lang="zh")


def test_medical_models_go_to_the_router_with_their_own_sampling():
    url, body = med_vqa.request(
        "lingsante-3.1-air-vl", "Q", [PNG, JPG], ollama="http://o:11434", med="http://m:1"
    )
    assert url == "http://m:1/v1/chat/completions"
    assert (
        body["model"] == "lingsante-3.1-air-vl"
        and body["temperature"] == 0.6
        and body["top_k"] == 20
    )
    parts = body["messages"][0]["content"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert parts[-1] == {"type": "text", "text": "Q"}
    _, body = med_vqa.request("lingshu-32b", "Q", [PNG], ollama="http://o:11434", med="http://m:1")
    assert body["repeat_penalty"] == 1.05


def test_general_models_go_to_ollama_with_thinking():
    url, body = med_vqa.request("gemma4:31b", "Q", [JPG], ollama="http://o:11434", med="http://m:1")
    assert url == "http://o:11434/api/chat" and body["think"] is True
    assert body["messages"][0]["images"] == [base64.b64encode(JPG).decode()]


def test_ask_reads_both_reply_shapes(monkeypatch):
    class Reply:
        status_code = 200

        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    replies = {
        "http://m:1/v1/chat/completions": {
            "choices": [
                {
                    "message": {"content": "Answer: B", "reasoning_content": "hm"},
                    "finish_reason": "length",
                }
            ],
            "usage": {"completion_tokens": 9},
        },
        "http://o:11434/api/chat": {
            "message": {"content": "Yes", "thinking": "t"},
            "done_reason": "stop",
            "eval_count": 3,
        },
    }
    monkeypatch.setattr(med_vqa.httpx, "post", lambda url, **kw: Reply(replies[url]))
    a = med_vqa.ask("medgemma-27b", "Q", [JPG], ollama="http://o:11434", med="http://m:1")
    assert (a["answer"], a["thinking"], a["out_tokens"], a["truncated"]) == (
        "Answer: B",
        "hm",
        9,
        True,
    )
    b = med_vqa.ask("qwen3.8:27b", "Q", [JPG], ollama="http://o:11434", med="http://m:1")
    assert (b["answer"], b["thinking"], b["out_tokens"], b["truncated"]) == ("Yes", "t", 3, False)


def test_tab_draws_without_the_medical_router(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_MED_URL", "http://127.0.0.1:9")  # nothing listens there
    script = f"""
import sys
sys.path.insert(0, {str(APP)!r})
import med_compare
med_compare.view()
"""
    for lang in ("zh", "en"):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["lang"] = lang
        at.run()
        assert not at.exception, (lang, at.exception[0].value if at.exception else "")
        assert any("11540" in c.value or "127.0.0.1:9" in c.value for c in at.caption), lang


def question_set(folder: Path) -> None:
    """Three datasets: 12 questions in questions.json, 2 more of vqa-rad in questions_50.json."""
    import json

    (folder / "images").mkdir(parents=True)
    (folder / "images" / "a.png").write_bytes(PNG)
    qs = [
        {
            "id": f"{ds}-{i}",
            "dataset": ds,
            "type": "closed",
            "question": "Is it normal?",
            "answer": "yes",
            "lang": "en",
            "images": ["images/a.png"],
        }
        for ds in ("vqa-rad", "path-vqa", "omnimedvqa")
        for i in range(4)
    ]
    (folder / "questions.json").write_text(json.dumps(qs))
    more = [dict(qs[0], id=f"vqa-rad-x{i}") for i in range(2)]
    (folder / "questions_50.json").write_text(json.dumps(qs + more))


def test_questions_per_dataset_and_summary(tmp_path):
    question_set(tmp_path)
    assert med_vqa.sizes(tmp_path) == [1, 2, 5, 10, 50]
    two = med_vqa.load_questions(2, folder=tmp_path)
    assert [q["id"] for q in two] == [
        "vqa-rad-0",
        "vqa-rad-1",
        "path-vqa-0",
        "path-vqa-1",
        "omnimedvqa-0",
        "omnimedvqa-1",
    ]
    assert [q["id"] for q in med_vqa.load_questions(10, ["path-vqa"], tmp_path)] == [
        f"path-vqa-{i}" for i in range(4)
    ]
    assert len(med_vqa.load_questions(50, ["vqa-rad"], tmp_path)) == 6  # questions_50.json
    assert (
        med_vqa.sizes(tmp_path / "none") == []
        and med_vqa.load_questions(2, folder=tmp_path / "none") == []
    )
    rows = [
        {"model": "m", "dataset": "vqa-rad", "correct": True, "seconds": 3},
        {"model": "m", "dataset": "vqa-rad", "correct": False, "seconds": 1, "truncated": True},
        {"model": "m", "dataset": "path-vqa", "error": "boom", "correct": False},
        {"model": "g", "dataset": "path-vqa", "correct": True, "seconds": 2},
    ]
    m, g = med_vqa.summarize(rows)
    assert (m["model"], m["n"], m["correct"], m["errors"], m["truncated"], m["median_s"]) == (
        "m",
        3,
        1,
        1,
        1,
        3,
    )
    assert m["by_dataset"] == {"vqa-rad": [1, 2], "path-vqa": [0, 1]} and g["by_dataset"] == {
        "path-vqa": [1, 1]
    }


def test_dataset_run_asks_every_model_every_question(tmp_path, monkeypatch):
    """Model by model; each answer scored and saved as it comes; an error is wrong, then on."""
    import json
    import sys

    sys.path.insert(0, str(APP))
    import jobs
    import med_compare

    question_set(tmp_path)
    monkeypatch.setenv("LOCAL_LLM_MED_DATA", str(tmp_path))
    qs = med_vqa.load_questions(1)
    asked = []

    def fake_ask(model, text, images, ollama, med=None, timeout=1800):
        asked.append((model, text, images))
        if model == "gemma4:31b" and len(asked) == 5:
            raise RuntimeError("down")
        return {
            "answer": "Yes." if model == "lingshu-32b" else "No.",
            "thinking": "t",
            "seconds": 1.0,
            "out_tokens": 2,
            "truncated": False,
        }

    monkeypatch.setattr(med_vqa, "ask", fake_ask)
    job = jobs.Job("med_bench", "t", "views/media.py", state={"rows": []})
    path = tmp_path / "platform_runs" / "run.jsonl"
    med_compare.bench_work(job, qs, ["lingshu-32b", "gemma4:31b"], "http://o", "http://m", path)
    assert [a[0] for a in asked] == ["lingshu-32b"] * 3 + ["gemma4:31b"] * 3
    assert asked[0][2] == [PNG] and "Is it normal?" in asked[0][1]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == job.state["rows"] and job.progress == 1
    assert [r["correct"] for r in rows] == [True] * 3 + [False] * 3
    assert "error" in rows[4] and "thinking" not in rows[0]


def test_dataset_run_mode_draws(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_MED_URL", "http://127.0.0.1:9")
    question_set(tmp_path)
    (tmp_path / "platform_runs").mkdir()
    (tmp_path / "platform_runs" / "20261203-170000_2per.jsonl").write_text(
        '{"model": "gemma4:31b", "id": "x", "dataset": "vqa-rad", "type": "closed", '
        '"question": "Q", '
        '"reference": "yes", "answer": "Yes", "correct": true, "seconds": 1.0}\n'
    )
    script = f"""
import sys
sys.path.insert(0, {str(APP)!r})
import med_compare
med_compare.view()
"""
    for folder, lang in ((tmp_path, "zh"), (tmp_path, "en"), (tmp_path / "none", "zh")):
        monkeypatch.setenv("LOCAL_LLM_MED_DATA", str(folder))
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["lang"] = lang
        at.session_state["med_mode"] = "bench"
        at.run()
        assert not at.exception, (lang, at.exception[0].value if at.exception else "")
        if folder == tmp_path:
            assert at.selectbox(key="med_bench_per").value == 2
            assert any("Q" in str(d.value.to_dict()) for d in at.dataframe), (
                "the earlier run's table"
            )
        else:
            assert at.info, "no question set: says where it is"


def test_smoke_results_show_lingsante_modes(monkeypatch):
    """12-04: the smoke-test results add LingSante run three ways."""
    monkeypatch.setenv("LOCAL_LLM_MED_URL", "http://127.0.0.1:9")
    script = f"""
import sys
sys.path.insert(0, {str(APP)!r})
import med_compare
med_compare.view()
"""
    for lang, col in (("zh", "跑法"), ("en", "How")):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["lang"] = lang
        at.run()
        assert not at.exception, (lang, at.exception[0].value if at.exception else "")
        tables = [d.value for d in at.dataframe if col in d.value.columns]
        assert tables and len(tables[0]) == 3, lang
