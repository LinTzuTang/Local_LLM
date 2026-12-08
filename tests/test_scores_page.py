"""The Scores page draws every kind and every test without a server (no Ollama or gateway)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
# The page runs inside the platform (app/ first on the path, as main.py has it), not from views/,
# where views/voice_assistant.py would shadow the voice_assistant module.
SCRIPT = f"""
import runpy, sys
sys.path.insert(0, {str(APP)!r})
runpy.run_path({str(APP / "views" / "scores.py")!r}, run_name="__main__")
"""


def test_every_kind_and_test_draws():
    at = AppTest.from_string(SCRIPT, default_timeout=180)
    at.run()
    for kind in ("llm", "speech", "ocr", "external"):
        at.segmented_control[0].set_value(kind).run()
        assert not at.exception, (kind, at.exception[0].value)
        if kind == "ocr":  # one test: no picker
            assert len(at.selectbox) == 0, kind
            continue
        if kind == "external":  # AA's leaderboards: a second switch
            try:
                from local_llm import aa_media

                boards = ["ours", "llm", *((aa_media.load() or {}).get("categories") or {})]
            except ImportError:
                boards = ["ours", "llm"]
            for board in boards:  # the values (options are the shown labels)
                at.segmented_control[1].set_value(board).run()
                assert not at.exception, (kind, board, at.exception[0].value)
            continue
        options = at.selectbox[0].options
        assert options, kind
        for option in options:
            at.selectbox[0].set_value(option).run()
            assert not at.exception, (kind, option, at.exception[0].value)


def test_tables_fit_the_page():
    """Our own tables give each column a set share of the width, the longest text the most ("why"
    on the recommendations, the conclusion on the list of tests), and keep no whole column on one
    line: a table used to run off the page when one cell was long."""
    import re
    import sys

    sys.path.insert(0, str(APP))
    import ui

    out = ui.table("<th>a</th><th>b</th>", ["<tr><td>1</td><td>2</td></tr>"], (30, 70))
    assert '<col style="width:30%"><col style="width:70%">' in out

    def widths(table: str) -> list[int]:
        return [int(w) for w in re.findall(r'<col style="width:(\d+)%">', table)]

    at = AppTest.from_string(SCRIPT, default_timeout=180)
    at.run()
    for kind in ("llm", "speech", "ocr"):
        at.segmented_control[0].set_value(kind).run()
        tables = [m.value for m in at.markdown if 'class="lab-table"' in m.value]
        picks = [t for t in tables if 'th class="local"' in t]  # the recommendations come first
        tests_list = [t for t in tables if "lab-badge" in t and 'class="local"' not in t]
        assert picks and tests_list, kind
        for t in tables:
            assert sum(widths(t)) in (0, 100), (kind, widths(t))
            assert "white-space:nowrap" not in t.replace(" ", ""), kind
        if kind != "speech":  # use | local | why | cloud: "why" is the widest
            w = widths(picks[0])
            assert w[2] == max(w), (kind, w)
        w = widths(tests_list[0])  # test | state | last run | conclusion
        assert w[3] == max(w) and w[3] > 50, (kind, w)


def test_speech_tables_best_first():
    """Speech results read best first, as the language-model tables do, and each test says by
    what: lower error first, higher translation score first, the voice assistant by decisions
    right with the systems that look things up ahead of those that cannot."""
    import sys

    sys.path.insert(0, str(APP))
    import asr_bench
    import ui
    import voice_bench

    assert ui.best_first([3, None, 1, 2], lambda x: x) == [1, 2, 3, None]
    assert ui.best_first([1, 3, 2], lambda x: x, higher=True) == [3, 2, 1]
    day = lambda r: r["national_day"]  # noqa: E731
    rates = [day(r) for r in ui.best_first(asr_bench.load()["rows"], day)]
    known = [r for r in rates if r is not None]
    assert known == sorted(known) and rates[: len(known)] == known
    systems = ui.best_first(voice_bench.load()["systems"], voice_bench.system_rank)
    right = [voice_bench.ratio(s["decisions"]) for s in systems]
    looked_up = [r for r in right if r is not None]
    assert right[: len(looked_up)] == looked_up == sorted(looked_up, reverse=True)

    at = AppTest.from_string(SCRIPT, default_timeout=180)
    at.run()
    at.segmented_control[0].set_value("speech").run()
    for option in at.selectbox[0].options:
        if "GPU" in option:  # GPU memory: a size list, not a ranking
            continue
        at.selectbox[0].set_value(option).run()
        captions = " ".join(c.value for c in at.caption)
        assert "由最好排到最差（依" in captions, option


def test_compare_models():
    """Language models, "compare models": a summary row per headline test and a column per chosen
    model; a model's own name is the key across tests, whatever setting or machine it ran on."""
    import sys

    sys.path.insert(0, str(APP))
    import scores_llm

    assert scores_llm.model_key("**Gemma 4 31B**（GPU 主機）") == "Gemma 4 31B"
    assert scores_llm.model_key("Claude Opus 5.5 (cloud)") == "Claude Opus 5.5"
    assert scores_llm.model_key("Breeze 2 8B／TAIDE LX 8B") is None
    found, _ = scores_llm.model_index(scores_llm.catalog())
    assert not [m for m in found if "消融" in m or "abliterated" in m]  # abliterated: own test

    at = AppTest.from_string(SCRIPT, default_timeout=180)
    at.run()
    at.segmented_control[1].set_value("compare").run()
    assert not at.exception, at.exception[0].value
    chosen = ["Gemma 4 31B", "Qwen3.8 27B", "Inkling 2 Mini 26B-A5B"]
    at.multiselect[0].set_value(chosen).run()
    assert not at.exception, at.exception[0].value
    summary = at.dataframe[0].value
    assert list(summary.columns)[1:] == chosen
    assert len(summary) == len(scores_llm.SUMMARY)
    at.multiselect[0].set_value([]).run()
    assert not at.exception and at.info


def test_turn_taking_cells():
    import sys

    sys.path.insert(0, str(APP))
    import voice_bench

    cell = voice_bench.turn_cell
    back = {"ok": 0, "n": 6, "stopped": 6, "replied": 5}
    assert cell("backchannel", back) == "0/6（停 6、回話 5）"
    assert cell("pause", {"ok": 4, "n": 6, "cut_in": 2, "wrong": 0}) == "4/6（插話 2、查錯 0）"
    late = {"ok": 5, "n": 6, "stopped": 5, "wrong": 0, "stop_median_s": 0.3}
    assert cell("correct", late) == "5/6（查錯 0、沒停 1）"
    full = {"ok": 6, "n": 6, "stopped": 6, "wrong": 0, "stop_median_s": 0.5}
    assert cell("correct", full) == "6/6（查錯 0）"
    assert cell("aside", None) == "—"
