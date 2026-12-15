"""The hallucination test's charts on the Scores page take every number from the test's tables."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))


@pytest.fixture(scope="module")
def test_entry() -> dict:
    cat = json.loads((ROOT / "data" / "lab" / "llm_benchmarks.json").read_text(encoding="utf-8"))
    return next(t for t in cat["ours"] if t["id"] == "halluc")


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_frames_come_from_the_tables(test_entry, lang):
    import scores_halluc as h

    cond = h.conditions_frame(test_entry, lang)
    assert len(cond) == 9 and cond["set_text"].nunique() == 3 and cond["cond_text"].nunique() == 3
    # the four shares of the answers are the whole (each is rounded to one decimal)
    total = cond[["right", "partly", "none", "wrong"]].sum(axis=1)
    assert total.between(99.8, 100.2).all(), list(total)
    # the hallucination rate is wrong / not right, as the table says
    again = 100 * cond["wrong"] / (100 - cond["right"])
    assert (again - cond["rate"]).abs().max() < 0.2
    long = h.outcome_frame(cond)
    assert len(long) == 36 and long["end"].max() <= 100.2
    cats = h.categories_frame(test_entry, lang)
    assert len(cats) == 22 and cats[["rate_0", "rate_1", "rate_2"]].notna().all().all()
    asked = h.asked_frame(test_entry, lang)
    assert (
        len(asked) == 4
        and asked["model_text"].nunique() == 2
        and asked["asked_text"].nunique() == 2
    )
    models = h.models_frame(test_entry, lang)
    assert (
        len(models) == 4
        and models["english"].notna().all()
        and models["official"].notna().sum() == 3
    )


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_charts_build_in_both_themes(test_entry, mode):
    import scores_halluc as h

    cond = h.conditions_frame(test_entry, "zh")
    conds = list(dict.fromkeys(cond["cond_text"]))
    long = h.outcome_frame(cond)
    cats = h.categories_frame(test_entry, "zh")
    asked = h.asked_frame(test_entry, "zh")
    models = h.models_frame(test_entry, "zh")
    charts = [
        h.rates_chart(cond, mode),
        h.outcome_chart(
            long[long["set_text"] == cond["set_text"].iloc[0]], mode, legend=True, axis_title=True
        ),
        h.categories_chart(
            cats[cats["set_text"] == cats["set_text"].iloc[0]],
            conds,
            mode,
            legend=True,
            axis_title=True,
        ),
        h.asked_chart(asked, "rate", "rate", mode),
        h.models_chart(models, "english", mode, official=True),
        h.models_chart(models, "chinese", mode, official=False),
    ]
    for chart in charts:
        assert chart.to_dict()["layer"]  # a valid Vega-Lite spec with its layers
    # one hue stepped by condition, in the table's order: the same colours wherever the
    # conditions are shown
    spec = h.rates_chart(cond, mode).to_dict()
    scale = spec["layer"][0]["encoding"]["color"]["scale"]
    assert scale["domain"] == conds and scale["range"] == h.CONDITION[mode]
