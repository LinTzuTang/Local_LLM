"""Medical images tab of the Other models page: ask medical and general vision models the same
question about the same image, side by side (local_llm/med_vqa.py); and the small test on six public
medical VQA datasets (data/lab/med_vqa.json, exported by scripts/llm_eval/export_med_vqa.py)."""

import json
import time

import jobs
import pandas as pd
import streamlit as st
from common import PROJECT_DIR, installed_names, kept, ollama_url
from i18n import tr

from local_llm import med_vqa

DATA = PROJECT_DIR / "data" / "lab" / "med_vqa.json"
SAMPLES = PROJECT_DIR / "data" / "lab" / "med_samples"
KINDS = {"choice": ("選擇題", "Multiple choice"), "closed": ("是非題", "Yes / no"), "open": ("簡答題", "Short answer")}


def kind_label(model: str) -> str:
    return tr("醫療", "Medical") if med_vqa.is_medical(model) else tr("一般", "General")


# -- the small test -------------------------------------------------------------------------------


def bench_view() -> None:
    try:
        data = json.loads(DATA.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.info(tr("試跑結果還沒整理（data/lab/med_vqa.json）。", "No test results yet (data/lab/med_vqa.json)."))
        return
    sets = data["datasets"]
    st.markdown(
        tr(
            f"**{len(sets)} 個公開醫療資料集各 {data['per_dataset']} 題**（{data['date']}，{data['machine']}）。"
            "每格是答對題數；只是試跑，題數少，差 1～2 題不算差別。",
            f"**{data['per_dataset']} questions from each of {len(sets)} public medical datasets** "
            f"({data['date']}, {data['machine']}). Each cell is the number right; a smoke test, so a gap "
            "of one or two questions means nothing.",
        )
    )
    rows = []
    for r in data["rows"]:
        rows.append({
            tr("模型", "Model"): r["label"], tr("類型", "Kind"): kind_label(r["model"]),
            tr("全部", "All"): f"{r['correct']}/{r['n']}",
            **{tr(*s["name"]): f"{r['by_dataset'].get(k, [0, 0])[0]}/{r['by_dataset'].get(k, [0, 0])[1]}"
               for k, s in sets.items()},
            tr("中位秒數", "Median s"): r["median_s"],
            tr("被截斷", "Cut off"): r["truncated"], tr("錯誤", "Errors"): r["errors"],
        })  # fmt: skip
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("\n".join(f"- **{tr(*s['name'])}**：{tr(*s['what'])}" for s in sets.values()))
    st.caption(tr(*data["notes"]))


# -- try it -------------------------------------------------------------------------------------


def work(job: jobs.Job, images: list[bytes], text: str, models: list[str], kind: str | None,
         reference: str | None, ollama: str, med: str) -> None:  # fmt: skip
    for model, row in zip(models, job.state["results"], strict=True):
        if job.cancel.is_set():
            break
        row["status"] = "running"
        job.detail = med_vqa.label(model)
        try:
            row.update(med_vqa.ask(model, text, images, ollama=ollama, med=med))
            if kind and reference:
                row["correct"] = med_vqa.correct(kind, reference, row["answer"])
            row["status"] = "done"
        except Exception as exc:  # show it and go on with the next model
            row["status"], row["error"] = "error", str(exc)[:300]
        job.progress = sum(r["status"] in ("done", "error") for r in job.state["results"]) / len(models)
    job.status = "cancelled" if job.cancel.is_set() else "done"


def render(job: jobs.Job) -> None:
    results = job.state["results"]
    if job.running:
        st.progress(job.progress or 0.0, text=job.detail)
    cols = st.columns(min(len(results), 3))
    for k, row in enumerate(results):
        with cols[k % len(cols)], st.container(border=True):
            st.markdown(f"**{med_vqa.label(row['model'])}** · {kind_label(row['model'])}")
            facts = []
            if row.get("seconds") is not None:
                facts.append(tr(f"{row['seconds']} 秒", f"{row['seconds']} s"))
            if row.get("out_tokens"):
                facts.append(f"{row['out_tokens']} token")
            if row.get("truncated"):
                facts.append(tr("被截斷", "cut off"))
            if "correct" in row:
                facts.append(tr("✅ 答對", "✅ right") if row["correct"] else tr("❌ 答錯", "❌ wrong"))
            if facts:
                st.caption(" · ".join(facts))
            if row["status"] == "error":
                st.error(row["error"])
            elif row.get("answer") is not None:
                st.markdown(row["answer"] or tr("（空白）", "(empty)"))
                if row.get("thinking"):
                    with st.expander(tr("思考過程", "Thinking")):
                        st.text(row["thinking"])
            else:
                st.caption(tr("等待中…" if row["status"] == "waiting" else "回答中…",
                              "Waiting…" if row["status"] == "waiting" else "Answering…"))  # fmt: skip
    call = job.state.get("call")
    if call and not job.running:
        with st.expander(tr("實際呼叫的 API（第一個模型，圖片已省略）", "The API call (first model, image left out)")):
            st.code(f"POST {call['url']}", language=None)
            st.json(call["body"], expanded=2)


@st.fragment(run_every=1)
def live(job: jobs.Job) -> None:
    if not job.running:
        st.rerun()
    render(job)


def load_samples() -> list[dict]:
    try:
        return json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def shown_call(model: str, text: str, images: list[bytes], ollama: str, med: str) -> dict:
    url, body = med_vqa.request(model, text, images, ollama, med)
    body = json.loads(json.dumps(body))
    for msg in body["messages"]:
        if "images" in msg:
            msg["images"] = ["<base64 image>"] * len(msg["images"])
        if isinstance(msg["content"], list):
            for part in msg["content"]:
                if part["type"] == "image_url":
                    part["image_url"]["url"] = "data:image/...;base64,<image>"
    return {"url": url, "body": body}


def try_view() -> None:
    samples = load_samples()
    sources = {"sample": tr("範例（公開醫療資料集）", "Sample (public medical datasets)"),
               "upload": tr("上傳圖片", "Upload an image")}  # fmt: skip
    if not samples:
        sources.pop("sample")
    source = st.radio(tr("圖片", "Image"), list(sources), format_func=sources.get, horizontal=True,
                      **kept("med_source"))  # fmt: skip
    images, question, options, kind, reference, lang, qkey = [], "", None, None, None, "zh", "med_q_upload"
    if source == "sample":

        def sample_label(i: int) -> str:
            s = samples[i]
            star = "★ " if s.get("med_wins") else ""
            return f"{star}{i + 1}. {s['dataset_name']} · {tr(*KINDS[s['type']])} · {s['question'][:40]}"

        if any(s.get("med_wins") for s in samples):
            st.caption(tr("★ = 試跑時醫療模型答對、一般模型都答錯的題目。", "★ = in the test, a medical model got it right and every general model got it wrong."))  # fmt: skip
        i = st.selectbox(tr("範例", "Sample"), range(len(samples)), format_func=sample_label, **kept("med_sample"))
        s = samples[i]
        images = [(SAMPLES / p).read_bytes() for p in s["images"]]
        question, options, kind, reference, lang = s["question"], s.get("options"), s["type"], s["answer"], s["lang"]
        qkey = f"med_q_{s['id']}"
        if s.get("eval"):
            right = [med_vqa.label(m) for m, ok in s["eval"].items() if ok]
            wrong = [med_vqa.label(m) for m, ok in s["eval"].items() if not ok]
            sep = tr("、", ", ")
            st.caption(tr("試跑時答對：", "Right in the test: ") + (sep.join(right) or "—")
                       + tr("；答錯：", "; wrong: ") + (sep.join(wrong) or "—"))  # fmt: skip
    else:
        up = st.file_uploader(tr("圖片（PNG／JPG，可多張）", "Images (PNG / JPG, one or more)"),
                              type=["png", "jpg", "jpeg"], accept_multiple_files=True)  # fmt: skip
        images = [u.getvalue() for u in up or []]
    if images:
        cols = st.columns(min(len(images), 3))
        for k, img in enumerate(images):
            cols[k % len(cols)].image(img, width=360)
    question = st.text_area(tr("問題", "Question"), question, height=90, key=qkey)
    if options:
        st.markdown("\n".join(f"- **{k}.** {v}" for k, v in options.items()))
    if reference and st.toggle(tr("顯示標準答案", "Show the reference answer"), **kept("med_show_ref")):
        st.caption(tr("標準答案：", "Reference: ") + reference)

    choices, router = model_choices()
    if router is None:
        st.caption(
            tr(
                f"醫療模型連不到（{med_vqa.med_url()}）：它們在 GPU 主機的 llama-server 上，平台在 GPU 主機上才用得到；"
                "本機要用請先用 SSH 轉接 11540 埠，或設定 LOCAL_LLM_MED_URL。",
                f"The medical models cannot be reached ({med_vqa.med_url()}): they run on the GPU machine's "
                "llama-server, so they work when the platform runs there; locally, forward port 11540 "
                "over SSH or set LOCAL_LLM_MED_URL.",
            )
        )
    default = [m for m in ("lingsante-3.1-air-vl", "medgemma-27b", "gemma4:31b") if m in choices]
    models = st.multiselect(tr("模型", "Models"), choices, default=default,
                            format_func=lambda m: f"{med_vqa.label(m)}（{kind_label(m)}）", **kept("med_models"))  # fmt: skip
    st.caption(
        tr(
            "一次問一個模型。醫療模型同一時間只載入一個，換模型要先載入（LingSante 約 30 秒、其他約 10 秒）。"
            "醫療模型照各自模型卡的取樣設定；一般模型用 Ollama 預設、開思考。",
            "One model at a time. Only one medical model is loaded at once, so switching loads it first "
            "(about 30 s for LingSante, 10 s for the others). Medical models use their cards' sampling; "
            "general ones Ollama's defaults with thinking on.",
        )
    )

    job = jobs.get(st.session_state.get("med_job"))
    busy = bool(job and job.running)
    if st.button(tr("開始比較", "Compare"), type="primary", disabled=busy or not (images and question.strip() and models)):
        text = med_vqa.prompt(question.strip(), options, lang)
        ol, med = ollama_url(), med_vqa.med_url()
        job = jobs.Job("compare", tr(f"醫療看圖比較 {len(models)} 個模型", f"Compare {len(models)} models on a medical image"),
                       "views/media.py",
                       state={"call": shown_call(models[0], text, images, ol, med),
                              "results": [{"model": m, "status": "waiting", "answer": None} for m in models]})  # fmt: skip
        jobs.start(job, lambda j: work(j, images, text, models, kind, reference, ol, med))
        st.session_state.med_job = job.id
        st.rerun()
    if job and job.running:
        live(job)
    elif job:
        render(job)


# -- run the six-dataset test from here -----------------------------------------------------------


def model_choices() -> tuple[list[str], dict | None]:
    """The medical models the router serves and the general ones installed; and the router's list."""
    router = med_vqa.router_models()
    installed = set(installed_names())
    choices = [m for m in med_vqa.MEDICAL if router and m in router]
    return choices + [m for m in med_vqa.GENERAL if m in installed], router


def runs_dir():
    return med_vqa.data_dir() / "platform_runs"


def bench_work(job: jobs.Job, qs: list[dict], models: list[str], ollama: str, med: str, path) -> None:
    """Model by model (the router loads one medical model at a time), every question; each answer
    is appended to `path` as it comes, so a finished run can be read back after a restart."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, total = job.state["rows"], len(qs) * len(models)
    for model in models:
        for q in qs:
            if job.cancel.is_set():
                return
            job.detail = f"{med_vqa.label(model)} · {len(rows) + 1}/{total}"
            try:
                r = med_vqa.ask_question(q, model, ollama, med)
            except Exception as exc:  # an error counts as wrong and is listed separately
                r = {"error": str(exc)[:300], "correct": False}
            r.pop("thinking", None)
            row = {"model": model, "id": q["id"], "dataset": q["dataset"], "type": q["type"],
                   "question": q["question"], "reference": q["answer"], **r}  # fmt: skip
            rows.append(row)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            job.progress = len(rows) / total


def bench_table(rows: list[dict]) -> None:
    """Right / asked per model and dataset, as the smoke-test table."""
    table = []
    for r in med_vqa.summarize(rows):
        pct = round(100 * r["correct"] / r["n"]) if r["n"] else 0
        cells = {tr(*name): "{}/{}".format(*r["by_dataset"][ds]) for ds, name in med_vqa.DATASETS.items()
                 if ds in r["by_dataset"]}  # fmt: skip
        table.append({tr("模型", "Model"): med_vqa.label(r["model"]), tr("類型", "Kind"): kind_label(r["model"]),
                      tr("全部", "All"): f"{r['correct']}/{r['n']}（{pct}%）", **cells,
                      tr("中位秒數", "Median s"): r["median_s"], tr("被截斷", "Cut off"): r["truncated"],
                      tr("錯誤", "Errors"): r["errors"]})  # fmt: skip
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    with st.expander(tr(f"每一題（{len(rows)} 筆）", f"Every question ({len(rows)})")):
        detail = [{tr("模型", "Model"): med_vqa.label(r["model"]), tr("資料集", "Dataset"): tr(*med_vqa.DATASETS[r["dataset"]]),
                   tr("題型", "Kind"): tr(*KINDS[r["type"]]), tr("對錯", "Right"): "✅" if r.get("correct") else "❌",
                   tr("問題", "Question"): r["question"][:80], tr("標準答案", "Reference"): r["reference"],
                   tr("回答", "Answer"): (r.get("error") or r.get("answer") or "")[-200:],
                   tr("秒數", "Seconds"): r.get("seconds")} for r in rows]  # fmt: skip
        st.dataframe(pd.DataFrame(detail), hide_index=True, width="stretch")


@st.fragment(run_every=2)
def bench_live(job: jobs.Job) -> None:
    if not job.running:
        st.rerun()
    st.progress(job.progress or 0.0, text=job.detail or tr("開始中…", "Starting…"))
    if st.button(tr("停止", "Stop"), icon=":material/stop:", key="med_bench_stop"):
        job.cancel.set()
    if job.state["rows"]:
        bench_table(job.state["rows"])


def past_runs() -> None:
    files = sorted(runs_dir().glob("*.jsonl"), reverse=True)[:30] if runs_dir().exists() else []
    if not files:
        return
    with st.expander(tr(f"之前在平台上跑的結果（{len(files)} 次）", f"Earlier runs on the platform ({len(files)})")):
        f = st.selectbox(tr("哪一次", "Which run"), files, format_func=lambda p: p.stem, key="med_bench_past")
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            bench_table(rows)
        st.caption(tr("存在：", "Saved in: ") + str(f))


def run_view() -> None:
    sizes = med_vqa.sizes()
    if not sizes:
        st.info(
            tr(
                f"這台伺服器沒有醫療題庫（{med_vqa.data_dir()}）。題庫由 scripts/llm_eval/med_build.py 下載建立，不在 git 裡；"
                "GPU 主機上已經有，平台在那裡才能跑。",
                f"This server has no medical question set ({med_vqa.data_dir()}). scripts/llm_eval/med_build.py "
                "downloads it (it is not in git); the GPU machine has it, so run it from the platform there.",
            )
        )
        return
    st.caption(
        tr(
            "用試跑同一套題目（6 個公開醫療資料集，固定抽題）和同樣的計分，在平台上跑你選的模型。"
            "一個模型答完全部題目再換下一個（醫療模型一次只載入一個）。結果會存起來，下方可以再看。",
            "The smoke test's questions (six public medical datasets, a fixed sample) and scoring, run "
            "from the platform on the models you choose. Each model answers every question before the "
            "next starts (one medical model is loaded at a time). Runs are saved and listed below.",
        )
    )
    choices, router = model_choices()
    if router is None:
        st.caption(tr(f"醫療模型連不到（{med_vqa.med_url()}），只能跑一般模型。",
                      f"The medical models cannot be reached ({med_vqa.med_url()}); general models only."))  # fmt: skip
    default = [m for m in ("lingshu-32b", "qwen3.8:27b") if m in choices]
    models = st.multiselect(tr("模型", "Models"), choices, default=default, key="med_bench_models",
                            format_func=lambda m: f"{med_vqa.label(m)}（{kind_label(m)}）")  # fmt: skip
    c1, c2 = st.columns([1, 2])
    per = c1.selectbox(tr("每個資料集幾題", "Questions per dataset"), sizes, index=sizes.index(2) if 2 in sizes else 0,
                       key="med_bench_per")  # fmt: skip
    datasets = c2.multiselect(tr("資料集", "Datasets"), list(med_vqa.DATASETS), default=list(med_vqa.DATASETS),
                              format_func=lambda d: tr(*med_vqa.DATASETS[d]), key="med_bench_sets")  # fmt: skip
    qs = med_vqa.load_questions(per, datasets)
    try:
        medians = {r["model"]: r["median_s"] for r in json.loads(DATA.read_text(encoding="utf-8"))["rows"]}
    except (OSError, json.JSONDecodeError, KeyError):
        medians = {}
    known = [medians[m] for m in models if medians.get(m)]
    est = sum(known) * len(qs) / 60
    st.caption(
        tr(f"共 {len(qs)} 題 × {len(models)} 個模型 = {len(qs) * len(models)} 次。",
           f"{len(qs)} questions × {len(models)} models = {len(qs) * len(models)} answers. ")
        + (tr(f"依試跑的每題中位秒數估約 {est:.0f} 分鐘（LingSante 每題約 50 秒最慢）。",
              f"About {est:.0f} min by the smoke test's median seconds (LingSante, about 50 s each, is slowest).")
           if len(known) == len(models) and models else "")
        + tr("GPU 主機上有排程測試在跑時，換醫療模型會互相拖慢。",
             " While a scheduled test runs on the GPU machine, switching medical models slows both.")
    )  # fmt: skip
    other = jobs.find("med_bench")
    busy = bool(other and other.running)
    if busy and other.id != st.session_state.get("med_bench_job"):
        st.caption(tr("已經有人在平台上跑這項測試，跑完才能再開始。", "Someone is already running this test; wait for it to finish."))
    if st.button(tr("開始測試", "Run the test"), type="primary", disabled=busy or not (models and qs)):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = runs_dir() / f"{stamp}_{per}per.jsonl"
        ol, med = ollama_url(), med_vqa.med_url()
        job = jobs.Job("med_bench", tr(f"醫療資料集測試 {len(models)} 個模型", f"Medical test, {len(models)} models"),
                       "views/media.py", state={"rows": [], "file": str(path)})  # fmt: skip
        jobs.start(job, lambda j: bench_work(j, qs, models, ol, med, path))
        st.session_state.med_bench_job = job.id
        st.rerun()
    job = jobs.get(st.session_state.get("med_bench_job"))
    if job and job.running:
        bench_live(job)
    elif job:
        if job.error:
            st.error(job.error)
        st.caption(tr(f"{'已停止' if job.status == 'cancelled' else '完成'}，存在 {job.state['file']}",
                      f"{'Stopped' if job.status == 'cancelled' else 'Done'}; saved in {job.state['file']}"))  # fmt: skip
        if job.state["rows"]:
            bench_table(job.state["rows"])
    past_runs()


def view() -> None:
    st.caption(
        tr(
            "同一張醫療影像、同一個問題，交給醫療專用模型和一般看圖模型，並排比較回答、對錯與速度；"
            "也可以在這裡跑 6 個醫療資料集的測試。研究用途，不能當診斷依據。",
            "The same medical image and question to medical and general vision models, side by side: "
            "answers, right or wrong, and speed; or run the six-dataset test from here. For research, "
            "not for diagnosis.",
        )
    )
    with st.expander(tr("試跑結果：6 個醫療資料集", "Smoke test: six medical datasets")):
        bench_view()
    modes = {"one": tr(":material/image: 一張圖比較", ":material/image: One image"),
             "bench": tr(":material/science: 跑資料集測試", ":material/science: Run the dataset test")}  # fmt: skip
    st.session_state.setdefault("med_mode", "one")
    mode = st.segmented_control(tr("要做什麼", "What to do"), list(modes), format_func=modes.get,
                                **kept("med_mode")) or "one"  # fmt: skip
    if mode == "bench":
        run_view()
    else:
        try_view()
