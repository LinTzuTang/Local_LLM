"""Medical images tab of the Other models page: ask medical and general vision models the same
question about the same image, side by side (local_llm/med_vqa.py); run the six-dataset medical
test from the platform; and the smoke test's results (data/lab/med_vqa.json, exported by
scripts/llm_eval/export_med_vqa.py)."""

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
KINDS = {
    "choice": ("選擇題", "Multiple choice"),
    "closed": ("是非題", "Yes / no"),
    "open": ("簡答題", "Short answer"),
}


def kind_label(model: str) -> str:
    return tr("醫療", "Medical") if med_vqa.is_medical(model) else tr("一般", "General")


def model_name(model: str) -> str:
    return f"{med_vqa.label(model)}（{kind_label(model)}）"


def model_choices() -> tuple[list[str], dict | None]:
    """The medical models the router serves and the general ones installed; the router's list."""
    router = med_vqa.router_models()
    installed = set(installed_names())
    choices = [m for m in med_vqa.MEDICAL if router and m in router]
    return choices + [m for m in med_vqa.GENERAL if m in installed], router


def load_bench() -> dict | None:
    try:
        return json.loads(DATA.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# -- the smoke test ------------------------------------------------------------------------------


def bench_view() -> None:
    data = load_bench()
    if not data:
        st.info(tr("試跑結果還沒整理（data/lab/med_vqa.json）。", "No test results yet."))
        return
    sets, per, when = data["datasets"], data["per_dataset"], f"{data['date']}，{data['machine']}"
    big = data.get("q1200")
    if big:  # 12-08: 200 per dataset, the main result; the 300 below came first
        st.markdown(
            tr(
                f"**{len(sets)} 個公開醫療資料集各 {big['per_dataset']} 題，共 1,200 題**"
                f"（{big['date']}，{data['machine']}）。每格是答對題數。",
                f"**{big['per_dataset']} questions from each of {len(sets)} public medical "
                f"datasets, 1,200 in all** ({big['date']}, {data['machine']}). "
                "Each cell is the number right.",
            )
        )
        result_table(big["rows"], sets)
        st.caption(tr(*big["notes"]))
    first = tr("先做的試跑：", "The first smoke test: ") if big else ""
    st.markdown(
        tr(
            f"**{first}{len(sets)} 個公開醫療資料集各 {per} 題**（{when}）。"
            "每格是答對題數；題數少，差 1～2 題不算差別。",
            f"**{first}{per} questions from each of {len(sets)} "
            f"public medical datasets** ({when}). Each cell is the number right; with so few "
            "questions, one or two mean nothing.",
        )
    )
    result_table(data["rows"], sets)
    st.markdown("\n".join(f"- **{tr(*s['name'])}**：{tr(*s['what'])}" for s in sets.values()))
    st.caption(tr(*data["notes"]))
    if data.get("lingsante_modes"):
        lingsante_modes(data["lingsante_modes"])


def result_table(rows_in: list[dict], sets: dict) -> None:
    """One results table: a row per model, the number right per dataset."""
    rows = []
    for r in rows_in:
        cells = {}
        for k, s in sets.items():
            right, asked = r["by_dataset"].get(k, [0, 0])
            cells[tr(*s["name"])] = f"{right}/{asked}"
        rows.append(
            {
                tr("模型", "Model"): r["label"],
                tr("類型", "Kind"): kind_label(r["model"]),
                tr("全部", "All"): f"{r['correct']}/{r['n']}",
                **cells,
                tr("中位秒數", "Median s"): r["median_s"],
                tr("被截斷", "Cut off"): r["truncated"],
                tr("錯誤", "Errors"): r["errors"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def lingsante_modes(modes: dict) -> None:
    """12-04: LingSante on the same 60 questions three ways: experts in CPU memory, all on
    the card, and all on the card with thinking off."""
    st.markdown(
        tr(
            f"**LingSante 換跑法：同樣 60 題（每個資料集 10 題，{modes['date']}）**。"
            "上表的 LingSante 把專家層放在 CPU 記憶體，所以很慢；"
            "全部放進 GPU 快約 3 倍，但要佔 77 GB 顯示卡記憶體。"
            "關掉思考後每題只回幾個字，0.4 秒就答完，答對的題數沒有變少。",
            "**LingSante run other ways: the same 60 questions "
            f"(10 per dataset, {modes['date']})**. The table above ran LingSante with its "
            "experts in CPU memory, which is slow; all on the GPU is about 3 times faster but "
            "takes 77 GB of card memory. With thinking off it answers in a few words in 0.4 s, "
            "and gets no fewer right.",
        )
    )
    rows = [
        {
            tr("跑法", "How"): tr(*r["mode"]),
            tr("答對", "Right"): f"{r['correct']}/{r['n']}",
            tr("中位秒數", "Median s"): r["median_s"],
            tr("60 題共幾分鐘", "Minutes for 60"): r["total_min"],
            tr("每題輸出 token（中位數）", "Output tokens (median)"): r["median_tokens"],
            tr("每秒 token", "Tokens/s"): "—" if r["tokens_per_s"] is None else r["tokens_per_s"],
            tr("顯示卡記憶體", "Card memory"): r["vram"],
            tr("被截斷", "Cut off"): r["truncated"],
        }
        for r in modes["rows"]
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        tr(
            "只跑 1 次、60 題，答對差 3～4 題看不出真的有差。"
            "關思考用模型對話範本的 enable_thinking=false；輸出太短，每秒 token 沒有意義，不列。"
            "都在 GCP RTX PRO 6000、llama.cpp 4-bit、溫度 0.6。",
            "One run of 60 questions; 3-4 more right is within noise. Thinking is turned off "
            "with the chat template's enable_thinking=false; its answers are too short for "
            "tokens/s to mean anything. All on the GCP RTX PRO 6000, llama.cpp 4-bit, "
            "temperature 0.6.",
        )
    )


# -- one image -----------------------------------------------------------------------------------


def work(job: jobs.Job, images: list[bytes], text: str, ask: dict) -> None:
    """Each chosen model in turn; `ask`: models, kind, reference, ollama and med URLs."""
    results = job.state["results"]
    for model, row in zip(ask["models"], results, strict=True):
        if job.cancel.is_set():
            break
        row["status"] = "running"
        job.detail = med_vqa.label(model)
        try:
            row.update(med_vqa.ask(model, text, images, ollama=ask["ollama"], med=ask["med"]))
            if ask["kind"] and ask["reference"]:
                row["correct"] = med_vqa.correct(ask["kind"], ask["reference"], row["answer"])
            row["status"] = "done"
        except Exception as exc:  # show it and go on with the next model
            row["status"], row["error"] = "error", str(exc)[:300]
        job.progress = sum(r["status"] in ("done", "error") for r in results) / len(results)
    job.status = "cancelled" if job.cancel.is_set() else "done"


def facts(row: dict) -> list[str]:
    out = []
    if row.get("seconds") is not None:
        out.append(tr(f"{row['seconds']} 秒", f"{row['seconds']} s"))
    if row.get("out_tokens"):
        out.append(f"{row['out_tokens']} token")
    if row.get("truncated"):
        out.append(tr("被截斷", "cut off"))
    if "correct" in row:
        out.append(tr("✅ 答對", "✅ right") if row["correct"] else tr("❌ 答錯", "❌ wrong"))
    return out


def card(row: dict) -> None:
    st.markdown(f"**{med_vqa.label(row['model'])}** · {kind_label(row['model'])}")
    if facts(row):
        st.caption(" · ".join(facts(row)))
    if row["status"] == "error":
        st.error(row["error"])
        if med_vqa.load_failed(row["error"]):
            gpu_full_hint()
    elif row.get("answer") is not None:
        st.markdown(row["answer"] or tr("（空白）", "(empty)"))
        if row.get("thinking"):
            with st.expander(tr("思考過程", "Thinking")):
                st.text(row["thinking"])
    elif row["status"] == "waiting":
        st.caption(tr("等待中…", "Waiting…"))
    else:
        st.caption(tr("回答中…", "Answering…"))


def render(job: jobs.Job) -> None:
    results = job.state["results"]
    if job.running:
        st.progress(job.progress or 0.0, text=job.detail)
    cols = st.columns(min(len(results), 3))
    for k, row in enumerate(results):
        with cols[k % len(cols)], st.container(border=True):
            card(row)
    call = job.state.get("call")
    if call and not job.running:
        label = tr(
            "實際呼叫的 API（第一個模型，圖片已省略）", "The API call (first model, no image)"
        )
        with st.expander(label):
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


def pick_sample(samples: list[dict]) -> dict:
    """A sample question: its images, question, options, kind, reference, language."""

    def sample_label(i: int) -> str:
        s = samples[i]
        star = "★ " if s.get("med_wins") else ""
        return (
            f"{star}{i + 1}. {s['dataset_name']} · {tr(*KINDS[s['type']])} · {s['question'][:40]}"
        )

    if any(s.get("med_wins") for s in samples):
        st.caption(
            tr(
                "★ = 試跑時醫療模型答對、一般模型都答錯的題目。",
                "★ = in the test, a medical model was right and every general model wrong.",
            )
        )
    i = st.selectbox(
        tr("範例", "Sample"), range(len(samples)), format_func=sample_label, **kept("med_sample")
    )
    s = samples[i]
    if s.get("eval"):
        right = [med_vqa.label(m) for m, ok in s["eval"].items() if ok]
        wrong = [med_vqa.label(m) for m, ok in s["eval"].items() if not ok]
        sep = tr("、", ", ")
        st.caption(
            tr("試跑時答對：", "Right in the test: ")
            + (sep.join(right) or "—")
            + tr("；答錯：", "; wrong: ")
            + (sep.join(wrong) or "—")
        )
    return {
        "images": [(SAMPLES / p).read_bytes() for p in s["images"]],
        "question": s["question"],
        "options": s.get("options"),
        "kind": s["type"],
        "reference": s["answer"],
        "lang": s["lang"],
        "key": f"med_q_{s['id']}",
    }


def pick_input() -> dict:
    """Images and question from a sample or an upload; the question can be edited."""
    samples = load_samples()
    sources = {"upload": tr("上傳圖片", "Upload an image")}
    if samples:
        sources = {"sample": tr("範例（公開醫療資料集）", "Sample (public datasets)")} | sources
    source = st.radio(
        tr("圖片", "Image"), list(sources), format_func=sources.get, horizontal=True,
        **kept("med_source"),
    )  # fmt: skip
    if source == "sample":
        q = pick_sample(samples)
    else:
        up = st.file_uploader(
            tr("圖片（PNG／JPG，可多張）", "Images (PNG / JPG, one or more)"),
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        q = {"images": [u.getvalue() for u in up or []], "question": "", "options": None,
             "kind": None, "reference": None, "lang": "zh", "key": "med_q_upload"}  # fmt: skip
    if q["images"]:
        cols = st.columns(min(len(q["images"]), 3))
        for k, img in enumerate(q["images"]):
            cols[k % len(cols)].image(img, width=360)
    q["question"] = st.text_area(tr("問題", "Question"), q["question"], height=90, key=q["key"])
    if q["options"]:
        st.markdown("\n".join(f"- **{k}.** {v}" for k, v in q["options"].items()))
    show = tr("顯示標準答案", "Show the reference answer")
    if q["reference"] and st.toggle(show, **kept("med_show_ref")):
        st.caption(tr("標準答案：", "Reference: ") + q["reference"])
    return q


def unreachable_note() -> None:
    url = med_vqa.med_url()
    st.caption(
        tr(
            f"醫療模型連不到（{url}）：它們在 GPU 主機的 llama-server 上，"
            "平台在 GPU 主機上才用得到；"
            "本機要用請先用 SSH 轉接 11540 埠，或設定 LOCAL_LLM_MED_URL。",
            f"The medical models cannot be reached ({url}): they run on the GPU machine's "
            "llama-server, so they work when the platform runs there; locally, forward port "
            "11540 over SSH or set LOCAL_LLM_MED_URL.",
        )
    )


def try_view() -> None:
    q = pick_input()
    choices, router = model_choices()
    if router is None:
        unreachable_note()
    default = [m for m in ("lingsante-3.1-air-vl", "medgemma-27b", "gemma4:31b") if m in choices]
    models = st.multiselect(
        tr("模型", "Models"), choices, default=default, format_func=model_name,
        **kept("med_models"),
    )  # fmt: skip
    st.caption(
        tr(
            "一次問一個模型。醫療模型同一時間只載入一個，換模型要先載入（LingSante 約 30 秒、"
            "其他約 10 秒）。醫療模型照各自模型卡的取樣設定；一般模型用 Ollama 預設、開思考。",
            "One model at a time. Only one medical model is loaded at once, so switching loads "
            "it first (about 30 s for LingSante, 10 s for the others). Medical models use their "
            "cards' sampling; general ones Ollama's defaults with thinking on.",
        )
    )
    job = jobs.get(st.session_state.get("med_job"))
    ready = q["images"] and q["question"].strip() and models
    if st.button(
        tr("開始比較", "Compare"), type="primary", disabled=bool(job and job.running) or not ready
    ):
        start_compare(q, models)
    if job and job.running:
        live(job)
    elif job:
        render(job)


def start_compare(q: dict, models: list[str]) -> None:
    text = med_vqa.prompt(q["question"].strip(), q["options"], q["lang"])
    ask = {"models": models, "kind": q["kind"], "reference": q["reference"],
           "ollama": ollama_url(), "med": med_vqa.med_url()}  # fmt: skip
    job = jobs.Job(
        "compare",
        tr(
            f"醫療看圖比較 {len(models)} 個模型", f"Compare {len(models)} models on a medical image"
        ),
        "views/media.py",
        state={
            "call": shown_call(models[0], text, q["images"], ask["ollama"], ask["med"]),
            "results": [{"model": m, "status": "waiting", "answer": None} for m in models],
        },
    )
    images = q["images"]
    jobs.start(job, lambda j: work(j, images, text, ask))
    st.session_state.med_job = job.id
    st.rerun()


# -- the six-dataset test, run from here ---------------------------------------------------------


def runs_dir():
    return med_vqa.data_dir() / "platform_runs"


def bench_work(
    job: jobs.Job, qs: list[dict], models: list[str], ollama: str, med: str, path
) -> None:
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


def summary_row(r: dict) -> dict:
    pct = round(100 * r["correct"] / r["n"]) if r["n"] else 0
    cells = {
        tr(*name): "{}/{}".format(*r["by_dataset"][ds])
        for ds, name in med_vqa.DATASETS.items()
        if ds in r["by_dataset"]
    }
    return {
        tr("模型", "Model"): med_vqa.label(r["model"]),
        tr("類型", "Kind"): kind_label(r["model"]),
        tr("全部", "All"): f"{r['correct']}/{r['n']}（{pct}%）",
        **cells,
        tr("中位秒數", "Median s"): r["median_s"],
        tr("被截斷", "Cut off"): r["truncated"],
        tr("錯誤", "Errors"): r["errors"],
    }


def detail_row(r: dict) -> dict:
    return {
        tr("模型", "Model"): med_vqa.label(r["model"]),
        tr("資料集", "Dataset"): tr(*med_vqa.DATASETS[r["dataset"]]),
        tr("題型", "Kind"): tr(*KINDS[r["type"]]),
        tr("對錯", "Right"): "✅" if r.get("correct") else "❌",
        tr("問題", "Question"): r["question"][:80],
        tr("標準答案", "Reference"): r["reference"],
        tr("回答", "Answer"): (r.get("error") or r.get("answer") or "")[-200:],
        tr("秒數", "Seconds"): r.get("seconds"),
    }


def gpu_full_hint() -> None:
    st.caption(
        tr(
            "模型載不進去：GPU 主機的顯示卡記憶體多半被其他模型或測試佔滿了"
            "（首頁「GPU 顯存與載入的模型」看得到）。等空出來再跑，或先選一般模型。",
            "The model could not be loaded: the GPU machine's memory is most likely taken by other "
            "models or tests (see the home page's GPU panel). Try again when it frees up, or use a "
            "general model.",
        )
    )


def bench_table(rows: list[dict]) -> None:
    """Right / asked per model and dataset, as the smoke-test table; then every answer."""
    table = [summary_row(r) for r in med_vqa.summarize(rows)]
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    failed = [r for r in rows if med_vqa.load_failed(r.get("error") or "")]
    if failed:
        st.warning(tr(f"{len(failed)} 題出錯：", f"{len(failed)} errors: ") + failed[0]["error"])
        gpu_full_hint()
    with st.expander(tr(f"每一題（{len(rows)} 筆）", f"Every question ({len(rows)})")):
        detail = [detail_row(r) for r in rows]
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
    folder = runs_dir()
    files = sorted(folder.glob("*.jsonl"), reverse=True)[:30] if folder.exists() else []
    if not files:
        return
    label = tr(f"之前在平台上跑的結果（{len(files)} 次）", f"Earlier runs here ({len(files)})")
    with st.expander(label):
        f = st.selectbox(
            tr("哪一次", "Which run"), files, format_func=lambda p: p.stem, key="med_bench_past"
        )
        lines = f.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        if rows:
            bench_table(rows)
        st.caption(tr("存在：", "Saved in: ") + str(f))


def no_question_set() -> None:
    folder = med_vqa.data_dir()
    st.info(
        tr(
            f"這台伺服器沒有醫療題庫（{folder}）。題庫由 scripts/llm_eval/med_build.py 下載建立，"
            "不在 git 裡；GPU 主機上已經有，平台在那裡才能跑。",
            f"This server has no medical question set ({folder}). scripts/llm_eval/med_build.py "
            "downloads it (not in git); the GPU machine has it, so run it from the platform there.",
        )
    )


def estimate(models: list[str], qs: list[dict]) -> str:
    """How many answers, and how long by the smoke test's median seconds per question."""
    medians = {r["model"]: r["median_s"] for r in (load_bench() or {}).get("rows", [])}
    n = len(qs) * len(models)
    out = tr(f"共 {len(qs)} 題 × {len(models)} 個模型 = {n} 次。", f"{n} answers. ")
    known = [medians[m] for m in models if medians.get(m)]
    if models and len(known) == len(models):
        minutes = sum(known) * len(qs) / 60
        out += tr(
            f"依試跑的每題中位秒數估約 {minutes:.0f} 分鐘（LingSante 每題約 50 秒最慢）。",
            f"About {minutes:.0f} min by the smoke test (LingSante, ~50 s each, is slowest). ",
        )
    return out + tr(
        "GPU 主機上有排程測試在跑時，換醫療模型會互相拖慢。",
        "While a scheduled test runs on the GPU machine, switching medical models slows both.",
    )


def run_form(sizes: list[int]) -> tuple[list[str], int, list[dict]]:
    choices, router = model_choices()
    if router is None:
        url = med_vqa.med_url()
        st.caption(tr(f"醫療模型連不到（{url}），只能跑一般模型。", f"No medical models ({url})."))
    default = [m for m in ("lingshu-32b", "qwen3.8:27b") if m in choices]
    models = st.multiselect(
        tr("模型", "Models"), choices, default=default, key="med_bench_models",
        format_func=model_name,
    )  # fmt: skip
    c1, c2 = st.columns([1, 2])
    per = c1.selectbox(
        tr("每個資料集幾題", "Questions per dataset"), sizes,
        index=sizes.index(2) if 2 in sizes else 0, key="med_bench_per",
    )  # fmt: skip
    datasets = c2.multiselect(
        tr("資料集", "Datasets"), list(med_vqa.DATASETS), default=list(med_vqa.DATASETS),
        format_func=lambda d: tr(*med_vqa.DATASETS[d]), key="med_bench_sets",
    )  # fmt: skip
    return models, per, med_vqa.load_questions(per, datasets)


def start_run(models: list[str], per: int, qs: list[dict]) -> None:
    path = runs_dir() / f"{time.strftime('%Y%m%d-%H%M%S')}_{per}per.jsonl"
    ol, med = ollama_url(), med_vqa.med_url()
    job = jobs.Job(
        "med_bench",
        tr(f"醫療資料集測試 {len(models)} 個模型", f"Medical test, {len(models)} models"),
        "views/media.py",
        state={"rows": [], "file": str(path)},
    )
    jobs.start(job, lambda j: bench_work(j, qs, models, ol, med, path))
    st.session_state.med_bench_job = job.id
    st.rerun()


def run_result(job: jobs.Job) -> None:
    if job.error:
        st.error(job.error)
    stopped = job.status == "cancelled"
    st.caption(
        tr(
            f"{'已停止' if stopped else '完成'}，存在 {job.state['file']}",
            f"{'Stopped' if stopped else 'Done'}; saved in {job.state['file']}",
        )
    )
    if job.state["rows"]:
        bench_table(job.state["rows"])


def run_view() -> None:
    sizes = med_vqa.sizes()
    if not sizes:
        no_question_set()
        return
    st.caption(
        tr(
            "用試跑同一套題目（6 個公開醫療資料集，固定抽題）和同樣的計分，在平台上跑你選的模型。"
            "一個模型答完全部題目再換下一個（醫療模型一次只載入一個）。結果會存起來，下方可以再看。",
            "The smoke test's questions (six public medical datasets, a fixed sample) and scoring, "
            "on the models you choose. Each model answers every question before the next starts "
            "(one medical model is loaded at a time). Runs are saved and listed below.",
        )
    )
    models, per, qs = run_form(sizes)
    st.caption(estimate(models, qs))
    other = jobs.find("med_bench")
    busy = bool(other and other.running)
    if busy and other.id != st.session_state.get("med_bench_job"):
        st.caption(tr("已經有人在跑這項測試，跑完才能再開始。", "Someone is running this test."))
    if st.button(
        tr("開始測試", "Run the test"), type="primary", disabled=busy or not (models and qs)
    ):
        start_run(models, per, qs)
    job = jobs.get(st.session_state.get("med_bench_job"))
    if job and job.running:
        bench_live(job)
    elif job:
        run_result(job)
    past_runs()


def view() -> None:
    st.caption(
        tr(
            "同一張醫療影像、同一個問題，交給醫療專用模型和一般看圖模型，並排比較回答、對錯與速度；"
            "也可以在這裡跑 6 個醫療資料集的測試。研究用途，不能當診斷依據。",
            "The same medical image and question to medical and general vision models, side by "
            "side: answers, right or wrong, and speed; or run the six-dataset test from here. "
            "For research, not for diagnosis.",
        )
    )
    with st.expander(
        tr("測試結果：6 個醫療資料集（1,200 題與 300 題）", "Results: six medical datasets")
    ):
        bench_view()
    modes = {
        "one": tr(":material/image: 一張圖比較", ":material/image: One image"),
        "bench": tr(":material/science: 跑資料集測試", ":material/science: Run the dataset test"),
    }
    st.session_state.setdefault("med_mode", "one")
    mode = st.segmented_control(
        tr("要做什麼", "What to do"), list(modes), format_func=modes.get, **kept("med_mode")
    )
    if mode == "bench":
        run_view()
    else:
        try_view()
