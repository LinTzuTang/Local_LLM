"""Medical image questions: ask medical and general vision models the same question about the same
image, and score answers against a reference.

Medical models run on the GPU machine behind one llama-server in router mode (it loads the requested
model on demand, one at a time): LOCAL_LLM_MED_URL, default http://127.0.0.1:11540. General models
are the platform's Ollama vision models. Each model uses its own sampling: LingSante as in its
card's evaluation, Lingshu its generation_config, MedGemma and Hulu-Med greedy as in their cards'
examples, Ollama models their Modelfile defaults with thinking on.

The six-dataset test (storage/med_eval, built by scripts/llm_eval/med_build.py; not in git, the
images keep their datasets' licences) can also run from the platform: load_questions picks N per
dataset, ask_question asks and scores one, summarize makes the table. The prompts and scoring are
the batch runner's (scripts/llm_eval/run_med_vqa.py), so both give comparable numbers.
"""

import base64
import json
import os
import re
import time
from pathlib import Path

import httpx

DEFAULT_URL = "http://127.0.0.1:11540"
MAX_TOKENS = 8192
PROJECT = Path(__file__).resolve().parents[2]
DATASETS = {  # id -> (zh, en) name, in the order of the results table
    "vqa-rad": ("VQA-RAD 放射", "VQA-RAD radiology"),
    "path-vqa": ("PathVQA 病理", "PathVQA pathology"),
    "slake-zh": ("SLAKE 中文", "SLAKE Chinese"),
    "medxpertqa": ("MedXpertQA 困難題", "MedXpertQA hard cases"),
    "pmc-vqa": ("PMC-VQA 論文圖", "PMC-VQA paper figures"),
    "omnimedvqa": ("OmniMedVQA 多種影像", "OmniMedVQA many modalities"),
}
FILES = {10: "questions.json", 50: "questions_50.json"}  # questions per dataset -> file

# id -> label, maker, size note, sampling (router models only)
MEDICAL = {
    "lingsante-3.1-air-vl": {
        "label": "LingSante 3.1 Air VL",
        "maker": "inclusionAI (Ant Group)",
        "size": "124B MoE, 5.5B active, Q4_K_M",
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    },
    "medgemma-27b": {
        "label": "MedGemma 27B",
        "maker": "Google",
        "size": "27B, Q4_K_M",
        "sampling": {"temperature": 0},
    },
    "lingshu-32b": {
        "label": "Lingshu 32B",
        "maker": "Alibaba DAMO",
        "size": "32B, Q4_K_M",
        "sampling": {"temperature": 0, "repeat_penalty": 1.05},
    },
    "hulu-med-flash-27b": {
        "label": "Hulu-Med Flash 27B",
        "maker": "Zhejiang University",
        "size": "27B, Q4_K_M",
        "sampling": {"temperature": 0},
    },
    "medgemma-1.5-4b": {
        "label": "MedGemma 1.5 4B",
        "maker": "Google",
        "size": "4B, Q4_K_M",
        "sampling": {"temperature": 0},
    },
}
GENERAL = {
    "gemma4:31b": {"label": "Gemma 4 31B", "maker": "Google", "size": "31B, Ollama 4-bit"},
    "qwen3.8:27b": {"label": "Qwen3.8 27B", "maker": "Alibaba Qwen", "size": "27B, Ollama 4-bit"},
    "qwen3.6:35b-a3b": {
        "label": "Qwen3.6 35B-A3B",
        "maker": "Alibaba Qwen",
        "size": "35B MoE, Ollama 4-bit",
    },
    "qwen4:35b-a3b": {
        "label": "Qwen4 35B-A3B",
        "maker": "Alibaba Qwen",
        "size": "35B MoE, Ollama 4-bit",
    },
}


def med_url() -> str:
    return os.getenv("LOCAL_LLM_MED_URL", DEFAULT_URL)


def is_medical(model: str) -> bool:
    return model in MEDICAL


def label(model: str) -> str:
    m = MEDICAL.get(model) or GENERAL.get(model)
    return m["label"] if m else model


def router_models(url: str | None = None) -> dict[str, str] | None:
    """{model id: load status} served by the medical router, or None when it cannot be reached."""
    try:
        r = httpx.get(f"{url or med_url()}/models", timeout=5)
        r.raise_for_status()
    except httpx.HTTPError:
        return None
    return {m["id"]: (m.get("status") or {}).get("value", "") for m in r.json().get("data", [])}


def prompt(question: str, options: dict | None = None, lang: str = "en") -> str:
    """Multiple choice ends with 'Answer: X'; other questions ask for a short answer."""
    if options:
        opts = "\n".join(f"{k}. {v}" for k, v in options.items())
        ask = "Answer with the letter of the best option. End with a line 'Answer: X'."
        return f"{question}\n\n{opts}\n\n{ask}"
    if lang == "zh":
        return f"{question}\n請根據圖片，用一個詞或簡短的一句話回答。"
    return f"{question}\nAnswer based on the image with a single word or a short phrase."


def mime(data: bytes) -> str:
    return "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"


def request(
    model: str, text: str, images: list[bytes], ollama: str, med: str | None = None
) -> tuple[str, dict]:
    """The URL and JSON body for one question (shown on the page as the API call)."""
    if is_medical(model):
        content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime(d)};base64,{base64.b64encode(d).decode()}"},
            }
            for d in images
        ]
        content.append({"type": "text", "text": text})
        body = {
            "model": model,
            "max_tokens": MAX_TOKENS,
            "messages": [{"role": "user", "content": content}],
            **MEDICAL[model]["sampling"],
        }
        return f"{med or med_url()}/v1/chat/completions", body
    body = {
        "model": model,
        "stream": False,
        "think": True,
        "keep_alive": "10m",
        "messages": [
            {
                "role": "user",
                "content": text,
                "images": [base64.b64encode(d).decode() for d in images],
            }
        ],
        "options": {"num_predict": MAX_TOKENS},
    }
    return f"{ollama}/api/chat", body


def ask(
    model: str,
    text: str,
    images: list[bytes],
    ollama: str,
    med: str | None = None,
    timeout: float = 1800,
) -> dict:
    """One question to one model: answer, thinking, seconds, output tokens, truncated."""
    url, body = request(model, text, images, ollama, med)
    start = time.perf_counter()
    r = httpx.post(url, json=body, timeout=timeout)
    raise_for(r)
    res = r.json()
    seconds = round(time.perf_counter() - start, 1)
    if is_medical(model):
        choice = res["choices"][0]
        msg = choice["message"]
        return {
            "answer": msg.get("content") or "",
            "thinking": msg.get("reasoning_content") or "",
            "seconds": seconds,
            "out_tokens": (res.get("usage") or {}).get("completion_tokens"),
            "truncated": choice.get("finish_reason") == "length",
        }
    msg = res["message"]
    return {
        "answer": msg.get("content", ""),
        "thinking": msg.get("thinking", ""),
        "seconds": seconds,
        "out_tokens": res.get("eval_count"),
        "truncated": res.get("done_reason") == "length",
    }


class ServerError(RuntimeError):
    """The model server's own error message, e.g. 'model name=lingshu-32b failed to load'."""


def raise_for(r: httpx.Response) -> None:
    """Raise with what the server said (llama-server {"error": {"message"}}, Ollama {"error"}),
    not only its status code: a plain '500' hid that the GPU had no room to load the model."""
    if r.status_code < 400:
        return
    try:
        err = r.json().get("error")
        said = err.get("message") if isinstance(err, dict) else err
    except (ValueError, AttributeError):
        said = None
    raise ServerError(f"HTTP {r.status_code}: {said or r.text[:200]}")


def load_failed(error: str) -> bool:
    """The router could not load the model, almost always because the GPU is full."""
    return "failed to load" in error


# -- scoring -------------------------------------------------------------------------------------

YES = {"yes", "是", "是的", "有", "對"}
NO = {"no", "不是", "否", "沒有", "不", "無"}


def norm(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).lower()
    s = re.sub(r"[\*`#]", "", s)
    return re.sub(r"[\s\.,，。!！?？:：;；\"'「」()（）—-]+", " ", s).strip()


def letter(answer: str) -> str | None:
    """The chosen option: the last \\boxed{X} (MedGemma 1.5's habit), else the last 'Answer: X',
    else a lone letter at the end."""
    found = re.findall(r"\\boxed\{\s*\(?([A-J])\)?\s*\}", answer)
    if found:
        return found[-1].upper()
    found = re.findall(r"(?:answer|答案)\s*(?:is)?\s*[:：]?\s*\(?([A-J])\b", answer, flags=re.I)
    if found:
        return found[-1].upper()
    found = re.findall(r"\b([A-J])[\.\)]", answer.strip()[-40:]) or re.findall(
        r"^\(?([A-J])\)?$", answer.strip()
    )
    return found[-1].upper() if found else None


def yes_no(answer: str) -> str | None:
    for w in norm(answer).split()[:3]:
        if w in YES or w.startswith("是"):
            return "yes"
        if w in NO or w.startswith(("不", "否", "沒")):
            return "no"
    return None


def correct(kind: str, reference: str, answer: str) -> bool:
    """choice: same letter; closed: same yes/no; open: the reference is in the answer (strict)."""
    if kind == "choice":
        return letter(answer) == reference
    if kind == "closed":
        return yes_no(answer) is not None and yes_no(answer) == yes_no(reference)
    ref, ans = norm(reference), norm(answer)
    return bool(ref) and (ref in ans or (len(ans) >= 2 and ans in ref))


# -- the six-dataset test ------------------------------------------------------------------------


def data_dir() -> Path:
    """The question set and its images: LOCAL_LLM_MED_DATA, default storage/med_eval."""
    return Path(os.getenv("LOCAL_LLM_MED_DATA") or PROJECT / "storage" / "med_eval")


def sizes(folder: Path | None = None) -> list[int]:
    """The questions-per-dataset choices this machine has: up to 10 from questions.json, 50 from
    questions_50.json (whose first 10 per dataset are the same questions)."""
    folder = folder or data_dir()
    out = [1, 2, 5, 10] if (folder / FILES[10]).exists() else []
    return out + [50] if (folder / FILES[50]).exists() else out


def load_questions(
    per_dataset: int, datasets: list[str] | None = None, folder: Path | None = None
) -> list[dict]:
    """The first `per_dataset` questions of each chosen dataset, in the file's order."""
    folder = folder or data_dir()
    try:
        qs = json.loads(
            (folder / FILES[10 if per_dataset <= 10 else 50]).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return []
    taken: dict[str, int] = {}
    out = []
    for q in qs:
        if (datasets is None or q["dataset"] in datasets) and taken.get(
            q["dataset"], 0
        ) < per_dataset:
            taken[q["dataset"]] = taken.get(q["dataset"], 0) + 1
            out.append(q)
    return out


def ask_question(
    q: dict, model: str, ollama: str, med: str | None = None, folder: Path | None = None
) -> dict:
    """One question of the test, asked and scored as the batch runner does."""
    folder = folder or data_dir()
    images = [(folder / p).read_bytes() for p in q["images"]]
    r = ask(
        model, prompt(q["question"], q.get("options"), q.get("lang", "en")), images, ollama, med
    )
    r["correct"] = correct(q["type"], q["answer"], r["answer"])
    return r


def summarize(rows: list[dict]) -> list[dict]:
    """Per model (in the order first seen): questions, right, errors, cut off, median seconds and
    [right, asked] per dataset."""
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    out = []
    for model, rs in by_model.items():
        secs = sorted(r["seconds"] for r in rs if r.get("seconds") is not None)
        by_ds: dict[str, list[int]] = {}
        for r in rs:
            cell = by_ds.setdefault(r["dataset"], [0, 0])
            cell[0] += bool(r.get("correct"))
            cell[1] += 1
        out.append(
            {
                "model": model,
                "n": len(rs),
                "correct": sum(bool(r.get("correct")) for r in rs),
                "errors": sum("error" in r for r in rs),
                "truncated": sum(bool(r.get("truncated")) for r in rs),
                "median_s": secs[len(secs) // 2] if secs else None,
                "by_dataset": by_ds,
            }
        )
    return out
