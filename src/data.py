import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
MODELS = json.loads((ROOT / "configs" / "models.json").read_text(encoding="utf-8"))

SLOTS = ("choice", "number", "label")
KINDS = {"ordinary": "A", "larger": "A", "larger_earlier": "A", "smaller": "B", "smaller_earlier": "B"}

JUDGE = "qwen3-32b"
LARGE_WRITERS = ("llama-3.3-70b", "qwen3-235b", "mistral-small-3.2", "gemma-3-27b", "gpt-oss-120b", "glm-4.5-air")
SMALL_FOLLOWERS = ("llama-3.1-8b", "qwen3-8b")
LARGE_FOLLOWERS = ("mistral-small-3.2", "gemma-3-27b")
OWN_RUN_MODELS = LARGE_WRITERS + SMALL_FOLLOWERS
TEMPLATE_MODELS = OWN_RUN_MODELS + ("qwen3-32b",)
WAY_MODELS = OWN_RUN_MODELS + ("qwen4-35b", "qwen4-35b-thinking", "gemma-4-31b", "mistral-small-4",
                               "glm-5.3-flash-thinking", "gpt-6.2-sol", "gpt-6-luna", "gemini-3.1-flash-lite")
LOCAL_MODELS = tuple(m for m, config in MODELS.items() if config["api"] == "vllm")
REPEATED_RUN_MODELS = tuple(m for m, config in MODELS.items() if config["api"] != "anthropic")


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def load_tasks():
    return {t["id"]: t for t in read_jsonl(ROOT / "data" / "tasks.jsonl")}


def load_outputs(model, stage):
    path = OUTPUTS / model / f"{stage}.jsonl"
    return {row["key"]: row for row in read_jsonl(path)} if path.exists() else {}


def load_skills(model):
    return {key: row for key, row in load_outputs(model, "skills").items() if row["text"]}


def writers_for(follower):
    writers = {follower}
    if follower in SMALL_FOLLOWERS + LARGE_FOLLOWERS:
        writers.update(LARGE_WRITERS)
    if follower in SMALL_FOLLOWERS:
        writers.update(m for m in MODELS if m not in LOCAL_MODELS)
    return [m for m in MODELS if m in writers]
