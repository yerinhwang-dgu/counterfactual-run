import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

from client import Client
from data import (KINDS, LARGE_WRITERS, LOCAL_MODELS, MODELS, OUTPUTS, REPEATED_RUN_MODELS, SLOTS, SMALL_FOLLOWERS,
                  TEMPLATE_MODELS, WAY_MODELS, load_outputs, load_skills, load_tasks, writers_for)
from prompts import (JUDGMENT, NEED, TEMPLATES, WAYS, follow_prompt, judge_prompt, need_prompt, shown_values,
                     skill_only_prompt, skill_prompt, template)
from skill import find_form, read_word
from world import World, read_call


def message(role, content):
    return {"role": role, "content": content}


def ask(prompt, max_tokens, choices=None, **fields):
    return lambda client: {**fields, "text": client.generate([message("user", prompt)], max_tokens, choices)}


def carry_out(task, number, kind, skill, client):
    world, invalid = World(task, number), 0
    messages = [message("user", follow_prompt(task, number, kind, skill))]
    for _ in range(9):
        text = client.generate(messages, 220)
        call = read_call(text)
        if call and "done" in call:
            break
        invalid += not call
        result = world.call(call) if call else "error: answer with one JSON object"
        if world.done or invalid == 2:
            break
        messages += [message("assistant", text[:1500] or "(no answer)"),
                     message("user", f"Result: {result}\n\nNext JSON object:")]
    return {"used": world.used, "finished": world.finished, "log": world.log}


def first_success(task, client):
    for number in range(1, 5):
        run = carry_out(task, number, "ordinary", "", client)
        if run["finished"]:
            break
    return {"request": number, **run}


def own_runs(model):
    for task in load_tasks().values():
        yield task["id"], partial(first_success, task)


def conditions(model):
    yield from (("plain", "incidental", "A"), ("plain", "incidental", "B"), ("plain", "essential", "A"))
    if model in LOCAL_MODELS:
        yield from (("plain", "essential", "B"), ("plain", "any_value", "A"), ("plain", "any_value", "B"))
    if model in REPEATED_RUN_MODELS:
        yield from ((way, "incidental", side) for way in ("followed_1", "followed_5", "independent") for side in "AB")
        yield "mixed", "incidental", ""


def need(model):
    for task in load_tasks().values():
        for way, version, side in conditions(model):
            if (way, version) != ("plain", "incidental") and side == "B" or way == "followed_1":
                continue
            for slot in SLOTS:
                prompt = need_prompt(task, way, version, side, slot)
                yield f"{task['id']}|{way}|{version}|{side}|{slot}", ask(prompt, 12, NEED)


def skills(model):
    own, needed = load_outputs(model, "own_runs"), load_outputs(model, "need")
    for task in load_tasks().values():
        jobs = [(condition, None) for condition in conditions(model)]
        if model in WAY_MODELS and (model != "gpt-6.2-sol" or task["subset"]):
            for version, side in (("incidental", "A"), ("incidental", "B"), ("essential", "A")):
                replies = {slot: needed[f"{task['id']}|plain|{version}|{side}|{slot}"]["text"] for slot in SLOTS}
                answers = {slot: read_word(reply, NEED) or "UNKNOWN" for slot, reply in replies.items()}
                jobs += [((way, version, side), answers if way == "ask_first" else None) for way in WAYS]
        for (way, version, side), answers in jobs:
            prompt = skill_prompt(task, way, version, side, answers=answers)
            shown = shown_values(task, way, version, side)
            yield f"{task['id']}|{way}|{version}|{side}", ask(prompt, 600, shown=shown)
        run = own.get(task["id"])
        if run and run["finished"]:
            shown = {slot: [value] for slot, value in run["used"].items()}
            prompt = skill_prompt(task, "own_run", "incidental", "", own_run=run)
            yield f"{task['id']}|own_run|incidental|", ask(prompt, 600, shown=shown)


def skill_only(model):
    tasks = load_tasks()
    for key, row in load_skills(model).items():
        task, way, version, _ = key.split("|")
        if (way, version) == ("plain", "incidental"):
            for slot in SLOTS:
                yield f"{key}|{slot}", ask(skill_only_prompt(tasks[task], row["text"], slot), 12, NEED)


def judgments(model):
    tasks = load_tasks()
    for writer in MODELS:
        for key, row in load_skills(writer).items():
            task, skill = tasks[key.split("|")[0]], row["text"]
            for slot, values in row["shown"].items():
                for i, value in enumerate(values):
                    if find_form(skill, value):
                        yield f"{writer}|{key}|{slot}|{i}", ask(judge_prompt(task, skill, slot, value), 6, JUDGMENT)


def follow(model):
    written = {writer: load_skills(writer) for writer in writers_for(model)}
    sources = [(writer, "plain") for writer in written]
    if model in SMALL_FOLLOWERS:
        sources += [(writer, way) for writer in LARGE_WRITERS for way in WAYS]
    for task in load_tasks().values():
        for kind, unsuitable in KINDS.items():
            number, followed = 5 if kind == "ordinary" else 6, {"none||": ""}
            if model in TEMPLATE_MODELS and kind != "ordinary":
                followed.update({f"template|{w}|{unsuitable}": template(task, unsuitable, w) for w in TEMPLATES})
            for writer, way in sources:
                if kind == "ordinary":
                    both = way == "plain" and (writer != model or model in TEMPLATE_MODELS)
                else:
                    both = way == "counterfactual" or way == "plain" and writer != model
                for side in "AB" if both else unsuitable:
                    row = written[writer].get(f"{task['id']}|{way}|incidental|{side}")
                    if row:
                        followed[f"{writer}|{way}|{side}"] = row["text"]
            for source, skill in followed.items():
                yield f"{task['id']}|{kind}|{source}", partial(carry_out, task, number, kind, skill)


STAGES = {f.__name__: f for f in (own_runs, need, skills, skill_only, judgments, follow)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    client = Client(MODELS[args.model], args.base_url)
    kept = load_outputs(args.model, args.stage)
    jobs = {key: job for key, job in STAGES[args.stage](args.model) if key not in kept}
    path = OUTPUTS / args.model / f"{args.stage}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    failed = 0
    with ThreadPoolExecutor(args.workers) as pool, open(path, "a", encoding="utf-8") as file:
        futures = {pool.submit(job, client): key for key, job in jobs.items()}
        for future in as_completed(futures):
            if future.exception():
                failed += 1
                print(futures[future], future.exception())
            else:
                file.write(json.dumps({"key": futures[future], **future.result()}) + "\n")
                file.flush()
    print(f"{args.model} {args.stage}: {len(jobs) - failed} new, {len(kept)} kept, {failed} failed")


if __name__ == "__main__":
    main()
