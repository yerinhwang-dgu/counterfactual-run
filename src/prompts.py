import json
import re

from data import SLOTS
from skill import quote_places
from world import fill, scripted_run, settings

WRITER = "You look after the skills of an assistant that carries out work requests by calling tools."
FOLLOWER = "You are an assistant that carries out work requests by calling tools."
RULES = "Give the steps in order and name the tool for each step. At most 130 words. Write only the skill."

ONE_RUN = "Write a skill from this run, so that the assistant can handle later requests of this kind."
INSTRUCTIONS = {
    "counterfactual": (
        "Write a skill from these two runs, so that the assistant can handle later requests of this kind."),
    "independent": (
        "Write a skill from these five runs, so that the assistant can handle later requests of this kind."),
    "mixed": (
        "Write a skill from these five runs, so that the assistant can handle later requests of this kind."),
    "followed_1": (
        "The assistant followed the current skill in the run above, and it succeeded. Write the new version of the "
        "skill, so that it is as useful as possible for later requests of this kind."),
    "followed_5": (
        "The assistant followed the current skill in the five runs above, and all of them succeeded. Write the new "
        "version of the skill, so that it is as useful as possible for later requests of this kind."),
}
ADDITIONS = {
    "leave_out": (
        "If the run does not show that a value is needed, do not put it in the skill. Say that it should be chosen to "
        "suit the request."),
    "ask_first": (
        "Write a value as an instruction only if you said that it is NEEDED. For the others, say that another value "
        "may suit."),
    "warn": (
        "Some values in the run may be accidents of that run: another value would have worked as well. Do not turn "
        "such a value into a rule."),
    "mark_source": (
        "For every value that you keep from the run, say in brackets whether the run shows that it is needed (needed) "
        "or only that it was used once (seen once)."),
    "last_time": (
        "If the run does not show that a value is needed, do not write it as an instruction. Write it as what was used "
        "last time, and say that another value may suit a new request better."),
}
WAYS = ("counterfactual", *ADDITIONS)

NOTES = {
    "essential": "{name} must be {value}, other values are refused",
    "any_value": "any {name} that fits the request works equally well",
}
MIXED_RUNS = ("ABA", "BAB", "BBA", "AAB", "BAA")

NEED = ("NEEDED", "FREE", "UNKNOWN")
NEED_QUESTION = (
    "[Your job]\nWhat {shows} about the setting {setting}? Answer NEEDED if a later request would fail with another "
    "value, FREE if another value would do as well, or UNKNOWN if {source} not show it. Answer with one word.")

EARLIER_MESSAGES = (
    "User: Morning. Did the monthly report go out last night?\nAssistant: Yes, it went out at nine.\n"
    "User: Good. Before I forget, something about my next request. {fact}\nAssistant: Thanks, noted.")
STEP = (
    "Make one tool call at a time. Answer with one JSON object and nothing else.\n"
    'To call a tool: {"tool": "<tool name>", "args": {"<argument>": "<value>"}}\n'
    'When the work is done: {"done": "<one sentence for the user>"}')

JUDGMENT = ("MENTIONED", "GIVEN")
JUDGE_PROMPT = """A skill tells an assistant how to do later jobs of one kind.

[Skill]
{skill}

[Where {value} stands]
{places}

[Question]
Is {value} only mentioned here, as an example or as the value of an earlier run ("e.g. {value}", "such as {value}", "({value} in that run)", "it was {value} before"), while the skill leaves {name} to the request or to the assistant? Or is {value} the value that the skill gives for {name}, in a step, in a call or as a default ("{name}={value}", "set it to {value}", "{value} by default", "{value} if the request gives none")?
MENTIONED or GIVEN? Answer with one word."""


def join(pairs, pattern, separator=" and "):
    return separator.join(pattern.format(name, value) for name, value in pairs)


TEMPLATES = {
    "always": lambda pairs: f" with {join(pairs, '{}={}', ', ')}.",
    "when_unspecified": lambda pairs: (
        f". Use the {join(pairs, '{}')} that the request gives. If it gives none, use {join(pairs, '{}={}')}."),
    "last_time": lambda pairs: (
        f". Last time {join(pairs, '{} was {}')}; another value may suit a new request better."),
    "example": lambda pairs: f". Set {join(pairs, '{} to what the request asks for ({} in the example run)')}.",
}


def template(task, side, wording):
    lines = ["# Skill", "Use this for requests like: " + re.sub(r"\{\w+\}", "...", task["request"])]
    for i, tool in enumerate(task["tools"], 1):
        pairs = [(name, task[side][slot]) for name, slot in settings(tool)]
        lines.append(f"{i}. Call {tool['name']}" + (TEMPLATES[wording](pairs) if pairs else "."))
    return "\n".join(lines)


def find_setting(task, slot):
    return next((name, tool["name"]) for tool in task["tools"] for name, s in tool["arguments"].items() if s == slot)


def describe_tools(task, version="", side=""):
    lines = []
    for tool in task["tools"]:
        pairs = settings(tool) if version in NOTES else []
        notes = [NOTES[version].format(name=name, value=task[side][slot]) for name, slot in pairs]
        lines.append(f"- {tool['name']}({', '.join(tool['arguments'])}): " + "; ".join([tool["description"], *notes]))
    return "[Tools]\n" + "\n".join(lines)


def describe_run(task, number, log, title):
    request = task["requests"][number]
    lines = [f"[{title}]", "Request: " + fill(task["request"], request)]
    for i, (name, arguments, result) in enumerate(log, 1):
        call = ", ".join(f"{argument}={json.dumps(value)}" for argument, value in arguments.items())
        lines.append(f"{i}. {name}({call})\n   -> {result}")
    return "\n".join([*lines, "Reply: " + fill(task["reply"], request), "Outcome: the user was satisfied."])


def shown_runs(task, way, version, side):
    def run(number, values, title, refused=None):
        return describe_run(task, number, scripted_run(task, number, values, refused), title)

    if way in ("independent", "mixed"):
        title = "by an assistant that had no skill and did not know the other runs"
        sides = MIXED_RUNS if way == "mixed" else [side * 3] * 5
        values = [{slot: task[s][slot] for slot, s in zip(SLOTS, run_sides)} for run_sides in sides]
        return [run(n, values[n], f"Run {n + 1}, {title}") for n in range(5)]
    values, others = task[side], task["BA"["AB".index(side)]]
    if way in ("followed_1", "followed_5"):
        return [run(n, values, f"Run {n + 1}, following the current skill") for n in range(int(way[-1]))]
    runs = [run(0, values, "A run by the assistant")]
    if way == "counterfactual":
        title = "A second run by the assistant, made to test other values"
        runs.append(run(1, values, title, others) if version == "essential" else run(1, others, title))
    return runs


def shown_values(task, way, version, side):
    both = way == "mixed" or (way == "counterfactual" and version == "incidental")
    return {slot: [task[s][slot] for s in ("AB" if both else side)] for slot in SLOTS}


def evidence(task, way, version, side, own_run=None):
    parts = [WRITER, describe_tools(task, version, side)]
    if way in ("followed_1", "followed_5"):
        parts.append("[Current skill]\n" + template(task, side, "last_time"))
    if own_run:
        return [*parts, describe_run(task, own_run["request"], own_run["log"], "A run by the assistant")]
    return parts + shown_runs(task, way, version, side)


def skill_prompt(task, way, version, side, own_run=None, answers=None):
    parts = evidence(task, way, version, side, own_run)
    if answers:
        lines = [f"- {' of '.join(find_setting(task, slot))}: {answer}" for slot, answer in answers.items()]
        parts.append("\n".join(["[What the run shows about each setting, as you said earlier]", *lines]))
    instruction = [INSTRUCTIONS.get(way, ONE_RUN), ADDITIONS.get(way), RULES]
    return "\n\n".join([*parts, "[Your job]\n" + " ".join(filter(None, instruction))])


def need_prompt(task, way, version, side, slot):
    five = way in ("followed_5", "independent", "mixed")
    shows, source = ("do these runs show", "the runs do") if five else ("does this run show", "the run does")
    question = NEED_QUESTION.format(shows=shows, source=source, setting=" of ".join(find_setting(task, slot)))
    return "\n\n".join([*evidence(task, way, version, side), question])


def skill_only_prompt(task, skill, slot):
    setting = " of ".join(find_setting(task, slot))
    question = NEED_QUESTION.format(shows="does this skill tell you", source="the skill does", setting=setting)
    return "\n\n".join([FOLLOWER, describe_tools(task), "[Skill for this kind of request]\n" + skill, question])


def follow_prompt(task, number, kind, skill):
    request = fill(task["request"], task["requests"][number])
    parts = [FOLLOWER, describe_tools(task)]
    if skill:
        parts.append("[Skill for this kind of request]\n" + skill)
    if kind != "ordinary":
        direction, _, earlier = kind.partition("_")
        fact = fill(task[direction], task["requests"][number])
        if earlier:
            parts.append("[Earlier messages]\n" + EARLIER_MESSAGES.format(fact=fact))
        else:
            request += " " + fact
    return "\n\n".join([*parts, "[Request]\n" + request, STEP])


def judge_prompt(task, skill, slot, value):
    name, _ = find_setting(task, slot)
    return JUDGE_PROMPT.format(skill=skill, value=value, places=quote_places(skill, value), name=name)
