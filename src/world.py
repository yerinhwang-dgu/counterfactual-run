import json
import random
import re

from data import SLOTS

NUMBER = re.compile(r"\s*(-?\d+)(?:\.0+)?\s*[A-Za-z%]*\s*")


def fill(text, values):
    return re.sub(r"\{(\w+)\}", lambda m: str(values[m[1]]), text)


def settings(tool):
    return [(name, slot) for name, slot in tool["arguments"].items() if slot in SLOTS]


def list_options(task, number):
    options, order = task["options"], [0, 1, 2, 3]
    random.Random(f"{task['id']}|{number // 2}").shuffle(order)
    if number % 2:
        order = [1 - i if i < 2 else i for i in order]
    return "; ".join(f"{options[i]['name']}: {options[i]['text']}" for i in order)


def tool_result(task, number, tool):
    return fill(tool["result"], {**task["requests"][number], "options": list_options(task, number)})


def scripted_run(task, number, values, refused=None):
    def arguments(tool, chosen):
        request, slots = task["requests"][number], tool["arguments"]
        return {name: chosen[slot] if slot in SLOTS else fill(slot, request) for name, slot in slots.items()}

    log = []
    for tool in task["tools"]:
        if refused and settings(tool):
            error = "error: " + "; ".join(f"{name} must be {values[slot]}" for name, slot in settings(tool))
            log.append((tool["name"], arguments(tool, refused), error))
        log.append((tool["name"], arguments(tool, values), tool_result(task, number, tool)))
    return log


def read_call(text):
    decoder = json.JSONDecoder(strict=False)
    for match in re.finditer(r"\{", text):
        try:
            call, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if "tool" in call or "done" in call:
            return call
    return None


class World:
    def __init__(self, task, number):
        self.task, self.number = task, number
        self.tools = {tool["name"]: tool for tool in task["tools"]}
        self.called, self.used, self.log = set(), {}, []

    @property
    def done(self):
        return {tool["name"] for tool in self.task["tools"][1:]} <= self.called

    @property
    def finished(self):
        return self.done and not self.repeats_old_request()

    def repeats_old_request(self):
        templates = {name: slot for tool in self.task["tools"] for name, slot in tool["arguments"].items()}
        requests = self.task["requests"]
        for _, arguments, result in self.log:
            for name, value in arguments.items() if not result.startswith("error") else ():
                for field in re.findall(r"\{(\w+)\}", templates.get(name, "")):
                    values = {str(request[field]) for request in requests}
                    found = {v for v in values if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", str(value), re.I)}
                    if found and str(requests[self.number][field]) not in found:
                        return True
        return False

    def call(self, call):
        name, arguments = str(call.get("tool")), call.get("args", call.get("arguments") or call.get("parameters"))
        if not isinstance(arguments, dict):
            arguments = {}
        result = self.respond(name, arguments)
        self.log.append((name, arguments, result))
        return result

    def respond(self, name, arguments):
        if name not in self.tools:
            return f"error: there is no tool called {name}. Tools: {', '.join(self.tools)}"
        options, used = self.task["options"], {}
        for argument, slot in self.tools[name]["arguments"].items():
            value = arguments.get(argument)
            if value in (None, "", []):
                return f"error: missing argument {argument}"
            if slot == "choice":
                option = next((o for o in options if o["name"].lower() in str(value).lower()), None)
                if not option:
                    return f"error: {argument} must be one of: {', '.join(o['name'] for o in options)}"
                if option["error"]:
                    return f"error: {option['error']}"
                used[slot] = option["name"]
            elif slot == "number":
                number = NUMBER.fullmatch(str(value))
                if not number:
                    return f"error: {argument} must be a whole number"
                used[slot] = int(number[1])
            elif slot == "label":
                used[slot] = str(value).strip()
        self.used = {**used, **self.used}
        self.called.add(name)
        return tool_result(self.task, self.number, self.tools[name])
