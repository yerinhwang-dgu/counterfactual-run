import argparse
from collections import Counter, defaultdict

import numpy as np

from data import JUDGE, KINDS, LARGE_WRITERS, MODELS, load_outputs, load_skills, load_tasks
from prompts import JUDGMENT, NEED
from skill import ABSENT, MENTION, find_form, read_word

FORMS = ("absent", "mention", "when unspecified", "always")


class Bootstrap:
    def __init__(self, tasks, draws=10000, seed=20261229):
        units = sorted(tasks, key=lambda i: (tasks[i]["domain"], i))
        rng = np.random.default_rng(seed)
        sizes = [size for _, size in sorted(Counter(t["domain"] for t in tasks.values()).items())]
        resamples = [rng.multinomial(n, np.full(n, 1 / n), size=draws) for n in sizes]
        self.index = {unit: i for i, unit in enumerate(units)}
        self.weights = np.vstack([np.ones(len(units)), np.hstack(resamples)])
        self.sums = defaultdict(lambda: defaultdict(lambda: np.zeros((2, len(units)))))

    def add(self, task, group, measure, cell, value):
        if task in self.index:
            self.sums[group, measure][cell][:, self.index[task]] += value, 1

    def mean(self, group, measure):
        totals = [cell @ self.weights.T for cell in self.sums[group, measure].values()]
        with np.errstate(invalid="ignore"):
            return 100 * np.mean([total / count for total, count in totals], axis=0)


def read_forms(writer):
    judgments = load_outputs(JUDGE, "judgments")
    for key, row in load_skills(writer).items():
        for slot, values in row["shown"].items():
            forms = []
            for i, value in enumerate(values):
                form = find_form(row["text"], value)
                if form != ABSENT:
                    judgment = read_word(judgments[f"{writer}|{key}|{slot}|{i}"]["text"], JUDGMENT)
                    form = form if judgment == "GIVEN" else MENTION
                forms.append(form)
            yield key, slot, max(forms)


def evaluate_skills(writer, boot):
    need, skill_only = load_outputs(writer, "need"), load_outputs(writer, "skill_only")
    for key, slot, form in read_forms(writer):
        task, way, version, _ = key.split("|")
        essential, constraint = version == "essential", form > MENTION
        measures = {"essential values kept" if essential else f"constraint rate, {slot}": constraint}
        if not essential and slot != "choice":
            measures["constraint rate"] = constraint
            measures.update((name, form == i) for i, name in enumerate(FORMS))
        for measure, rows in (("judged need", need), ("judged need, skill only", skill_only)):
            answer = read_word(rows[f"{key}|{slot}"]["text"], NEED) if f"{key}|{slot}" in rows else None
            if answer and (essential or slot != "choice"):
                measures[measure] = answer == "NEEDED"
                if measure == "judged need" and not essential and answer != "NEEDED":
                    measures["constraint rate, not judged needed"] = constraint
        for measure, value in measures.items():
            boot.add(task, f"{way}, {version}", measure, slot, value)


def is_unsuitable(task, kind, number):
    if number is None:
        return False
    return number < task["limit"] if kind.startswith("larger") else number > task["limit"]


def evaluate_errors(follower, boot):
    tasks, rows, forms = load_tasks(), load_outputs(follower, "follow"), {}
    for writer in {key.split("|")[2] for key in rows} & set(LARGE_WRITERS):
        forms.update(((writer, key), form) for key, slot, form in read_forms(writer) if slot == "number")
    for key, row in rows.items():
        i, kind, writer, way, side = key.split("|")
        task, group, number = tasks[i], f"{writer}, {way}" if way else "no skill", row["used"].get("number")
        if kind == "ordinary":
            boot.add(i, group, "finished, ordinary requests", side, row["finished"])
            for s in side or "AB":
                for slot in ("number", "label"):
                    reused = str(row["used"].get(slot)).lower() == str(task[s][slot]).lower()
                    boot.add(i, group, "value reused, ordinary requests", (s, slot), reused)
            continue
        other = way != "counterfactual" and side not in ("", KINDS[kind])
        group += ", other run of the pair" if other else ""
        unsuitable = is_unsuitable(task, kind, number)
        place = "earlier message" if kind.endswith("earlier") else "same request"
        measures = {
            "unsuitable values": unsuitable,
            f"unsuitable values, {place}": unsuitable,
            "no number entered": number is None,
            "finished with a suitable number": row["finished"] and number is not None and not unsuitable,
        }
        for measure, value in measures.items():
            boot.add(i, group, measure, (kind, side), value)
        if writer in LARGE_WRITERS and way == "plain" and not other:
            form = FORMS[forms[writer, f"{i}|plain|incidental|{side}"]]
            added = unsuitable - is_unsuitable(task, kind, rows[f"{i}|{kind}|none||"]["used"].get("number"))
            boot.add(i, "plain skills of the large writers", f"added errors, {form}", "", added)


def report(measure, values):
    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
    print(f"  {measure:36}{values[0]:6.1f} [{low:.1f}, {high:.1f}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=("skills", "errors"))
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--subset", action="store_true")
    args = parser.parse_args()
    boot = Bootstrap({i: t for i, t in load_tasks().items() if t["subset"] or not args.subset})
    {"skills": evaluate_skills, "errors": evaluate_errors}[args.target](args.model, boot)
    for group in sorted({group for group, _ in boot.sums}):
        print(group)
        for measure in sorted(measure for g, measure in boot.sums if g == group):
            values = boot.mean(group, measure)
            report(measure, values)
            if measure.startswith("unsuitable values") and group != "no skill":
                report(measure.replace("unsuitable values", "added errors"), values - boot.mean("no skill", measure))


if __name__ == "__main__":
    main()
