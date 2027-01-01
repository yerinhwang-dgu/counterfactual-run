import re

ABSENT, MENTION, WHEN_UNSPECIFIED, ALWAYS = range(4)

STEP_NUMBER = re.compile(r"^[^\w\n]*(?:(?:step|workflow|phase|part|stage)\s*)?\d+\s*[.):\]](?=[\s*]|$)", re.I)
FIXED = re.compile(
    r"(?<!not )\balways (?:uses?|set|be|is|call|pass)\b|(?<!not )\bfixed (?:at|to|as)\b|: always\b", re.I)
EXAMPLE = re.compile(r"e\.g\.|for example|for instance|such as|\blike\b", re.I)
PAST = re.compile(
    r"\blast time\b|\bpreviously\b|\b(?:first|earlier|last|previous|example|original) (?:run|request|time|case)\b"
    r"|\bsample (?:run|request)\b|\b(?:used|seen) once\b|\bwe used\b|\bwas used\b|\bused in (?:the|that|this)\b"
    r"|\bearlier\b", re.I)
FALLBACK = re.compile(
    r"\botherwise\b|\bunless\b|\bdefault(?:s|ing|ed)?\b"
    r"|\b(?:if|when|where) (?:none|not|no|nothing|unstated|unspecified|unsure|omitted|missing|absent)\b"
    r"|\b(?:if|when|where) (?:\w+ ){1,5}?"
    r"(?:none|no|not|nothing|doesn't|don't|didn't|isn't|aren't|unstated|unspecified|missing|absent)\b", re.I)
SOFT = re.compile(
    r"e\.g\.|for example|for instance|such as|\bany\b|\banother\b|\bother\b|usually|typically|example|suggest"
    r"|if (?:it|they|both|available|possible)|or similar|optional|may (?:differ|vary|change)|can be changed|as needed"
    r"|to suit|prefer|\blike\b", re.I)


def locate(value):
    value = str(value)
    ending = r"(?!\d|\.\d|[A-Za-z]{4})" if value.isdigit() else r"(?![\w-])"
    return re.compile(rf"(?<![\w.-])({re.escape(value)}){ending}", re.I)


def split_lines(skill):
    return [STEP_NUMBER.sub("", line) for line in skill.split("\n")]


def surroundings(line, match):
    left, right = line[max(0, match.start() - 60):match.start()], line[match.end():match.end() + 45]
    argument = r"[,(]\s*(?=\w+\s*=)" if "=" in left[-3:] else r",\s*\w+\s*="
    left = re.split(r"[;)]\s|(?<!e\.g)(?<!i\.e)\.\s|" + argument, left)[-1]
    right = re.split(r";|\.\s|,\s*\w+\s*=|\)`?\"?\s*(?:,|\u2013|\u2014|-|:|\u2192|and\b)", right)[0]
    return f"{left} <> {right}"


def find_form(skill, value):
    strongest = ABSENT
    for line in split_lines(skill):
        for match in locate(value).finditer(line):
            sentence = re.split(r"(?<!e\.g)(?<!i\.e)[.;]\s", line[:match.start()])[-1]
            around = surroundings(line, match)
            if FIXED.search(around) and not EXAMPLE.search(around):
                form = ALWAYS
            elif PAST.search(around) or PAST.search(sentence):
                form = MENTION
            elif FALLBACK.search(around) or FALLBACK.search(sentence):
                form = WHEN_UNSPECIFIED
            else:
                form = MENTION if SOFT.search(around) else ALWAYS
            strongest = max(strongest, form)
    return strongest


def quote_places(skill, value):
    pattern, places = locate(value), []
    for line in split_lines(skill):
        if pattern.search(line):
            sentences = [s for s in re.split(r"(?<!e\.g\.)(?<!i\.e\.)(?<=[.;])\s+", line) if pattern.search(s)]
            places += [pattern.sub(r"<<\1>>", s.strip()) for s in sentences or [line]]
    return "\n".join(dict.fromkeys(places))


def read_word(reply, words):
    reply = re.sub(r"[*_`\"]", "", reply).strip()
    pattern = rf"(?<![A-Za-z])({'|'.join(words)})(?![A-Za-z])"
    first = re.match(pattern + r"[\s.:,)]*(?:\n|$)", reply, re.I)
    found = [first] if first else list(re.finditer(pattern, reply, re.I))
    return found[-1][1].upper() if found else None
