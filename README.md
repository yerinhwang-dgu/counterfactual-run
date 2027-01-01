# Counterfactual runs for LLM agent skills

Code and data for "Separating essential from incidental tool argument values in LLM agent skills via counterfactual runs".

An LLM that turns a successful run into a skill often writes a value that the agent merely happened to choose as an instruction. A counterfactual run carries out a request of the same kind once more with other values before the skill is written. This repository contains the tasks, the prompts, and the code that writes the skills, lets models follow them, and computes the measures in the paper. Model outputs are not included.

## Contents

| Path | Content |
| --- | --- |
| `data/tasks.jsonl` | 60 tool-calling tasks in five domains |
| `configs/models.json` | Settings of the 24 model configurations |
| `src/prompts.py` | Prompts |
| `src/world.py` | Simulated tools and scripted runs |
| `src/client.py` | Model calls |
| `src/run.py` | Stages of the experiment |
| `src/skill.py` | Detection of the form in which a skill gives a value |
| `src/evaluate.py` | Measures and bootstrap intervals |

Each task leaves three arguments unspecified, a `choice` among the four `options`, a `number`, and a `label`. `A` and `B` are the values of the two paired runs. An option with an `error` is refused by the tool. The sentence in `larger` asks for a number of at least `limit`, which the number in `A` does not reach, and the sentence in `smaller` asks for a number of at most `limit`, which the number in `B` exceeds. The first five `requests` belong to the runs that a writer sees, and the last two are the new requests. `subset` marks the 28 tasks on which GPT-6.2 Sol wrote skills in the six other ways.

The paper averages results within each model `family` and then over families, separately for each `group`.

## Setup

The code was tested with Python 3.12.

```
pip install -r requirements.txt
```

Configurations with `"api": "vllm"` need a local server. We used vLLM 0.10.1.

```
vllm serve Qwen/Qwen3-32B --max-model-len 16384 --enable-prefix-caching --seed 0
```

Mistral Small 3.2 also needs `--tokenizer-mode mistral --config-format mistral --load-format mistral`. The other configurations read `OPENROUTER_API_KEY` or `ANTHROPIC_API_KEY`.

## Usage

```
python src/run.py <stage> <model> --base-url http://localhost:8000/v1
```

Run the stages in the order below. Finish a stage for all of its models before the next one, because later stages read the earlier replies. The names of the models are in `configs/models.json`, and the groups in the table are defined in `src/data.py`.

| Stage | Models | Purpose |
| --- | --- | --- |
| `own_runs` | `OWN_RUN_MODELS` | Runs that the model carries out itself without a skill |
| `need` | all | Judged need of each value in the runs |
| `skills` | all | Skills from one run, from repeated runs, and in the six other ways |
| `skill_only` | `LOCAL_MODELS` | Judged need of each value from the skill alone |
| `judgments` | `JUDGE` | Whether a skill gives a value or only mentions it |
| `follow` | `REPEATED_RUN_MODELS` | New requests carried out without a skill and with the skills |

Replies are saved in `outputs/<model>/<stage>.jsonl`. A stopped run continues where it ended. To compute the measures, run

```
python src/evaluate.py skills llama-3.3-70b
python src/evaluate.py errors llama-3.1-8b
```

The first command prints the constraint rate and the other measures of one writer for every way and version. In the `incidental` version, the tool descriptions say nothing about the values. In the `essential` version they say that other values are refused, and in the `any_value` version that any value works. The measures average the number and the label, and in the `essential` version all three arguments.

The second command prints the rate of unsuitable values and the added errors of one follower, and how its requests ended. A request counts as finished if all tools that do a part of the work were called without an error and no date or name from another request was entered.

With `--subset`, only the 28 tasks of GPT-6.2 Sol are used.
