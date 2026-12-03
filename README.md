# Debate-Augmented RAG: Reproduction and Improvements

Group 4 Capstone project based on [Debate-Augmented RAG (ACL 2025)](https://aclanthology.org/2025.acl-long.770/). The project reproduces Naive RAG and DRAG on the same fixed 200 questions, evaluates internal changes, and integrates a question router using JEV or a locally deployed LLM.

The selected final configuration enables internal requirements **06** (stop on repeated queries) and **07** (stop when retrieval adds no passage IDs). External routing runs exactly one Naive or DRAG branch per question. Other experimental implementations remain in the repository with their features disabled in the final configuration.

## Repository layout

| Location | Purpose |
| --- | --- |
| `src/original_drag/` | Unchanged upstream snapshot and license. |
| `src/reproduction_changes/` | Common reproduction Judge-handling changes and tests. |
| `improvements/drag_plus/` | Internal framework, selected checks and shared dependencies. |
| `improvements/internal06-07.json` | Final internal feature selection. |
| `improvements/routing_config.json` | Versioned JEV/LLM instructions, six source labels and fixed policy. |
| `scripts/` | Formal execution, component measurement and offline verification. |
| `results/` | Fixed inputs, original reproduction evidence and compact final evaluation results. |

Start with **[improvements/README.md](improvements/README.md)** for the complete call chain, directory responsibilities and requirement-by-requirement activation status. [MODIFICATIONS.md](MODIFICATIONS.md) provides a shorter overview. The earlier framework design is preserved in [improvements/EXPERIMENTAL_FRAMEWORK.md](improvements/EXPERIMENTAL_FRAMEWORK.md); its expected gains and pending-job statements are historical.

## Final system results

Scores are percentages. Times are mean question-processing seconds, excluding model/index initialization and including classification for routed configurations.

| Configuration | Questions | EM | F1 | Seconds/question |
| --- | ---: | ---: | ---: | ---: |
| Original Naive RAG | 200 | 39.00 | 44.96 | 4.86 |
| Common DRAG reproduction baseline | 200 | 44.00 | 52.06 | 28.23 |
| Internal 06 + 07 | 200 | 45.00 | 52.88 | 28.06 |
| Internal + local LLM routing | 200 | 45.50 | 51.98 | 19.58 |
| Internal + JEV routing | 200 | 47.00 | 53.65 | 17.99 |

The final JEV configuration shows **+3.00 percentage points EM, +1.59 points F1, and 36.3% lower mean processing time** relative to the archived DRAG baseline. Naive remains the fastest individual method. Original baselines are reused from the earlier paired reproduction; the comparisons do not establish statistical significance or hardware-independent latency.

The main set contains 50 NQ, 10 TriviaQA, 40 PopQA, 35 HotpotQA, 40 2wiki and 25 StrategyQA questions. It is a fixed development benchmark, not a held-out generalization study. The 30-question screen takes five per source and must be compared with its own controls rather than the 200-question averages.

## Classification and policy

Fixed policy:

- NQ, TriviaQA, StrategyQA -> Naive RAG.
- PopQA, 2wiki, HotpotQA -> DRAG with the selected internal variant.

Only question text is submitted to the classifier. Source labels, IDs, reference answers and prior RAG results remain outside its input. JEV uses the pinned `jev-1.14.0` API model and prompt v5; the local LLM uses prompt v4 and the shared Llama generator.

On the separate matched 200-question classifier set:

| Classifier | Six-label agreement | DRAG/Naive route agreement | Mean classification time |
| --- | ---: | ---: | ---: |
| JEV API | 69.5% | 90.5% | 121.3 ms |
| Local LLM on A100 | 61.5% | 79.5% | 176.1 ms |

Six-label agreement compares predicted and source labels. Route agreement compares their mapped methods; neither guarantees that the selected method wins on that exact proportion of questions. Component-set figures and classification statistics inside the main RAG run are distinct evaluations.

## Inputs and saved results

- `results/questions-200.jsonl`: fixed main RAG inputs with reference answers. Identity is `(dataset, split, id)`; IDs alone can repeat across sources.
- `results/classifier-questions-200.jsonl`: separate classifier set, 33 or 34 per source; no reference answers are needed. It has no identity or exact-question overlap with the main RAG set.
- `results/paired-200.json`: original paired baseline predictions and scores on the same questions for both methods.
- `results/final-summary.json`: complete-system aggregates and explicitly separated classifier comparisons.
- `results/final-answers-200.csv`: 600 finalized answer records = three configurations x the same 200 questions, not 600 different questions. Includes internal-only, LLM-routed and JEV-routed predictions and evaluated scores.
- `results/internal-screening.csv`: all saved 30-question screening configurations, matched-control labels, scores and batch time. Warm-cache and scheduling measures are not equivalent to interactive single-question latency.

Original reproduction evidence and checksum records remain unchanged. Full console logs, raw debate traces, server backups, video, model weights and the corpus/index are not included in this update. They are separate from the compact final records.

## Runtime and setup

The experiment used NVIDIA A100-SXM4-80GB, Ubuntu 24.04.5 LTS, Python 3.11.16, Llama-3.1-8B-Instruct (BF16), vLLM 0.6.6.post1, E5-base-v2 and CPU FAISS with 12 threads. The existing Wikipedia corpus contains about 21 million passages: 14.39 GB corpus text and 64.56 GB index. The index was reused rather than rebuilt.

Install `requirements.txt` on a compatible NVIDIA Linux environment. Follow [DATA_DOWNLOADS.md](DATA_DOWNLOADS.md) for resources, then copy `config.example.json` to ignored `config.local.json` and set local paths. JEV credentials are supplied through `TYPESAFE_API_KEY` or a hidden input prompt; never commit credentials. Historical environment records and operational notes remain in [ENVIRONMENT.md](ENVIRONMENT.md), [REPRODUCTION.md](REPRODUCTION.md) and [A100_RUNBOOK.md](A100_RUNBOOK.md). Earlier E-job plans do not override the final selected configuration.

## Run a selected question

```bash
# Validate input and the selected variant without loading a model.
python3 scripts/run_evaluation.py --validate-only --dataset 2wiki --question-id dev_3295 --internal-variant improvements/internal06-07.json

# Internal improvements without routing.
python3 scripts/run_evaluation.py --method drag --config config.local.json --internal-variant improvements/internal06-07.json --dataset 2wiki --question-id dev_3295 --output outputs/internal-single

# Complete JEV-routed system.
python3 scripts/run_evaluation.py --method routed --classifier jev --config config.local.json --internal-variant improvements/internal06-07.json --dataset 2wiki --question-id dev_3295 --output outputs/jev-single

# Replace JEV with one classification call to the local LLM.
python3 scripts/run_evaluation.py --method routed --classifier llm --config config.local.json --internal-variant improvements/internal06-07.json --dataset 2wiki --question-id dev_3295 --output outputs/llm-single
```

Omit `--dataset` and `--question-id` for the complete main set. `--method naive` runs Naive alone. `--method both` runs two independent methods and is not routing. Internal 06/07 requires the explicit variant argument.

Each execution creates a timestamped directory. `routing-records.jsonl` records decisions; nested `intermediate_data.json` stores evaluated predictions and stage details; `dataset-results.json` and `summary.json` report aggregates. Checkpoints can precede evaluation and must not be interpreted as final scored records.

## Independent measurement and offline checks

Local LLM classification only, with no retrieval or answer generation:

```bash
python3 scripts/run_classifier_benchmark.py --config config.local.json --manifest results/classifier-questions-200.jsonl --output outputs/llm-classifier
```

This benchmark entry point measures the local LLM. JEV classification is implemented in `QuestionRouter.classify()` and is used by JEV-routed execution; this script does not expose a JEV provider flag.

`scripts/run_internal_suite.py` is the variant evaluation entry point used for the internal experiment workflow. Its backend and recording updates preserve per-variant evaluated outputs and per-question time. The final end-to-end configuration can be run through `run_evaluation.py` as above.

For repository verification, install `requirements-ci.txt` under Python 3.11 and run:

```bash
bash scripts/gate.sh
```

The gate includes evidence integrity, submission/input checks, common Judge tests, internal framework tests, routing tests, code-size bounds and repository guards. It uses test backends rather than GPUs or real API requests. Narrowly documented size exceptions retain already-measured orchestration code; the general limits remain enforced elsewhere.

## Provenance and scope

Upstream repository: [Huenao/Debate-Augmented-RAG](https://github.com/Huenao/Debate-Augmented-RAG), commit `c035ee1b7e6bc9fa67d5a104df1c2175a8300666`. The unchanged snapshot and common reproduction overlay are distinguished in [src/README.md](src/README.md). See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for implementation leadership and team responsibilities.

Code is Apache-2.0 licensed; benchmark and Wikipedia material retain their upstream terms in [NOTICE.md](NOTICE.md). AI-assisted tooling was used in development support, analysis and documentation. No unselected experimental feature is claimed as a final measured improvement. Report/presentation binaries and private working archives are not part of this repository update.
