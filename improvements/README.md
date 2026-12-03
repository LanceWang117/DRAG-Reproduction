# Improvements Architecture and Feature Status

This directory contains the internal DRAG implementation, the selected internal configuration, and the configuration for external question routing. This document describes the execution path, module responsibilities, and the mapping between requirement IDs and implementation files.

The evaluated internal configuration enables requirements **06** and **07**. External question routing is configured separately and selects either Naive RAG or the internal DRAG implementation for each question. Other experimental implementations remain available as framework dependencies, with their feature settings disabled in the selected configuration.

## 1. Selected Configuration and Enabled Features

The selected internal configuration is [`internal06-07.json`](internal06-07.json):

```json
"flags": {
  "skip_duplicate_query": true,
  "zero_novelty_exit": true
}
```

| Feature | Setting | Selected behavior |
| --- | --- | --- |
| Requirement 06: stop on a repeated query | `skip_duplicate_query=true` | End the query stage before another retrieval when a proposed query is lexically equivalent to an existing pool query. |
| Requirement 07: stop when retrieval adds no new passage IDs | `zero_novelty_exit=true` | End the query stage after a retrieval adds no new passage IDs; restore the pre-action pool when necessary. |
| Per-call measurement | `profile_calls=true`, supplied by the adapter | Record generator and retriever call timings. This is instrumentation rather than an additional optimization. |
| External question routing | `--method routed --classifier jev` or `--classifier llm` | Classify the question, apply the fixed policy, and execute one RAG branch. |

Unspecified internal settings use the defaults in [`drag_plus/flags.py`](drag_plus/flags.py). Module availability and Python imports do not independently enable an experimental feature; the configuration and guarded execution paths determine its use.

External routing is implemented in [`../scripts/question_routing.py`](../scripts/question_routing.py), with prompts, labels, and the fixed policy stored in [`routing_config.json`](routing_config.json). The separate experimental router in `drag_plus/gates/router.py` is disabled in the selected configuration.

### Example execution

Run the following command from the project root after configuring the model, corpus, and index paths in `config.local.json`:

```bash
python3 scripts/run_evaluation.py --method routed --classifier jev --config config.local.json --internal-variant improvements/internal06-07.json --dataset 2wiki --question-id dev_3295 --output outputs/jev-single
```

Supply the JEV credential through `TYPESAFE_API_KEY` or the runner's hidden prompt. Credentials must not be stored in the configuration or repository.

The internal variant and external routing are independent choices. Omitting `--internal-variant` selects the common reproduction DRAG implementation rather than requirements 06/07. A method other than `routed` does not invoke the external classifier.

## 2. Main Call Chain from Evaluation to Execution and Saved Results

The upstream `src/original_drag/main.py` and the project runner `scripts/run_evaluation.py` are separate entry points. The evaluation runner imports the required classes and interfaces; it does not call the upstream `main()` function.

The following call chain applies to routed execution with `internal06-07.json`:

```text
scripts/run_evaluation.py :: main()
  |
  +-- select_questions()
  |     +-- Read results/questions-200.jsonl; filter by dataset, ID or limit
  |
  +-- run()
        +-- scripts/prepare_source.py :: build_runtime()
        |     +-- Upstream snapshot + common reproduction overlay -> .runtime/drag/
        +-- FlashRAG constructs the shared generator and retriever
        |
        +-- scripts/question_routing.py :: QuestionRouter.classify(question)
        |     +-- JEV HTTPS request or one local LLM generation call
        |     +-- routing_config.json maps the label to selected_method
        |
        +-- scripts/question_routing.py :: execute_selected()
              |
              +-- Naive branch -> FlashRAG SequentialPipeline.run()
              |
              +-- DRAG branch with the selected internal variant
                    +-- scripts/question_routing.py :: internal_drag()
                          +-- Adapter.run()
                                +-- improvements/drag_plus/pipeline.py
                                     DragPlusPipeline.run_item()
                                       -> run_batch()
                                       -> _run_chunk()
                                       -> _run_state()
                                          +-- query_stage.py :: run_query_stage()
                                          |     +-- Initial retrieval and pool setup
                                          |     +-- Proponent / Opponent / Moderator
                                          |     +-- evidence/actions.py
                                          |          +-- 06: repeated-query exit
                                          |          +-- 07: no-new-passage exit
                                          +-- Save QueryStage_QueryPool
                                          +-- answer_stage.py :: run_answer_stage()
                                          +-- _finish()
                                +-- Write outputs and timings to the dataset item
              |
              +-- Return to scripts/run_evaluation.py
                    +-- FlashRAG evaluator computes EM, F1 and related metrics
                    +-- Save evaluated items, dataset results and run summary
```

### 2.1 File and Function Responsibilities Along the Call Chain

Paths in this table are relative to the project root.

| Step | File and entry | Responsibility | Output or next stage |
| --- | --- | --- | --- |
| 1 | `scripts/run_evaluation.py::main()`, `select_questions()` | Parse arguments and select fixed questions while retaining dataset, split, ID and reference answers locally. | Selected question records. |
| 2 | `scripts/run_evaluation.py::run()` | Load resource paths and variant/routing settings; establish the run output directory. | Shared backends and resolved run settings. |
| 3 | `scripts/prepare_source.py::build_runtime()` | Copy the upstream snapshot and overlay the common reproduction Judge changes. | `.runtime/drag/`, used for configuration, prompts and baseline imports. |
| 4 | `scripts/question_routing.py::QuestionRouter.classify()` | Submit question text to the classifier; retain source labels and reference answers outside the request. | Label, selected method, status and classification time. |
| 5 | `scripts/question_routing.py::execute_selected()` | Dispatch by the selected method. | Exactly one Naive or DRAG execution per routed question. |
| 6 | `scripts/question_routing.py::internal_drag()` | Build the internal pipeline using the existing generator, retriever, prompt template and validated flags. | An `Adapter` exposing the runner's expected interface. |
| 7 | `scripts/question_routing.py::Adapter.run()` | Invoke the internal pipeline for each item and retain its configuration and call timings. | Updated FlashRAG dataset items. |
| 8 | `improvements/drag_plus/pipeline.py::run_item()`, `run_batch()` | Enter the common orchestration path. `run_item()` explicitly sets `batch_size=1`. | Entries passed to `_run_chunk()`. |
| 9 | `improvements/drag_plus/pipeline.py::_run_chunk()` | Create per-question state, a backend request proxy, and scheduler targets. | `state.py::QuestionState` and execution of `_run_state()`. |
| 10 | `improvements/drag_plus/pipeline.py::_run_state()` | Coordinate the selected query and answer stages. Decomposition and the experimental internal router are disabled. | Final query pool followed by answer-stage processing. |
| 11 | `improvements/drag_plus/query_stage.py::run_query_stage()` | Perform initial retrieval, role generation, moderation and query refinement. | Updated `state.query_pool` and the query-stage exit condition. |
| 12 | `improvements/drag_plus/answer_stage.py::run_answer_stage()` | Debate answers using the final pool, without initiating further retrieval. | Per-round outputs and final `pred`. |
| 13 | `improvements/drag_plus/pipeline.py::_finish()` | Finish state processing. The selected configuration preserves native answer extraction and disables conformal refusal. | Completed state returned to the adapter. |
| 14 | `scripts/run_evaluation.py::run()` and FlashRAG evaluator | Evaluate against local reference answers and serialize results. | Evaluated item data, per-dataset metrics and aggregate summary. |

Without an internal variant, the DRAG branch instantiates the common reproduction `DebateAugmentedRAG` implementation, wrapped for stage timing, rather than `DragPlusPipeline`. Reproducing a configuration therefore requires the method, classifier, internal variant and resource configuration to be recorded together.

### 2.2 Pipeline Orchestration Layers

The orchestration functions have distinct responsibilities:

- `run_item()` exposes the single-question interface.
- `run_batch()` accepts entries through a common execution interface, including the single-entry case.
- `_run_chunk()` creates state, request proxies and scheduling targets.
- `_run_state()` coordinates the question's query stage, answer stage and completion.

The selected adapter uses a single-question execution path. Passing through `run_batch()` and the scheduler does not enable requirement 15's multi-question scheduling optimization.

### 2.3 Retrieval and LLM Invocation Points

The stage modules construct requests through the shared backend interface:

```text
query_stage.py / answer_stage.py / evidence/actions.py
  +-- ctx.backends.render() / complete() / search()
        +-- pipeline.py::_RequestBackends
              +-- scheduling/barrier.py dispatches requests
                    +-- _RequestBackends._execute_one() for a single request
                          +-- adapters.py::Backends
                                +-- generator.generate()
                                |     -> FlashRAG generator -> local LLM
                                +-- retriever.search()
                                |     -> FlashRAG retriever -> existing index
                                +-- PromptTemplate -> prompt rendering
```

`instrument/timing.py::CallRecorder` measures calls at the backend boundary. It observes execution without replacing the generator or retriever. The external local-LLM classifier and the RAG pipelines reuse the deployed generator; Naive and DRAG also share the existing retrieval resources.

## 3. Query-Stage Execution and Requirements 06 and 07

The sequence below distinguishes local control logic, retrieval and LLM generation.

| Step | Operation | Implementation | Behavior |
| --- | --- | --- | --- |
| 1 | Local preparation | `query_stage.py::run_query_stage()`; `evidence/actions.py::prepare_pool()` | Prepare the evidence pool. The selected store is the ordinary dictionary, not the anchored append-only store. |
| 2 | **Retrieval** | `evidence/actions.py::search()` and the injected retriever | Retrieve the original question's top three passages and initialize the pool. |
| 3 | **LLM generation** | `query_stage.py::_run_agents()` -> `_agent_turn()`; `prompts.py` | Generate Proponent and Opponent statements from the question, current pool and role instructions. Role calls are sequential in the selected configuration. |
| 4 | **LLM moderation** | `query_stage.py::_judge()` -> `_judge_generative()`; `judge_decision.py` | Obtain and validate the Moderator decision. Invalid output follows the common controlled retry policy. |
| 5 | Local branching | `query_stage.py::_continues_after()` | A Proponent decision ends the query stage. An Opponent decision proceeds to query-action handling. An unresolved decision follows the existing round-continuation behavior. |
| 6 | Local action parsing | `evidence/actions.py::maintain_query_pool()` -> `_apply_action()` | Parse Query Optimization or Query Expansion and enter `_optimize()` or `_expand()`. |
| 7 | **Requirement 06** | `evidence/actions.py::is_pool_duplicate()` -> `query_norm.py::is_duplicate_query()` | Compare the proposed query with current pool keys. Return `EXIT_DUPLICATE` before another retrieval if their normalized token sets match. |
| 8 | **Retrieval** | `_optimize()` / `_expand()` -> `search()` | If requirement 06 did not exit, retrieve passages for the proposed query. Retain the pool's pre-action passage-ID set for comparison. |
| 9 | **Requirement 07** | `evidence/actions.py::pool_ids()`, `has_new_id()` | Return `EXIT_ZERO_NOVELTY` if retrieval adds no new passage ID. Restore the pre-action pool if an optimization has already removed its old entry. |
| 10 | Local update or exit | `query_stage.py::_continues_after()` | Record `query_exit` and its status when either condition triggers. Otherwise continue after an applied action, subject to the round limit. |
| 11 | Stage transition | `pipeline.py::_run_state()` | Save the final pool and run the answer stage. Neither condition skips answer generation. |

### 3.1 Requirement 06: Repeated-Query Detection

The implementation spans [`query_norm.py`](drag_plus/query_norm.py), `is_pool_duplicate()`, `_optimize()` and `_expand()` in [`evidence/actions.py`](drag_plus/evidence/actions.py), and `_continues_after()` in [`query_stage.py`](drag_plus/query_stage.py).

Normalization applies Unicode NFC, lowercasing, punctuation handling, whitespace normalization and a small stop-word list. Queries are compared using the resulting token sets. Negation words such as `no` and `not` are retained. This is a lexical progress check; token-set equivalence can lose word-order information and is not a learned semantic-equivalence guarantee.

### 3.2 Requirement 07: Passage-ID Novelty

`pool_ids()` captures existing corpus passage IDs, and `has_new_id()` checks the retrieved results against that set. `_optimize()` and `_expand()` return an exit outcome to `_continues_after()` when no new ID appears.

A new passage ID is a retrieval-progress signal, not proof of relevance or factual support. The check runs after retrieval, so it can prevent subsequent query-stage work but cannot avoid the retrieval used to determine novelty.

## 4. Answer-Stage Processing

[`drag_plus/answer_stage.py`](drag_plus/answer_stage.py) implements the answer stage using shared prompt builders in `prompts.py`.

1. `run_answer_stage()` receives the existing `QuestionState`, including the final query pool.
2. `_run_agents()` generates the two role responses; later rounds incorporate earlier responses through the established relay logic.
3. `_moderate()` obtains and records the Moderator output, including the prediction.
4. The selected configuration retains three answer rounds and calls the Moderator each round. Final-only moderation, voting and weighted answer selection are disabled.
5. `_run_state()` invokes `_finish()`, marks the state complete and returns it to the adapter and evaluation runner.

`aggregators.py::relayed()` supports ordinary answer-debate message relay. Its voting and weighted aggregation implementations are separate optional paths and remain disabled. A shared module can therefore support an active baseline operation while also containing inactive experiments.

## 5. Subdirectory Responsibilities and Execution Status

The following table describes the internal framework modules. Experimental features are marked separately from shared functions used by the selected path.

| `drag_plus` directory | Main files | Responsibility | Status in the selected configuration |
| --- | --- | --- | --- |
| `evidence/` | `actions.py`, `store.py`, `layout.py`, `format.py`, `budget.py`, `audit.py` | Query actions, evidence storage, formatting, context budgets and audit helpers. | **Requirements 06/07 and ordinary pool/query support are active.** Anchored retention, alternate labels, deduplication, evidence budgeting and rewrite audits are disabled. |
| `instrument/` | `timing.py` | Call metadata, timing and token-count helpers. | **Per-call timing is active** through the adapter's profiling setting. |
| `judge/` | `action_schema.py`, `actions.py`, `logprob.py` | Structured actions, query-ID helpers and scored judgments. | Shared query helpers such as `active_queries()` are referenced. Structured action mode and log-probability judging are **disabled**. Ordinary text-decision parsing is in root-level `judge_decision.py`. |
| `scheduling/` | `barrier.py`, `refill.py` | Backend request scheduling, target creation and optional refill windows. | **Single-question scheduling is active.** Multi-question batching and refill optimization are disabled. Using `targets_for()` from `refill.py` does not enable `refill_window`. |
| `analysis/` | `extract.py`, `score.py` | Alternative answer extraction and lightweight scoring helpers. | Referenced by other modules and offline fake backends. The selected answer path uses native extraction; final reported EM/F1 comes from the outer FlashRAG evaluator. |
| `runner/` | `run.py`, `backends.py`, `records.py`, `fake.py`, `label_scores.py` | Variant execution, backend construction, result records and fake test backends. | Used by `scripts/run_internal_suite.py` for internal variant evaluation; fake helpers support offline tests. Routed execution enters through `scripts/run_evaluation.py` and its adapter. |
| `gates/` | `router.py`, `escalation.py`, `features.py`, `router_features.py`, `conformal.py` | Experimental risk control, internal routing, abstention and escalation. | **These optional features are disabled.** Guard functions can be entered to check settings and return without executing the feature. The external JEV/LLM router is separate. |
| `decompose/` | `route.py`, `plan.py`, `execute.py`, `compose.py`, `beam.py`, `compare.py` | Subquestion planning, execution and composition. | **Disabled** by `decompose=False`; modules remain as import dependencies. |
| `grounding/` | `scorer.py`, `minicheck.py` | Optional evidence-support scoring and MiniCheck integration. | **Disabled as selected features.** The presence of `minicheck.py` does not load an additional model. |

### 5.1 Root-Level Module Responsibilities

| File | Responsibility | Selected-path status |
| --- | --- | --- |
| `pipeline.py` | State, scheduling, query/answer coordination and completion. | Main orchestration; see `run_item()` and `_run_state()`. |
| `query_stage.py` | Query-stage role generation, moderation and continuation. | Integrates requirement 06/07 exit outcomes. |
| `answer_stage.py` | Answer-role generation and moderation. | Normal answer debate; unselected answer-stage optimizations remain disabled. |
| `query_norm.py` | Query normalization and duplicate detection. | Core helper for requirement 06. |
| `adapters.py` | Shared generator, retriever, prompt and timing interfaces. | Common backend support. |
| `prompts.py` | Role instructions and question/evidence prompt construction. | Shared prompt implementation, with optional layouts controlled by flags. |
| `state.py` | Per-question pool, round, messages, outputs and call records. | Shared state object. |
| `flags.py` | Defaults, accepted values and parameter validation. | Defines configuration behavior. |
| `flag_rules.py` | Parameter-combination and scheduling constraints. | Shared validation. |
| `judge_decision.py` | Text-decision parsing and controlled retry. | Used by ordinary query moderation; distinct from probability-based judging. |
| `answers.py` | Native prediction, Naive parsing and alternative extraction helpers. | Native prediction policy is selected. |
| `aggregators.py` | Message relay and optional answer-aggregation strategies. | Ordinary relay is supported; voting and weighted selection are disabled. |
| `__init__.py` | Package initialization and description. | Package support, not an execution entry point. |

## 6. Mapping to Presentation Requirement IDs

Requirement IDs follow the final presentation's internal-requirement list. Requirements **06 and 07** are the selected internal improvements. The other screened changes were not selected for the final configuration.

Unless a project-root path is given, implementation paths below are relative to `drag_plus/`. Implementations marked as experimental remain in the repository for earlier studies; they are not executed by the selected configuration.

| Requirement | Implementation and settings | Final status |
| --- | --- | --- |
| **01 Retain previous evidence** | `evidence/actions.py`, `evidence/store.py`; `preserve_query_evidence`, `evidence_store`. | **Disabled.** The selected settings use `preserve_query_evidence=false` and `evidence_store=dict`, not anchored append-only retention. Both tested retention variants were unselected. |
| **02 Deduplicate retrieved passages** | `evidence/actions.py::deduplicate_pool()`; `deduplicate_passages`. | **Disabled.** The helper may be called by common code, but returns without deduplication when the flag is false. |
| **03 Change evidence labels and presentation** | `evidence/store.py`, `evidence/format.py`, `evidence/layout.py`; `evidence_labels`, `evidence_delimiters`. | **Disabled.** Shared pool and formatting utilities remain available without enabling the alternate presentation. |
| **04 Call the answer Moderator only at the end** | `answer_stage.py::_moderator_due()`; `moderator_final_only`. | **Disabled.** The Moderator still runs each answer round. Timing inspection did not justify continuing a full screening batch for this option. |
| **05 Batch independent role generation** | `_run_agents()` / `_agent_round()` in the two stage modules; `batch_agents_in_round`. | **Disabled.** Selected role calls remain sequential. |
| **06 Stop on a repeated query** | **`query_norm.py` -> `evidence/actions.py::_optimize()` / `_expand()` -> `query_stage.py::_continues_after()`**. | **Enabled:** `skip_duplicate_query=true`. Exit the query stage before a duplicate retrieval; continue to the answer stage. |
| **07 Stop when no new passage IDs appear** | **`evidence/actions.py::pool_ids()` / `has_new_id()` / `_optimize()` / `_expand()` -> `query_stage.py::_continues_after()`**. | **Enabled:** `zero_novelty_exit=true`. Check after retrieval, restore the previous pool when required, and continue to the answer stage. |
| **08 Adjust answer rounds and output length** | `answer_stage.py`, `prompts.py`; `response_rounds`, `agent_max_tokens`, `moderator_max_tokens`, `concise_agents`. | **The screened shortening variants are disabled.** The selected path keeps three rounds and the common generator output settings. |
| **09 Limit evidence input tokens** | `evidence/budget.py`, `evidence/layout.py`; `context_token_budget`. | **Disabled:** `context_token_budget=None`. The generator's 4,096-token context setting is a separate resource limit. |
| **10 Share prompt prefixes and cache** | `evidence/layout.py` and stage modules; `prompt_layout`, `enable_prefix_caching`. Experimental backend activation: `drag_plus/runner/backends.py`. | **Disabled:** `role_first` layout and prefix caching off. The experimental backend remains available for the earlier variants; the selected routed path does not enable caching. |
| **11 Structure query-modification instructions** | `judge/action_schema.py`, `judge/actions.py`, `query_stage.py`; `opponent_action_schema`. | **Disabled.** Query actions retain the original Optimization/Expansion text form. Shared query-ID helpers do not imply structured-action mode. |
| **13 Cache retrieval results** | Experimental `drag_plus/retrieval/cache.py` and `runner/backends.py`; `retrieval_cache`. | **Disabled.** The cache proxy is not constructed by the selected execution. Sharing a retriever object does not enable a retrieval-result cache. |
| **14 Tune CPU FAISS threads** | Project-root `scripts/run_evaluation.py::run()` sets common CPU thread limits; screening used the historical backend. | **No alternative thread configuration selected.** The final path keeps CPU FAISS and 12 threads; neither the 6/16-thread variants nor GPU FAISS is selected. |
| **15 Schedule multiple questions together** | `pipeline.py::run_batch()`, `scheduling/barrier.py`, `scheduling/refill.py`; batch and refill settings. | **Disabled as an optimization.** The adapter uses `run_item()` with `batch_size=1` and `refill_window=false`; common scheduling support remains active. |

Requirement **12**, probability-based Judge decisions, was not part of the final presentation's screening list and was not selected. Its alternative implementation is associated with `judge/logprob.py`; the selected `judge_scoring` is `generative`.

### 6.1 Additional Experimental Modules and Default Settings

The broader framework includes risk checks, alternative Opponent behavior, voting and weighted aggregation, abstention, learned internal routing and question decomposition. These implementations account for directories such as `gates/`, `grounding/` and `decompose/`; they are not additional implementations of requirements 06 or 07.

Selected-path defaults include:

```text
evidence_store = dict                preserve_query_evidence = false
deduplicate_passages = false          evidence_labels = false
evidence_delimiters = false           moderator_final_only = false
batch_agents_in_round = false         question_batch_size = 1
refill_window = false                 response_rounds = None
max_answer_debate_rounds = 3          context_token_budget = None
prompt_layout = role_first            enable_prefix_caching = false
opponent_action_schema = false        judge_scoring = generative
escalation_gate = none                lazy_query_opponent = false
opponent_mode = closed_book           aggregator = moderator
faithfulness_scorer = None            router = None
conformal_alpha = None                decompose = false
search_via_batch = false              retrieval_cache = None
retriever = e5
```

The internal `router=None` setting refers to `drag_plus/gates/router.py`; it does not disable the separately configured external JEV/LLM router.

### 6.2 Requirement IDs and Source Task IDs

Source comments retain earlier development task identifiers such as `J07`, `J10` and `J20`. These identifiers are separate from the final presentation's requirement numbering.

Requirements 06 and 07 share code associated with the earlier `J07` task. The `J20` internal router is not the selected external router. The mapping table and final configuration define the evaluated feature set.

## 7. External Routing, Internal Execution and Tests

| Component | Location | Execution context |
| --- | --- | --- |
| External classifier and dispatcher | `../scripts/question_routing.py` | Used in routed mode. |
| Classifier instructions and routing policy | `routing_config.json` | Read by routed execution. |
| Internal feature selection | `internal06-07.json` | Read when supplied through `--internal-variant`. |
| Internal DRAG implementation | `drag_plus/pipeline.py` and its stage/evidence/backend modules | Used for the selected DRAG branch when an internal variant is supplied. |
| External routing checks | `../scripts/test_routing.py` | Explicit offline test execution only. |
| Requirement 06/07 checks | `tests/test_novelty_exit.py` | Explicit offline test execution only. |
| Fake backends and scripted responses | `tests/fakes.py`, `tests/t0_scenarios.py` and retained `drag_plus/runner/` helpers | Offline verification; not substitutes for real inference in reported experiments. |

The tests are independent of normal inference execution. Passing an offline check establishes the tested interface or control-flow behavior; answer-quality claims come from the saved experiments with real retrieval and generation.

## 8. Source Provenance

- `src/original_drag/` retains the upstream authors' source snapshot.
- `src/reproduction_changes/` contains the common reproduction Judge-handling changes, separate from the evaluated internal requirements.
- Kevin Osei Arthur contributed the internal framework and original related tests. Subsequent integration, controlled variants and recording changes are documented in source comments and project history.
- Songtao Wang's project work includes the external-routing direction, evaluation integration, classifier measurement, experiment workflow and final configuration review, with AI-assisted tooling.

The earlier framework design and original task register are preserved in [EXPERIMENTAL_FRAMEWORK.md](EXPERIMENTAL_FRAMEWORK.md).

See the project-root [contribution record](../CONTRIBUTIONS.md) and [license and reuse notices](../NOTICE.md).

## 9. Code Reading Order

1. Inspect the selected configuration and execution mode in Section 1.
2. Read `pipeline.py::_run_state()` for the query-to-answer sequence.
3. Read `query_stage.py::_continues_after()` for action handling and exit outcomes.
4. Read `_optimize()` and `_expand()` in `evidence/actions.py` for the checks before and after retrieval.
5. Read `query_norm.py::normalize_query()` for the repeated-query definition.
6. Read `QuestionRouter.classify()`, `execute_selected()` and `internal_drag()` in `scripts/question_routing.py` for external classification and pipeline integration.
7. Read `scripts/run_evaluation.py::run()` for resource sharing, evaluation and saved results.
8. Use Section 6 to map code to the reported requirement IDs and enabled settings.

The [project README](../README.md) provides installation, resource-download, execution and result-file instructions.
