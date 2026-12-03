# Selected modifications and code reading guide

**See [improvements/README.md](improvements/README.md) for the full call chain, file responsibilities, requirement mapping and activation status. This document provides a shorter implementation overview.**

## Common baseline, not this stage's improvement

`src/original_drag/` is the unchanged upstream snapshot. `scripts/prepare_source.py::build_runtime()` copies it to `.runtime/drag/`, then overlays `src/reproduction_changes/model/drag.py` and `judge_decision.py`. That common reproduction overlay validates the retrieval Judge label and records a controlled retry. It is shared background for the improvement comparison, not a newly claimed quality gain.

## Internal requirement 06 — end query debate for a repeated query

- **Original behavior:** an Opponent-winning query action could initiate another search for effectively the same query.
- **Selected change:** normalize case, Unicode, punctuation and a small stop-word list; compare token sets against existing pool query keys. If equal, return `EXIT_DUPLICATE` **before searching**.
- **Code:** `query_norm.py::normalize_query()/is_duplicate_query()` → `evidence/actions.py::is_pool_duplicate()` → `_optimize()` or `_expand()` → `query_stage.py::_continues_after()`.
- **Effect:** the query stage ends, the recorded exit status is `duplicate`, and answer debate still runs with the current evidence pool.
- **Important boundary:** this is lexical equivalence, not a trained semantic similarity model. Reordered words can have the same token set; meaning preservation is not guaranteed for all unrestricted queries.

## Internal requirement 07 — end query debate when retrieval adds no passage ID

- **Original behavior:** another query round could continue without adding new indexed documents.
- **Selected change:** record the existing passage-ID set, retrieve the proposed query, then check whether any returned ID is new. If none is new, return `EXIT_ZERO_NOVELTY`. When an optimization already removed an old query entry, restore the pre-action pool before exiting.
- **Code:** `evidence/actions.py::pool_ids()/has_new_id()` → `_optimize()` or `_expand()` → `query_stage.py::_continues_after()`.
- **Effect:** stop subsequent query-stage work, record `zero_novelty`, then proceed to the existing answer stage. This condition cannot save the retrieval that was needed to discover there was no new ID.
- **Boundary:** a new ID is a progress signal, not proof of useful evidence. It is not a semantic claim-verification feature.

## External improvement — question classification and routing

- **Entry:** `scripts/run_evaluation.py::main()/run()` reads the selected input and constructs the shared model/retriever. `QuestionRouter.classify(question)` receives only question text.
- **JEV adapter:** send state, instructions and six candidate criteria to the TypeSafe HTTPS API; validate the response label, probabilities and pinned model version.
- **Local LLM adapter:** one short generation request through the same locally deployed FlashRAG generator; parse the returned label. The LLM is local to the GPU host, not an external hosted LLM service.
- **Decision policy:** PopQA / 2wiki / HotpotQA → DRAG; NQ / TriviaQA / StrategyQA → Naive.
- **Dispatch:** `execute_selected()` runs one method only. `internal_drag()` connects the DRAG branch to `DragPlusPipeline` with requirements 06/07 when the selected variant is supplied.
- **Output:** keep local question identity and gold answers for evaluation; save classification, selected method, answer, timing and evaluated EM/F1. Neither the source label nor the gold answer is classifier input.
- **Fallback:** ordinary recoverable classification failures use Naive and are recorded. Account/authentication errors stop execution. A valid but incorrect label does not automatically trigger fallback; no calibrated uncertainty threshold is enabled.

## End-to-end call chain

```text
run_evaluation.main()
  → select_questions(results/questions-200.jsonl)
  → prepare_source.build_runtime()
  → FlashRAG creates shared generator and retriever
  → QuestionRouter.classify(question)             [routed mode only]
  → fixed policy chooses naive or drag
  → execute_selected()
      naive → FlashRAG SequentialPipeline
      drag  → internal_drag().Adapter.run()
            → DragPlusPipeline.run_item()
            → run_query_stage()
              → role generation / Judge / pool action
              → requirements 06 and 07 continuation checks
            → run_answer_stage()
  → FlashRAG evaluation computes EM and F1
  → run_evaluation writes run summaries and evaluated datasets
```

## What is not selected

Monotonic/anchored evidence retention, new passage formatting, role batching, changed answer-round limits, token-budget changes, prefix cache, structured Opponent actions, retrieval cache, hybrid retrieval, reranking, risk-based routing, decomposition, weighted voting and refusal policies are not enabled in the final selected configuration. Their modules may remain as import dependencies of Kevin's framework; they are not additional claimed final features.

`improvements/internal06-07.json` explicitly enables only two behavior flags. `profile_calls=True` is added by the adapter for observation. The external route uses `scripts/question_routing.py`; do not confuse it with the disabled experimental `drag_plus/gates/router.py`.

## Recommended code review order

1. Check `internal06-07.json` and `routing_config.json`: selected behavior, six labels, policy and prompt versions.
2. Read the four short functions in `evidence/actions.py`: `pool_ids`, `has_new_id`, `_optimize`, `_expand`; then `_continues_after` in `query_stage.py`.
3. Read `QuestionRouter.classify`, `execute_selected` and `internal_drag` in `scripts/question_routing.py`.
4. Read `select_questions`, `run` and `main` in `scripts/run_evaluation.py`: input, dispatch, timing and saving.
5. Use `results/final-summary.json` and `final-answers-200.csv` to connect code to the report results.

Review annotations are comments, not algorithm changes. Original source bytes are preserved, and executable runtime ASTs are checked against the tested working tree. Selected offline tests cover routing contracts and both internal conditions; no extra GPU experiment is started during packaging.
