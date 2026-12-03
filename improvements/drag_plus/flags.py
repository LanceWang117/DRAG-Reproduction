"""Validated flag registry. Every default reproduces the v1.0.1 baseline.

A flag is one row in ``FLAG_SPECS``; a later job adds its flags by appending rows. An
unknown name, a value of the wrong type or a value outside the allowed set is a
``FlagError``, so a typo in a variant file can never silently run the baseline.

2026-11-27, Songtao Wang: preserve_query_evidence isolates Kevin's retention idea
without enabling the anchored store's new prompt labels or formatting.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .flag_rules import COMBINATIONS as _COMBINATIONS


class FlagError(ValueError):
    """A variant file or caller supplied an unknown or invalid flag."""


@dataclass(frozen=True)
class FlagSpec:
    name: str
    kind: type
    default: Any
    choices: Optional[Tuple[Any, ...]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    strict_minimum: bool = False
    doc: str = ""
    optional: bool = False


FLAG_SPECS: Tuple[FlagSpec, ...] = (
    FlagSpec("max_query_debate_rounds", int, 3, minimum=0,
             doc="Query-stage debate rounds; 0 retrieves for the question only."),
    FlagSpec("max_answer_debate_rounds", int, 3, minimum=0,
             doc="Answer-stage debate rounds; 0 answers directly from the pool."),
    FlagSpec("profile_calls", bool, False, doc="Record one timing row per generator and retriever call."),
    FlagSpec("answer_extractor", str, "native", choices=("native", "unified"), doc="native keeps the raw moderator text as pred; unified applies E(.)."),
    FlagSpec("moderator_final_only", bool, False, doc="Answer moderator runs once, after the last round (paper Eq. 13)."),
    FlagSpec("batch_agents_in_round", bool, False,
             doc="Send both agents' prompts of each round in one 2-prompt call."),
    FlagSpec("question_batch_size", int, 1, minimum=1,
             doc="Questions per barrier; 1 keeps the baseline call sequence."),
    FlagSpec("refill_window", bool, False,
             doc="Admit the next question as soon as one finishes, keeping the batch full."),
    FlagSpec("retrieval_batch_size", int, 64, minimum=1,
             doc="Maximum queries per gathered batch_search; 20 crosses FAISS's BLAS path."),
    FlagSpec("search_via_batch", bool, False,
             doc="search(q) = batch_search([q])[0], embedding the whole query (B2 fix)."),
    FlagSpec("retrieval_cache", str, None, optional=True,
             doc="Path to retrieval-cache.jsonl; null disables the caching proxy."),
    FlagSpec("retriever", str, "e5", choices=("e5", "hybrid"),
             doc="e5 keeps the dense retriever; hybrid fuses it with BM25 by weighted RRF."),
    FlagSpec("dense_top_k", int, 20, minimum=1,
             doc="Dense candidates per query before fusion (hybrid only)."),
    FlagSpec("bm25_top_k", int, 20, minimum=1,
             doc="BM25 candidates per query before fusion (hybrid only)."),
    FlagSpec("hybrid_top_k", int, 3, minimum=1,
             doc="Passages the hybrid retriever returns; 3 matches the recorded baseline."),
    FlagSpec("rrf_k", int, 60, minimum=1,
             doc="RRF rank constant; Cormack et al. (2009) fixed k=60."),
    FlagSpec("dense_weight", float, 1.0, minimum=0,
             doc="RRF weight of the dense ranking; 0 drops it."),
    FlagSpec("bm25_weight", float, 1.0, minimum=0,
             doc="RRF weight of the BM25 ranking; 0 drops it."),
    FlagSpec("dense_score_floor", float, None, optional=True,
             doc="Drop dense candidates scoring below this before fusion."),
    FlagSpec("bm25_score_floor", float, None, optional=True,
             doc="Drop BM25 candidates scoring below this before fusion."),
    FlagSpec("bm25_index", str, None, optional=True,
             doc="Path to a bm25s index directory saved with its corpus; hybrid only."),
    FlagSpec("rerank_k", int, None, optional=True, minimum=1,
             doc="Rerank the first N fused candidates with a cross-encoder; null disables it."),
    FlagSpec("rerank_model", str, "BAAI/bge-reranker-base",
             doc="Cross-encoder id used when rerank_k is set."),
    FlagSpec("per_title_cap", int, None, optional=True, minimum=1,
             doc="Keep at most this many passages per article title; null keeps all."),
    FlagSpec("skip_duplicate_query", bool, False, doc="Skip the search and end the query stage when a proposed query is effectively already in the pool (normalised token set)."),
    FlagSpec("zero_novelty_exit", bool, False, doc="End the query stage when a search returns no passage ID the pool did not already have before the action."),
    FlagSpec("response_rounds", int, None, choices=(0, 1, 2, 3), optional=True, doc="Answer-stage rounds (0 = answer-only); null inherits max_answer_debate_rounds."),
    FlagSpec("agent_max_tokens", int, None, optional=True, minimum=1, doc="Per-call max_tokens for answer agents; null leaves the backend default."),
    FlagSpec("moderator_max_tokens", int, None, optional=True, minimum=1, doc="Per-call max_tokens for the answer moderator; null leaves the default."),
    FlagSpec("concise_agents", bool, False, doc="Ask answer agents for at most two sentences before the answer marker."),
    FlagSpec("faiss_gpu", bool, False, doc="Place the FAISS index on the GPUs in fp16 before vLLM reserves its pool."),
    FlagSpec("gpu_memory_utilization", float, 0.85, minimum=0.0, maximum=1.0, strict_minimum=True, doc="vLLM's per-GPU reservation ratio (0, 1]; lower it when the index is on the GPU."),
    FlagSpec("omp_threads", int, 12, minimum=1, doc="OMP/MKL threads, set before imports."),
    FlagSpec("evidence_store", str, "dict", choices=("dict", "anchored"), doc="dict keeps the baseline query pool; anchored keeps an append-only, doc-id-keyed store whose original passages can never be evicted."),
    FlagSpec("preserve_query_evidence", bool, False,
             doc="Keep old query evidence on Optimization, using the unchanged dict/prompt format."),
    FlagSpec("deduplicate_passages", bool, False,
             doc="Internal 02: remove repeated passage IDs without retaining superseded queries or changing prompt format."),
    FlagSpec("evidence_labels", bool, False,
             doc="Internal 03: label current evidence without implicitly retaining or deduplicating passages."),
    FlagSpec("evidence_delimiters", bool, False, doc="Render each passage in a labelled <document> data block with a notice that retrieved text is not instructions."),
    FlagSpec("rewrite_novelty_audit", bool, False, doc="Log entities and numbers a rewritten query introduces; log-only."),
    FlagSpec("context_token_budget", int, None, optional=True, minimum=1, doc="Token budget for header, question, evidence and history; null keeps every passage."),
    FlagSpec("prompt_layout", str, "role_first", choices=("role_first", "evidence_first"),
             doc="role_first keeps baseline prompts; evidence_first puts a shared "
                 "header + question + evidence prefix before every role instruction."),
    FlagSpec("enable_prefix_caching", bool, False,
             doc="Enable vLLM automatic prefix caching in the FlashRAG backend; off by "
                 "default because it is not bit-identical to a cold prefill."),
    FlagSpec("judge_scoring", str, "generative", choices=("generative", "logprob"),
             doc="generative parses the Judge text; logprob scores the Proponent and "
                 "Opponent label log-probabilities and never retries."),
    FlagSpec("judge_order_balance", bool, False,
             doc="Score the Proponent-first and Opponent-first presentations in one "
                 "batched call and average their margins; needs judge_scoring=logprob."),
    FlagSpec("judge_tau", float, 0.0, doc="Opponent wins when the (averaged) Opponent-minus-Proponent log-prob margin exceeds this threshold; ties go to Proponent."),
    FlagSpec("opponent_action_schema", bool, False,
             doc="Opponent ends its reasoning with a JSON action; parse, validate and "
                 "apply it transactionally with stable query IDs."),
    FlagSpec("judge_sees_refined_query", bool, False, doc="The query-stage Judge sees the latest active refined query in its Question line instead of the original question."),
    FlagSpec("escalation_gate", str, "none", choices=("none", "risk"),
             doc="risk stops the answer stage when the fitted wrong-answer risk is at "
                 "most escalation_tau; the stage is capped at three rounds."),
    FlagSpec("escalation_model", str, None, optional=True, doc="Path to the fitted gate JSON; required with escalation_gate='risk'."),
    FlagSpec("escalation_tau", float, None, optional=True, minimum=0.0, maximum=1.0,
             doc="Risk/sufficiency probability threshold in [0, 1]; null stays baseline."),
    FlagSpec("lazy_query_opponent", bool, False,
             doc="Score retrieval sufficiency first and skip the query debate when it "
                 "is above escalation_tau; an unavailable score runs the Opponent."),
    FlagSpec("opponent_mode", str, "closed_book", choices=("closed_book", "grounded"), doc="closed_book keeps the baseline parametric Opponent; grounded uses a Conflict Auditor with the evidence pool and an Evidence Synthesizer Proponent that cites [E...] labels."),
    FlagSpec("verdict_sequestration", bool, False, doc="Withhold every peer 'The answer is:' line when relaying an answer; keep the reasoning."),
    FlagSpec("aggregator", str, "moderator", choices=("moderator", "vote", "self_consistency", "weighted"), doc="moderator runs the debate; vote takes one answer per agent; self_consistency samples one grounded answer m times; weighted maximizes w_conf*conf + w_faith*s_faith + w_agr*agr."),
    FlagSpec("faithfulness_scorer", str, None, choices=("heuristic", "minicheck"), optional=True, doc="Soft evidence-support scorer; null leaves the J14 stub in gate features and uses the heuristic for weighted aggregation; minicheck lazily imports the optional adapter."),
    FlagSpec("aggregator_weights", str, None, optional=True, doc="Path to the fitted weighted-aggregator JSON; required by aggregator='weighted'."),
    FlagSpec("self_consistency_samples", int, 5, minimum=1, doc="Samples per question for aggregator='self_consistency'."),
    FlagSpec("self_consistency_temperature", float, 0.7, minimum=0.0, strict_minimum=True, doc="Sampling temperature for aggregator='self_consistency'; do_sample is set only on those calls."),
    FlagSpec("router", str, None, optional=True, doc="Path to a fitted J20 router JSON; null keeps the baseline pipeline."),
    FlagSpec("router_cost_weight", float, None, optional=True, minimum=0.0, doc="Cost weight lambda in P(correct|r) - lambda*cost(r); null uses the model's fitted value."),
    FlagSpec("conformal_alpha", float, None, optional=True, minimum=0.0, maximum=1.0, doc="Split-conformal error rate in (0, 1); null answers every question."),
    FlagSpec("conformal_model", str, None, optional=True, doc="Path to a conformal calibration JSON; required with conformal_alpha."),
    FlagSpec("conformal_escalate", bool, False, doc="Mark an abstention for escalation instead of silent abstention."),
    FlagSpec("decompose", bool, False, doc="Plan a multi-hop question into at most three grounded hops before the J20 router; a fallback continues the normal pipeline."),
)
_SPECS_BY_NAME = {spec.name: spec for spec in FLAG_SPECS}


def _as_float(spec: FlagSpec, value: Any) -> Any:
    """Accept 1 for a float flag as 1.0; a string is still a type error."""
    if spec.kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _require_type(spec: FlagSpec, value: Any) -> None:
    """Reject the wrong type, including True for an integer flag."""
    wrong_bool = isinstance(value, bool) != (spec.kind is bool)
    if wrong_bool or not isinstance(value, spec.kind):
        raise FlagError(
            f"flag {spec.name!r} expects {spec.kind.__name__}, "
            f"got {type(value).__name__}: {value!r}")


def _check_type(spec: FlagSpec, value: Any) -> Any:
    """Resolve the optional default, coerce ints to floats and enforce the type."""
    if value is None and spec.optional:
        return None
    value = _as_float(spec, value)
    _require_type(spec, value)
    if spec.kind is float and not math.isfinite(value):
        raise FlagError(f"flag {spec.name!r} must be finite, got {value!r}")
    return value


def _check_choices(spec: FlagSpec, value: Any) -> None:
    if spec.choices is not None and value not in spec.choices:
        raise FlagError(f"flag {spec.name!r} must be one of {list(spec.choices)}, got {value!r}")


def _check_blank(spec: FlagSpec, value: Any) -> None:
    if spec.kind is str and not value.strip():
        raise FlagError(f"flag {spec.name!r} must not be blank")


def _check_minimum(spec: FlagSpec, value: Any) -> None:
    too_small = value < spec.minimum or (spec.strict_minimum and value == spec.minimum)
    if too_small:
        relation = ">" if spec.strict_minimum else ">="
        raise FlagError(f"flag {spec.name!r} must be {relation} {spec.minimum}, "
                        f"got {value!r}")


def _check_range(spec: FlagSpec, value: Any) -> None:
    if spec.minimum is not None:
        _check_minimum(spec, value)
    if spec.maximum is not None and value > spec.maximum:
        raise FlagError(f"flag {spec.name!r} must be <= {spec.maximum}, got {value!r}")


def _check_value(spec: FlagSpec, value: Any) -> Any:
    """Enforce choices, non-blank strings and the numeric range."""
    _check_choices(spec, value)
    _check_blank(spec, value)
    _check_range(spec, value)
    return value


def _check(spec: FlagSpec, value: Any) -> Any:
    checked = _check_type(spec, value)
    if checked is None and spec.optional:
        return None
    return _check_value(spec, checked)


class Flags:
    """Immutable, validated flag values; unspecified flags take the baseline default."""

    def __init__(self, values: Optional[Mapping[str, Any]] = None):
        values = dict(values or {})
        unknown = sorted(set(values) - set(_SPECS_BY_NAME))
        if unknown:
            raise FlagError(
                f"unknown flag(s) {unknown}; known flags: {sorted(_SPECS_BY_NAME)}")
        resolved = {s.name: _check(s, values.get(s.name, s.default)) for s in FLAG_SPECS}
        for broken, message in _COMBINATIONS:
            if broken(resolved):
                raise FlagError(message)
        object.__setattr__(self, "_values", resolved)

    def __getattr__(self, name: str) -> Any:
        values = self.__dict__.get("_values", {})
        if name in values:
            return values[name]
        raise AttributeError(f"unknown flag {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("Flags are immutable; build a new Flags with with_changes()")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Flags) and self._values == other._values

    def __hash__(self) -> int:
        return hash(tuple(self._values.items()))

    def __repr__(self) -> str:
        return f"Flags({self._values!r})"

    def with_changes(self, **changes: Any) -> "Flags":
        return Flags({**self._values, **changes})

    def to_manifest(self) -> dict:
        """Every flag with its resolved value, for ``run-manifest.json``."""
        return dict(self._values)


def load_flags(path: Any) -> Flags:
    """Read flags from a JSON object file; a non-object document is an error."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise FlagError(f"flag file {str(path)!r} must hold a JSON object")
    return Flags(data)
