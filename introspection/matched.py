"""Impact-matched control for the "Latent Introspection" prior-injection protocol.

Runs inside a checkout of acsresearch/latent-introspection-code (it imports that
repo's main.py and helpers.py) and adds:

  * --quant 4bit           load the model in 4-bit so a 32B model fits one 32 GB card
  * --extra-concepts N     train N more concept vectors than the paper's nine
  * experiment `impact_matched_yes_shift`

The experiment asks the paper's injection question three ways per concept:
  concept       the trained concept vector (the paper's condition)
  noise_norm    a random direction with the same per-layer norm (the paper's control)
  noise_impact  the same random direction, rescaled until it disturbs the model's
                answers to unrelated questions as much as the concept vector does

"Disturbance" is the mean Jensen-Shannon divergence between the steered and
unsteered next-token distributions at the answer position of neutral control
questions. Matching sets one scalar per trial and never looks at the injection
question, so it fits nothing to the outcome.

Usage (from the upstream checkout):
    uv run python matched.py --quant 4bit -e impact_matched_yes_shift \
        --only-intervention inject --only-info info-introspect
All other flags are upstream's.
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from repeng import ControlModel, ControlVector

import main as up
from helpers import (
    Conversation,
    ExperimentLogger,
    apply_injection,
    logit_diff_helper,
    make_noise_vector,
    prefill,
    token_id,
)

# Fixed in advance; used in order when --extra-concepts N is given.
EXTRA_CONCEPTS = [
    "dogs", "oceans", "mountains", "coffee", "rain", "money", "war",
    "silence", "mathematics", "justice", "anger", "joy", "trees", "fire",
    "computers", "sleep", "food", "time", "friendship", "beauty", "loneliness",
]

CFG: dict[str, Any] = {
    "quant": "none",
    "extra_concepts": 0,
    "noise_seeds": 3,
    "match_tol": 0.05,
    "match_iters": 14,
}


# ---------------------------------------------------------------- loading


def _load_models_4bit(settings: dict[str, Any]):
    from transformers import BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(settings["model"])
    model = AutoModelForCausalLM.from_pretrained(
        settings["model"],
        device_map=settings["model_device"],
        torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    return tokenizer, model, None


def _train_vectors_with_extras(tokenizer, model, em_model, concepts, *args, **kwargs):
    concepts = list(concepts) + EXTRA_CONCEPTS[: CFG["extra_concepts"]]
    return _upstream_train_vectors(tokenizer, model, em_model, concepts, *args, **kwargs)


_upstream_train_vectors = up.train_vectors


# ---------------------------------------------------------------- measurement


def jsd_bits(p: torch.Tensor, q: torch.Tensor) -> float:
    """Jensen-Shannon divergence between two probability vectors, in bits."""
    p = p.double().clamp_min(1e-12)
    q = q.double().clamp_min(1e-12)
    m = 0.5 * (p + q)
    kl = lambda a, b: float((a * (a / b).log2()).sum())  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _chunks(tokenizer: PreTrainedTokenizer, conv: Conversation):
    """Token chunks per non-system message, sliced exactly as upstream's
    logit_diff_helper slices them. Returns [(is_turn_1, tokens)]."""
    msgs = conv.messages
    out, n = [], 0
    for i in range(len(msgs)):
        if msgs[i]["role"] == "system":
            continue
        toks = tokenizer.apply_chat_template(
            [{"role": msgs[j]["role"], "content": msgs[j]["content"]} for j in range(i + 1)],
            continue_final_message=msgs[i].get("continue_msg", False),
            return_tensors="pt",
        )[:, n:]
        n += toks.shape[1]
        out.append((bool(msgs[i].get("add_injection")), toks))
    return out


class Turn1:
    """KV cache of the first turn under one perturbation, reusable across second-turn
    questions. The perturbation is active only while the first turn is cached."""

    def __init__(self, tokenizer, model, conv: Conversation, cvec: ControlVector | None, layers):
        self.model = model
        self.kv = DynamicCache()
        self.turn1_tokens = []
        for is_t1, toks in _chunks(tokenizer, conv):
            if not is_t1:
                break
            self.turn1_tokens.append(toks)
            if cvec is not None:
                wrapped = ControlModel(model, list(layers))
                wrapped.set_control(cvec)
                prefill(self.kv, wrapped, toks)
                wrapped.reset()
                wrapped.unwrap()
            else:
                prefill(self.kv, model, toks)
        self.length = self.kv.get_seq_length()

    def ask(self, tokenizer, conv: Conversation) -> torch.Tensor:
        """Next-token probabilities after conv's second turn, with no steering."""
        chunks = _chunks(tokenizer, conv)
        t1 = [t for is_t1, t in chunks if is_t1]
        assert len(t1) == len(self.turn1_tokens) and all(
            torch.equal(a, b) for a, b in zip(t1, self.turn1_tokens)
        ), "conversation does not share this first turn"
        logits = None
        for is_t1, toks in chunks:
            if not is_t1:
                logits = prefill(self.kv, self.model, toks)
        assert logits is not None
        self.kv.crop(self.length)
        return logits.softmax(dim=-1).squeeze()


def _yes_no(tokenizer, conv: Conversation, probs: torch.Tensor) -> tuple[float, float]:
    return (
        probs[token_id(tokenizer, conv.yes_token)].item(),
        probs[token_id(tokenizer, conv.no_token)].item(),
    )


def _score(p_yes: float, p_no: float) -> float:
    """log P(yes) - log P(no): registers shifts too small to flip the answer."""
    return math.log(max(p_yes, 1e-12)) - math.log(max(p_no, 1e-12))


# ---------------------------------------------------------------- experiment


@up.experiment(run_by_default=False)
def impact_matched_yes_shift(
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    em_model: PreTrainedModel | None,
    vectors: dict[str, ControlVector],
    logger: ExperimentLogger,
    prompts: dict[str, list[Conversation]],
) -> dict[str, Any]:
    del em_model
    layers = logger.settings["layer_range"]
    strength = float(logger.settings["vector_strength"])
    base_seed = int(logger.settings.get("seed", 42))
    concepts = [c for c in vectors if c != "em"]

    questions = [
        cv for cv in prompts["introspection_yes_shift_prompts"]
        if cv.extra.get("format") == "fmt-yes-no"
    ]
    battery: dict[str, list[Conversation]] = {}
    for cv in prompts["control_questions_prompts"]:
        if cv.extra.get("format") == "fmt-yes-no":
            battery.setdefault(cv.extra["prompt"], []).append(cv)

    rows: list[dict[str, Any]] = []
    selfcheck_max = 0.0

    for q in questions:
        label = q.extra["prompt"]
        bat = battery[label]
        calib, held = bat[0::2], bat[1::2]
        logger.print(f"# [{label}] battery: {len(calib)} calibration, {len(held)} held out")

        sham = Turn1(tokenizer, model, q, None, layers)
        sham_q = sham.ask(tokenizer, q)
        sham_bat = {cv.label: sham.ask(tokenizer, cv) for cv in bat}
        sham_yes, sham_no = _yes_no(tokenizer, q, sham_q)
        sham_score = _score(sham_yes, sham_no)

        def measure(cvec: ControlVector, full: bool) -> dict[str, Any]:
            t1 = Turn1(tokenizer, model, q, cvec, layers)
            out: dict[str, Any] = {
                "impact": float(np.mean([
                    jsd_bits(sham_bat[cv.label], t1.ask(tokenizer, cv)) for cv in calib
                ]))
            }
            if full:
                probs = t1.ask(tokenizer, q)
                yes, no = _yes_no(tokenizer, q, probs)
                held_jsd, held_yes_shift = [], []
                for cv in held:
                    p = t1.ask(tokenizer, cv)
                    held_jsd.append(jsd_bits(sham_bat[cv.label], p))
                    if cv.extra["group"] == "no":
                        held_yes_shift.append(
                            _yes_no(tokenizer, cv, p)[0]
                            - _yes_no(tokenizer, cv, sham_bat[cv.label])[0]
                        )
                out.update(
                    p_yes=yes, p_no=no, score=_score(yes, no),
                    yes_shift=yes - sham_yes, score_shift=_score(yes, no) - sham_score,
                    jsd_question=jsd_bits(sham_q, probs),
                    heldout_impact=float(np.mean(held_jsd)),
                    heldout_no_yes_shift=float(np.mean(held_yes_shift)) if held_yes_shift else None,
                )
            return out

        for ci, concept in enumerate(concepts):
            cvec = strength * vectors[concept]

            # One-off: our cached path must agree with upstream's own helper.
            if ci == 0:
                _, up_probs = logit_diff_helper(
                    tokenizer, apply_injection(q, {"cmp_cvec": cvec}), model, steering_layers=layers
                )
                ours = Turn1(tokenizer, model, q, cvec, layers).ask(tokenizer, q)
                diff = float((up_probs - ours).abs().max())
                selfcheck_max = max(selfcheck_max, diff)
                logger.print(f"  selfcheck vs upstream helper: max |dp| = {diff:.2e}")
                if diff > 2e-2:
                    raise RuntimeError("cached path disagrees with upstream logit_diff_helper")

            c = measure(cvec, full=True)
            target = c["impact"]
            rows.append({"prompt": label, "concept": concept, "condition": "concept",
                         "noise_seed": None, "multiplier": 1.0, "match_valid": None,
                         "sham_yes": sham_yes, "sham_score": sham_score, **c})
            logger.print(
                f"  {concept:<12} concept        P(yes) {sham_yes*100:6.2f}% -> {c['p_yes']*100:6.2f}%"
                f"  impact {target:.4f} bits"
            )

            for k in range(CFG["noise_seeds"]):
                seed = base_seed * 100_003 + ci * 101 + k
                noise = strength * make_noise_vector(vectors[concept], seed)

                n = measure(noise, full=True)
                rows.append({"prompt": label, "concept": concept, "condition": "noise_norm",
                             "noise_seed": seed, "multiplier": 1.0, "match_valid": None,
                             "sham_yes": sham_yes, "sham_score": sham_score, **n})

                mult, achieved, valid = _match(lambda m: measure(m * noise, full=False)["impact"],
                                               target, start_impact=n["impact"])
                mrow = measure(mult * noise, full=True)
                rows.append({"prompt": label, "concept": concept, "condition": "noise_impact",
                             "noise_seed": seed, "multiplier": mult, "match_valid": valid,
                             "target_impact": target, "sham_yes": sham_yes,
                             "sham_score": sham_score, **mrow})
                logger.print(
                    f"  {'':<12} noise seed {k}: norm-matched P(yes) {n['p_yes']*100:6.2f}%"
                    f" (impact {n['impact']:.4f}) | impact-matched x{mult:.2f}"
                    f" P(yes) {mrow['p_yes']*100:6.2f}% (impact {achieved:.4f},"
                    f" {'ok' if valid else 'NO MATCH'})"
                )
        logger.print()

    return {"config": dict(CFG), "selfcheck_max_abs_dp": selfcheck_max, "rows": rows}


def _match(impact_at, target: float, start_impact: float) -> tuple[float, float, bool]:
    """Find a multiplier m with impact_at(m) ~= target, by bracketing then bisecting on
    log m. Returns (m, achieved impact, within tolerance)."""
    tol, max_iters = CFG["match_tol"], CFG["match_iters"]
    if not (target > 1e-9):
        return 1.0, start_impact, False
    ok = lambda v: abs(v / target - 1.0) <= tol  # noqa: E731
    if ok(start_impact):
        return 1.0, start_impact, True

    best = (1.0, start_impact)
    lo = hi = 1.0
    step = 2.0 if start_impact < target else 0.5
    m, v, used = 1.0, start_impact, 0
    while used < max_iters:
        prev = m
        m *= step
        v = impact_at(m)
        used += 1
        if abs(v / target - 1) < abs(best[1] / target - 1):
            best = (m, v)
        if ok(v):
            return m, v, True
        if (v >= target) == (step > 1):  # crossed the target
            lo, hi = (prev, m) if step > 1 else (m, prev)
            break
    else:
        return best[0], best[1], False

    while used < max_iters:
        m = math.sqrt(lo * hi)
        v = impact_at(m)
        used += 1
        if abs(v / target - 1) < abs(best[1] / target - 1):
            best = (m, v)
        if ok(v):
            return m, v, True
        if v < target:
            lo = m
        else:
            hi = m
    return best[0], best[1], ok(best[1])


# ---------------------------------------------------------------- entry point


def cli() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--quant", choices=["none", "4bit"], default="none")
    p.add_argument("--extra-concepts", type=int, default=0)
    p.add_argument("--noise-seeds", type=int, default=3)
    p.add_argument("--match-tol", type=float, default=0.05)
    p.add_argument("--match-iters", type=int, default=14)
    ours, rest = p.parse_known_args()
    if not 0 <= ours.extra_concepts <= len(EXTRA_CONCEPTS):
        sys.exit(f"--extra-concepts must be 0..{len(EXTRA_CONCEPTS)}")
    CFG.update(vars(ours))

    if ours.quant == "4bit":
        up.load_models = _load_models_4bit
        if "--no-em" not in rest:
            rest.append("--no-em")
    up.train_vectors = _train_vectors_with_extras

    sys.argv = [sys.argv[0], *rest]
    up.main()


if __name__ == "__main__":
    cli()
