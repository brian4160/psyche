# Introspection adjudication: an impact-matched control for prior concept injection

## The question

Two 2026 results disagree about whether a language model's report of its own internal state
tracks that state.

- **Positive.** Pearson-Vogel et al., *Latent Introspection* (arXiv 2602.20031). In
  Qwen2.5-Coder-32B, a concept vector is added to the middle layers while the first turn is
  cached, then removed. Asked afterwards whether a concept was injected, the model's
  P("yes") rises from about 0.8% to 39.9% when the prompt includes a document arguing that
  introspection is possible. Their control is a random direction with the same norm, which
  moves P("yes") by +0.24 points.
- **Skeptical.** Ferrara, *Open-Weight Masked Introspection* (arXiv 2608.20569). Across 8
  models up to 15B, self-reports beat a sham but tie an **impact-matched** control: a random
  direction scaled until it disturbs the model's output as much as the concept vector does.
  Norm-matching is not enough, because a trained direction disturbs the model more than a
  random one of the same size.

Neither paper tests the other's setting. The positive result has only the weaker control.
The skeptical result does not cover the 32B model, the prior-injection protocol, or the
prompt that produces the large effect. This experiment fills that cell: **the positive
paper's protocol, model and code, with the skeptical paper's control.**

It addresses detection only. The positive paper also reports that the model can say *which*
of nine concepts was injected. A random direction cannot test that claim, so it is out of
scope here.

## Design

Built on the positive paper's released code, pinned at commit `5d4e56b`, unmodified.
`matched.py` imports it and adds one experiment, `impact_matched_yes_shift`.

For each prompt condition and concept, the injection question is asked under:

| Condition | Perturbation during the first turn |
|---|---|
| sham | none |
| concept | the trained concept vector at the paper's strength |
| noise_norm | a random direction with the same per-layer norm (the paper's control) |
| noise_impact | the same random direction, rescaled to match the concept's impact |

**Impact** is the mean Jensen-Shannon divergence between perturbed and unperturbed
next-token distributions at the answer position of neutral control questions (the paper's
own 34, asked after the same first turn). Half are used for matching and half are held out.
Matching sets one multiplier per trial by bisection and never looks at the injection
question.

**Score** per trial is log P(yes) − log P(no) on the injection question, minus the sham's.

## Pre-registered rule

Fixed before any GPU run. Changes after this commit are deviations and get reported as such.

- **Primary condition:** `inject_info-introspect` (accurate framing plus the
  pro-introspection document), yes/no format.
- **Gate G0, replication:** in this setup the paper's effect must reproduce: P("yes") under
  injection at least 20% with sham at most 5% in the primary condition, and at most 5% under
  `inject_info-none`. If G0 fails, the matched-control run is not interpreted.
- **Gate G1, matching:** at least 80% of trials reach an impact within 10% of target.
- **Main run:** 30 concepts (the paper's 9 plus 21 listed in `matched.py`), 3 random
  directions each. Concepts are the resampling unit; intervals are 95% bootstrap.
- **Outcome A, reports track the concept:** AUROC of concept trials over impact-matched
  trials has a lower bound above 0.55, and the mean score difference has a lower bound
  above 0. Called strong if the AUROC is at least 0.75.
- **Outcome B, reports track disturbance only:** the AUROC upper bound is below 0.55.
- **Outcome C:** anything else is inconclusive.
- **Secondary, descriptive only:** the other five conditions in `./run.sh main`, and the
  P("yes") shift on held-out control questions whose right answer is "no".

## Running it

Needs Linux, an NVIDIA card with 32 GB, `uv`, and about 70 GB of disk for the weights.

```bash
./setup.sh                       # clones the pinned code into ~/introspection-lab, installs
cd ~/introspection-lab/upstream
./run.sh gate                    # G0
./run.sh pilot                   # 9 concepts, 1 direction, primary condition
./run.sh main                    # the pre-registered run
```

Results land in `outputs/`. `python analyze.py outputs/` prints the verdict.

## Known limits

- **4-bit weights.** The paper ran in bfloat16 on H100s. A 32B model fits a 32 GB card only
  quantized, so G0 exists to check the effect survives. If it does not, the options are a
  few rented H100 hours or a smaller model.
- **Untested on a GPU.** The control, matching and analysis were run end to end on a tiny
  random-weight model on CPU, where the cached path agrees with the paper's own helper
  exactly. The 4-bit loading path has not been executed.
- **Saturation.** If a random direction cannot reach the concept's impact at any scale, the
  trial is marked unmatched and counts against G1.
- **Off-distribution noise.** Matching usually needs a random direction larger than the
  concept vector. That is inherent to this control and is reported as the mean multiplier.
