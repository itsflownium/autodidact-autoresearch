# Pilot campaign: 50M GPT on TinyStories

A four-proposal PatchRCT campaign on a small GPT trained from scratch, run to check that the
Autodidact loop works end to end on a real trainer and GPU. It is a smoke test of the pipeline,
not a benchmark of PatchRCT against other decision rules.

Raw export: [`pilot-50m-tinystories.json`](pilot-50m-tinystories.json).

## Result

One of four proposals was promoted. The accepted parent moved from `890b6dd` to `fd20afa`
(`GRAD_CLIP` 1.0 → 0.5, AdamW `BETA2` 0.95 → 0.98). Every paired comparison in the campaign had a
positive gain, so all four candidates beat the parent on every seed tested.

| # | Proposal | Min useful gain | Furthest stage | Final P(gain > min) | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | QK-norm (parameter-free RMSNorm on q and k) | 0.010 | cheap | 1.000 | Rejected: throughput regression over the 10% resource gate |
| 2 | Warmup 5% → 10%, LR floor 10% → 30% of peak | 0.005 | intermediate | 0.543 | Rejected: seed pool exhausted below 0.80 |
| 3 | Residual-scaled init (0.02/√(2·n_layer) on `c_proj`) | 0.005 | intermediate | 0.693 | Rejected: seed pool exhausted below 0.80 |
| 4 | Grad clip 1.0 → 0.5, AdamW beta2 0.95 → 0.98 | 0.003 | full | 0.9987 | **Promoted** (promotion threshold 0.95) |

Gain is parent validation loss minus candidate validation loss on the protected split, so positive
means the candidate is better.

## Paired gains by stage

| # | Cheap (seed 11) | Intermediate (seeds) | Full (seeds 11, 23, 37) |
| --- | --- | --- | --- |
| 1 | +0.2884 | — | — |
| 2 | +0.2812 | +0.3105, +0.0480, +0.2089, +0.3306, +0.0947 (11, 23, 37, 53, 71) | — |
| 3 | +0.2804 | +0.3458, +0.1901, +0.4574, +0.5545, +0.3563 (11, 23, 37, 53, 71) | — |
| 4 | +0.0682 | +0.1748, +0.0811, +0.0965 (11, 23, 37) | +0.0814, +0.0476, +0.0471 |

The intermediate stage starts with 2 pairs and adds seeds from the pool while the posterior sits
between the rejection (0.10) and continuation (0.80) probabilities. P2 and P3 used all five seeds
without reaching 0.80. P4 crossed 0.80 after three.

## Why P2 and P3 were rejected

Every posterior above reproduces exactly from these gains with `useful_gain_posterior` and the
default `PatchRCTPolicy`. That policy uses a normal prior on the gain with mean 0 and standard
deviation 0.01. The prior suits effects near 0.01 in loss units, but this campaign's gains were
5–50 times larger. The prior therefore dominated the posterior:

| # / stage | Raw mean gain | Posterior mean | P(gain > min) |
| --- | --- | --- | --- |
| 2 / intermediate | 0.199 | 0.0061 | 0.543 |
| 3 / intermediate | 0.381 | 0.0100 | 0.693 |
| 4 / intermediate | 0.117 | 0.0125 | 0.842 |
| 4 / full | 0.059 | 0.0256 | 0.9987 |

The posterior pulled P3's mean of 0.381 down to 0.010, and P2's down to 0.006, which is barely
above its 0.005 threshold.

### Replay with wider priors

The intermediate-stage decisions were replayed from the recorded gains, adding seeds in pool order
exactly as the controller does, with only `prior_standard_deviation` changed. Each cell gives the
probability at the deciding look and the number of seed pairs used.

| Prior SD | P2 intermediate | P3 intermediate | P4 intermediate | P4 full |
| --- | --- | --- | --- | --- |
| 0.01 (default) | 0.5430 (5): reject | 0.6935 (5): reject | 0.8418 (3): continue | 0.998713 (3): promote |
| 0.05 | 0.8918 (3): continue | 0.9592 (2): continue | 0.9715 (2): continue | 0.999999 (3): promote |
| 0.10 | 0.9703 (3): continue | 0.9958 (2): continue | 0.9918 (2): continue | 0.999999 (3): promote |
| 0.30 | 0.8869 (2): continue | 0.9995 (2): continue | 0.9958 (2): continue | 1.000000 (3): promote |

With any of the wider priors, P2 and P3 would have advanced to the full stage, where they were
never run. So the replay cannot say whether either would have been promoted. P4 promotes under all
four settings against its recorded parent, but an earlier promotion of P2 or P3 would have changed
that parent. The rejections of P2 and P3 therefore come from the prior's scale, not from
seed-to-seed variance. Read the campaign as evidence that the gates run correctly, not that they
picked the best change. P4's 0.9987 is the modelled probability that its mean paired gain exceeds
0.003 on dev evidence. It is not a probability of improving on every seed, and it is not evidence
of sealed generalization.

### Seed noise

The policy's gain-noise floor (`seed_noise_standard_deviation`) is 0.004654. The workspace audit
reports the spread of the original parent's dev loss across seeds as follows:

| Stage | Parent dev loss by seed (11 / 23 / 37 / 53 / 71) | Sample SD |
| --- | --- | --- |
| Cheap | 5.73985 / — / — / — / — | not estimable |
| Intermediate | 4.93834 / 4.59760 / 4.85745 / 4.90521 / 4.86366 | 0.13534 |
| Full | 4.06870 / 4.04678 / 4.10637 / — / — | 0.03014 |

This is parent-loss spread, not paired-gain spread. Matched seeds cancel shared fluctuations, so it
is not a direct replacement for the floor. It does show that this target is far noisier than the
scale the default prior and floor assume. These per-run losses come from the ledger but are not in
the JSON export here.

## Setup

| Item | Value |
| --- | --- |
| Autodidact | v0.1.0, `patch_rct` decision mode |
| Target | `tinystories-gpt-50m`: GPT, 8 layers, 8 heads, 512 dim, 512 block size, 51,192,320 parameters (cap 55,000,000) |
| Editable paths | `model/model.py`, `model/train.py` |
| Data | `roneneldan/TinyStories`, GPT-2 BPE; 45,000,000 public train tokens; protected `dev`, `promotion` and `sealed_final` splits of 1,500,000 tokens each |
| Metric | `validation_loss`, lower is better |
| Stage budgets | cheap 1.5M train / 250k eval tokens, 1 pair; intermediate 3M / 500k, 2 initial pairs; full 6M / all eval tokens, 3 pairs |
| Seed pool | 11, 23, 37, 53, 71 |
| Hardware | 1× NVIDIA L4 (24 GB); 57,543 training tokens/s across the campaign's fresh runs |
| Researcher | The Qualia workspace chat agent, set to GLM-5.3, wrote each patch inside `editable_paths` |

The stage budgets are pilot values, scaled down from the CLI defaults of 2M/6M/20M. The campaign
was driven by a workspace script that calls `PairedExperimentRunner`, `PatchRCTController` and the
ledger directly. It did not use `autodidact-orchestrator` or an `autodidact-agent` researcher
adapter, so the autonomous orchestrator path is still unexercised on a real target.

## Compute and evidence

| Item | Value |
| --- | --- |
| Paired comparisons | 20 |
| Run records | 40: 29 fresh, 11 reused exact parent results |
| Training tokens consumed | 97,500,000 (fresh runs only) |
| Run time | 1,983.75 s (~33 min) of train and eval across the fresh runs; 1,694.38 s of that was training |
| Ledger span | 53.74 min from first to last event, including researcher time |
| Estimated run cost | ~$0.52 at $0.94/hr (an estimate, not the provider bill) |
| Ledger | `ledger-71a47b1253474a93a107d14bad32706b`, 247 events, verified |
| Ledger head event SHA-256 | `551b831ce31c71dcecd9611501926efd789c8e561c40dcd75d3bf0d65f1150d4` |

The token total matches the stage budgets: 63M candidate tokens plus 34.5M for nine unique parent
runs. The 11 reused records carry 610.04 s of wall time copied from their source runs, which is not
counted again. An earlier figure of 23,221 tokens/s came from a 512k-token smoke run that included
startup. The campaign itself trained at 57,543 tokens/s, or 49,149 tokens/s including evaluation,
which is consistent with the run time above.

## Limitations

- One campaign, four proposals, one target. This shows the pipeline works; it does not show that
  PatchRCT makes better decisions than the greedy arm. Use the
  [three-arm study](../three-arm-study.md) for that.
- The prior scale was left at its default and did not match this target's effect sizes. P2 and
  P3 never ran at the full stage, so whether they would have been promoted is unknown.
- Gains from different stages use different training and eval budgets, so they should not be
  compared directly.
- The researcher set each proposal's minimum useful gain, and those thresholds strongly
  affect P.
- The promoted parent has not yet been evaluated on the `sealed_final` split. The planned run
  (both commits at 6M tokens, seeds 11, 23, 37) is estimated at 12–15 minutes on one L4.

## Reproduce

The ledger lives in the Qualia workspace, not in this repository:

```bash
cd target-50m-gpt
autodidact-ledger --path artifacts/campaign/ledger.sqlite3 verify
autodidact-ledger --path artifacts/campaign/ledger.sqlite3 summary
```

Expected: 247 events, head hash `551b831c…f1150d4`, verified.

To recompute the posteriors from the JSON export:

```python
import json
from autodidact.controller import PatchRCTPolicy, useful_gain_posterior

data = json.load(open("docs/results/pilot-50m-tinystories.json"))
p4 = data["proposals"][3]
full_gains = tuple(g["objective_gain"] for g in p4["paired_gains"][-3:])
print(useful_gain_posterior(full_gains, minimum_useful_gain=0.003, policy=PatchRCTPolicy()))
# probability_exceeds_minimum ≈ 0.9987
```

In the JSON, `paired_gains` lists each proposal's gains in stage order (cheap, then intermediate,
then full) without a stage field. The per-stage table above shows where each stage begins.
