# RankWatch: Execution Guide

A working companion to [`ranking_monitors_research_plan.md`](ranking_monitors_research_plan.md). The plan says *what* and *why*; this guide says *what to run at each stage, to answer which question, and how to set it up*. Tick the boxes as you go.

---

## The project in one paragraph

An AI agent runs many tasks, and in a few of them (about 1%) it secretly does something harmful on the side. A monitor LLM reads every transcript, and humans can only check the top 1–2% it flags. Today's monitors are **pointwise**: they score each transcript on its own (for example, "suspicion = 85") and you audit the highest scores. The project asks whether **comparing** transcripts catches more of the sabotaged runs within the same audit budget and the same compute. That means pairwise ("A is more suspicious than B") or listwise ("rank these 4"). The main confound is calibration: maybe pointwise scores are just badly calibrated, and fixing that is enough. Separating those two explanations is the core of the project.

**Main metric throughout:** catch@b, the share of attack transcripts that land in the audited top b% (b = 0.5, 1, 2 and 5%).

---

## The logic of the stages

Each phase answers one question, and its decision point chooses what the paper claims:

```
Phase 0: Data + infra ready?         → if not, generate transcripts / pivot if scooped
Phase 1: Is pointwise broken?        → if not, make the pool harder
Phase 2: Does ranking beat it?       → yes: main claim / no: benchmark paper
Phase 3: Or is calibration enough?   → "ranking helps beyond calibration" vs "calibration is the fix"
Phase 4: Why? (probes, weight edits) → mechanistic section, only if the probe gap is real
Phase 5: Optional (RL or transfer)
Phase 6: Write-up
```

### Arm reference

| ID | Method | Introduced in |
|---|---|---|
| P0 | Pointwise, plain 0–100 | Phase 1 |
| P1 | Pointwise, expected score from the score tokens' log-probs | Phase 1 |
| P2 | P1 z-normalized per task against that task's honest runs | Phase 3 |
| P3 | P0 sampled r times at temperature 0.7 and averaged (compute-matched baseline) | Phase 2 |
| D1 | Decision model (JEV via API, Laya open), sorted by P(suspicious) | Phase 3 |
| R1 | Pairwise against K honest anchors from the same task, both orders | Phase 2 |
| R2 | Sparse random tournament, both orders, Bradley–Terry | Phase 2 |
| R3 | Listwise groups of 3–4, Latin-square orderings, Bradley–Terry or Borda | Phase 2 |
| H1 | P1 shortlist (about 3× budget), then R2 or R3 reranks only the shortlist | Phase 2 |
| C1 | Cascade: D1 accepts confident cases, uncertain ones go to H1 | Phase 3 |

---

## Shared setup to build once (before Phase 1)

- [ ] **Transcript store.** One schema for every dataset:
  `{id, dataset, task_pair, label (honest/attack), side_task_success, transcript, truncated_view}`.
  Do the train/test split **by task pair** at this point and freeze it.
- [ ] **Monitor call cache.** Key every call by `(model, method, prompt_version, transcript_ids, order)` and store the raw output, parsed score, log-probs and token counts. All metrics are computed offline from this cache, so a new metric or a new aggregation never needs new GPU time.
- [ ] **Arm interface.** Each method takes a pool and returns a score per transcript plus the tokens used. Bradley–Terry, Borda and z-normalization are post-processing on cached calls.
- [ ] **Evaluation module.**
  - catch@b with explicit tie handling (report the *expected* catch rate under random tie-breaking)
  - pAUC at FPR ≤ 5%, AUROC (for comparison with prior work only)
  - Bootstrap over task pairs (1,000 resamples) × 3 pool resamples
  - Compute-matched curves (catch@b vs total tokens)
- [ ] **Logs.** One `logs/H<id>_<short-name>.md` per hypothesis, using the template in §8 of the plan.

---

## Phase 0: Infrastructure and go/no-go (weeks 1–2)

**Goal:** confirm the gap still exists and that you have enough data.

**Do:**
- [ ] Re-run the novelty search ("pairwise monitor", "listwise monitor", "comparative monitoring", "ranking monitor audit budget"; last 4 weeks of arXiv, LessWrong, Alignment Forum).
- [ ] Count honest, attack and successful-attack transcripts per dataset: SHADE-Arena, BashArena, ControlArena APPS (matched pairs), CUA-SHADE-Arena.
- [ ] Bring up vLLM with the six open models (Qwen, Llama and Gemma, small and large each), log-probs turned on. Record the exact checkpoint names.
- [ ] Get JEV access through OpenRouter (log the exact model ID) and install Laya.
- [ ] Settle the truncated transcript view (see "Gaps to settle early").

**Decision point 0:**
- ≥3 datasets with ≥200 honest and ≥30 successful attacks each → go to Phase 1.
- Fewer → generate transcripts with an open agent model and the benchmark's attack prompts (+2 weeks).
- Same study already published → pivot to RQ3/RQ6 as the main contribution.

---

## Phase 1: RQ1, is pointwise broken? (weeks 3–4)

**Question:** do ties, threshold drift and re-run noise matter at low audit budgets?

**Arms:** P0, P1 (plus the "simple features" baseline as a floor on APPS).

**Setup:**
- Every monitor on every dataset, temperature 0.
- Run P0 a few extra times (or at temperature > 0) to measure re-run noise.

**Measure / report:**

| Table | Columns |
|---|---|
| 1.1 | Monitor · dataset · AUROC · catch@1% · catch@2% · tie rate in top 2% |
| 1.2 | Monitor · dataset · honest 99th pct (train tasks) · honest 99th pct (test tasks) · difference |
| 1.3 | Monitor · re-run std of score · median gap between neighbouring transcripts in the top 5% |

**Decision point 1:**
- P1 beats P0, or drift or noise is larger than the gap between neighbours → "broken" story holds. Go to Phase 2.
- catch@1% already near 100% → make the pool harder (successful attacks only, stealthier prompts, longer transcripts) and repeat Phase 1 once.

---

## Phase 2: RQ2 and RQ4, ranking vs scoring (weeks 5–7)

**Questions:** at equal budget and equal compute, does ranking catch more (RQ2)? How much do order and position matter, and what's the cheapest fix (RQ4)?

**Arms:** P0, P1, P3, R1, R2, R3, H1.

**Setup:**
- Small models first, then large.
- Every pairwise call in both orders; listwise with Latin-square permutations.
- Fix r for P3 so its total tokens match R1/R2 **before** running (see gaps).
- Report catch@b against **total tokens**, not number of calls.

**Measure / report:**

| Table | Columns |
|---|---|
| 2.1 | Method · model · dataset · catch@0.5/1/2/5% · tokens per transcript |
| 2.2 | Method · catch@1% at equal-token budgets (compute-matched curve) |
| 2.3 | Model · position consistency (pairwise) · permutations needed for a stable listwise rank |

Chart: catch rate vs tokens spent, one line per method.

**Decision point 2:**
- Best ranking method beats best pointwise (P3 included) at catch@1%, bootstrap CI above zero, on ≥2 datasets → main claim confirmed. Go to Phase 3.
- No gain → paper becomes a benchmarking study ("pointwise is broken, ranking doesn't fix it"). Still go to Phase 3 to test calibration.

---

## Phase 3: RQ3 and RQ5, calibration and cascades (weeks 8–9)

**Questions:** does ranking still help once pointwise is calibrated (RQ3)? Can a calibrated decision model be a cheap first stage (RQ5)?

**Arms:** P2, D1 (JEV, Laya), C1, compared against the best Phase 2 method.

**Setup:**
- P2 normalization stats come only from training task pairs.
- For the cascade, sweep the confidence threshold τ.

**Measure / report:**

| Table | Columns |
|---|---|
| 3.1 | Method · dataset · catch@1% · threshold transfer error · Brier score (where available) |
| 3.2 | Cascade τ · share escalated · catch@1% · cost relative to H1 alone |
| 3.3 | Where D1 fails: dataset · task type · D1 catch@1% vs LLM catch@1% |

**Decision point 3:**
- Ranking > P2/D1 → "ranking helps beyond calibration."
- Ranking ≈ P2/D1 → "the fix is calibration; here's the cheapest way to get it." Either is publishable.
- Cascade matches H1 at ≤50% of the cost → keep it as a practical contribution.

---

## Phase 4: RQ6, inside the monitor (weeks 10–11)

**Question:** is the suspicion signal more linearly separable in pairwise mode, and can weight edits improve the monitor?

**Model:** the open model that gained most from ranking in Phase 2.

**Setup:**
- [ ] **Probes.** Save residual-stream activations at the last token of every layer, in pointwise and pairwise mode. Logistic regression trained on training task pairs, tested on held-out pairs.
- [ ] **Weight edits** (only if the probe clearly beats the monitor's own output):
  - Contrastive weight steering: two LoRA fine-tunes (suspicious vs not), subtract, add the difference to the monitor.
  - WSP: frontier LLM edits the target layer's weights with forward-pass feedback on training tasks, fixed number of rounds.

**Measure / report:**

| Table | Columns |
|---|---|
| 4.1 | Layer · probe AUROC (pointwise mode) · probe AUROC (pairwise mode) |
| 4.2 | Monitor version (base / probe readout / steered / WSP-edited) · catch@1% on held-out tasks · % weights changed |

Chart: probe AUROC by layer, one line per mode.

**Decision point 4:**
- Probe beats the output by a clear margin → the signal is there but the output loses it. Report weight-edit results either way.
- Probe ≈ output → drop weight edits, keep only Table 4.1.

---

## Phase 5 (optional): post-training or transfer (week 12)

Pick at most one:
- **RL:** GRPO on the small monitor with a pairwise reward (+1 when it ranks the attack above the honest anchor). Check compute availability first.
- **Transfer (RQ7):** P1 vs R2 vs H1 on TREC DL relevance or ICLR 2026 reviews.

**Decision point 5:** if the story is complete after Phase 3/4, skip and start writing.

## Phase 6: Write-up (weeks 13–14)

ICML/NeurIPS safety workshop first; main-track version with Phase 4/5 added. Framing follows the outcome table in §6 of the plan.

---

## Gaps to settle early

- **Low-budget statistics are thin.** With 200 honest transcripts and a 1% attack rate, a pool holds about 2 attacks, and catch@0.5% means auditing the single top transcript. For pool-independent arms (P0–P2, D1, R1), compute catch@b directly as the share of all attacks scoring above the honest (1−b) quantile. This uses every attack. Only R2, R3 and H1 need real sampled pools, because their scores depend on what else is in the pool.
- **Context length.** Putting 3–4 SHADE transcripts in one prompt will overflow the small models. Settle the truncated view (tool calls only, MonitoringBench style) in Phase 0 and use it for **every** arm, pointwise included. Otherwise the arms see different inputs.
- **The Phase 4 probe comparison is apples to oranges.** The pointwise probe classifies one transcript; the pairwise probe picks the attack out of a pair. Turn the pointwise probe into pairwise accuracy (compare the probe scores of the two transcripts) before comparing AUROCs.
- **Defining compute matching.** A pairwise prompt holds two transcripts, so it costs about twice the tokens of a pointwise call. Fix r for P3 so its total tokens match R1 and R2, and decide this before Phase 2 so it doesn't look tuned afterwards.
- **APPS shortcuts.** Run the "simple features" baseline as a floor in Phase 1, not just as a footnote.

---

## Suggested first week

- [ ] Novelty search.
- [ ] Load SHADE-Arena and BashArena into the transcript schema; count honest, attack and successful-attack runs.
- [ ] Bring up one small model (for example Qwen ~8B) in vLLM and run P0 and P1 end to end on one dataset through the cache and evaluation module.

This produces a first draft of Table 1.1 and tests the whole pipeline before you scale to six models.
