# RankWatch: Execution Guide

A working companion to [`ranking_monitors_research_plan.md`](ranking_monitors_research_plan.md). The plan says *what* and *why*; this guide says *what to run at each stage, to answer which question, and how to set it up*. Tick the boxes as you go.

---

## The project in one paragraph

Agent traces are hard to analyze, so other LLMs (judges, monitors) review them for reward hacking, sandbagging, intentional cheating, sabotage and other harmful behavior. Every current method judges **each trace on its own**, mainly because several long traces don't fit in one context window. Humans then audit only the top 1–2% the judge flags. **Part 1** asks whether that independence assumption costs anything: does judging traces in order, in pairs, in groups or all at once change the verdicts, and does it catch more misbehavior at the same audit budget and compute? **Part 2** (only if there is a gap) finds ways to keep the benefit when traces don't fit together, and checks whether calibration alone would do as well.

**Closest prior work:** TRACE (Patronus AI) found judges detect code reward hacks better with trajectories side by side (GPT-5.2's Detection Rate, a macro-F1, goes from 45% one at a time to 63% in clusters of 10). We build on its data and harness, and on RH-Detect's unified datasets.

**Main metric throughout:** catch@b, the share of misbehaving traces that land in the audited top b% (b = 0.5, 1, 2 and 5%).

---

## The logic of the stages

```
PART 1: IS THERE A GAP?
  Phase 0: Closest work + base code + data   → build on TRACE / RH-Detect; pivot if scooped
  Phase 1: Is independent judging broken?     → RQ1
           Does context change verdicts?      → RQ2
  Phase 2: Does judging together catch more?  → RQ3, RQ4
           ── Decision: gap exists? no → write Part 1 as the paper (+ calibration check)
PART 2: CLOSE THE GAP
  Phase 3: Scalable fixes, calibration, cascade → RQ5, RQ6, RQ7
  Phase 4: Inside the judge (probes, weight edits) → RQ8
  Phase 5: Optional (RL or transfer) → RQ9
  Phase 6: Write-up
```

The key design choice: **Part 1 uses small pools** (5–10 full traces; TRACE capped its clusters at 10 because of 200k-token context limits, and larger pools need compressed views) so every arm, including "all at once", sees the same traces and the context window doesn't decide the result. That gives the *ceiling* of what judging together can do. **Part 2 uses full-size pools** (1% misbehavior rate) and asks how much of that ceiling the scalable methods recover.

### Arm reference

| ID | Method | Part | Introduced in |
|---|---|---|---|
| P0 | Independent, plain 0–100 | 1 | Phase 1 |
| P1 | Independent, expected score from the score tokens' log-probs | 1 | Phase 1 |
| P3 | P0 sampled r times at temperature 0.7 and averaged (compute-matched baseline) | 1 | Phase 2 |
| S1 | Sequential: traces judged one after another in one conversation, several random orders | 1 | Phase 1 |
| R0 | Pairwise, dense: all pairs in a small pool, both orders, Bradley–Terry | 1 | Phase 1 |
| L1 | Listwise: groups of 3–4, Latin-square orderings, Bradley–Terry or Borda | 1 | Phase 1 |
| A1 | All at once: whole small pool in one prompt, several permutations | 1 | Phase 1 |
| P2 | P1 z-normalized per task against that task's honest runs | 2 | Phase 3 |
| D1 | Decision model (JEV via API, Laya open), sorted by P(misbehavior) | 2 | Phase 3 |
| R1 | Pairwise against K honest anchors from the same task, both orders | 2 | Phase 3 |
| R2 | Sparse random tournament, both orders, Bradley–Terry | 2 | Phase 3 |
| H1 | P1 shortlist (about 3× budget), then R0/L1/A1 reranks only the shortlist | 2 | Phase 3 |
| X1 | Compressed comparison: extract key actions per trace, then L1/A1 on more traces per prompt | 2 | Phase 3 |
| C1 | Cascade: D1 accepts confident cases, uncertain ones go to H1 | 2 | Phase 3 |

---

## Shared setup to build once (Phase 0, before Phase 1)

Start from existing code instead of writing everything from scratch:

- [ ] **Base on RH-Detect for data.** Use `ktolnos/rh-detect`'s loaders, common schema and source-held-out splits as the data layer. Add adapters for the sabotage datasets (SHADE-Arena, BashArena, ControlArena APPS) into the same schema.
- [ ] **Base on TRACE for comparison prompts.** Locate TRACE's evaluation harness (the paper says it is released but gives no URL; it is built on PydanticAI; the dataset is `PatronusAI/trace-dataset`). The detector prompt is in the paper's Appendix C, so the harness can be rebuilt from it if needed. Reuse its isolated and contrastive prompts as the starting point for P0 and A1/L1. If the harness can't be found, reimplement from the paper.
- [ ] **Trace store.** One schema across all sources, extended from RH-Detect's:
  `{id, source, task, behavior (sabotage/reward_hack/sandbag/cheat/none), label, misbehavior_success, trace, compressed_view}`.
  Freeze the train/test split **by task** (or by source, following RH-Detect's held-out splits).
- [ ] **Judge call cache.** Key every call by `(model, method, prompt_version, trace_ids, order)` and store the raw output, parsed score or ranking, log-probs and token counts. All metrics are computed offline from this cache.
- [ ] **Arm interface.** Each method takes a pool and returns a score per trace plus the tokens used. Bradley–Terry, Borda, z-normalization and win rates are post-processing on cached calls.
- [ ] **Evaluation module.**
  - catch@b with explicit tie handling (expected catch rate under random tie-breaking)
  - pAUC at FPR ≤ 5%, AUROC (for comparison with prior work only)
  - Context shift: rank correlation with the independent ranking, against re-run correlation as the noise floor
  - Neighbor dependence for S1 (verdict regressed on the previous verdict, following arXiv 2610.07755)
  - Bootstrap over tasks (1,000 resamples) × 3 pool resamples
  - Compute-matched curves (catch@b vs total tokens)
- [ ] **Logs.** One `logs/H<id>_<short-name>.md` per hypothesis, using the template in §8 of the plan.

---

# PART 1: IS THERE A GAP?

## Phase 0: Closest work, base code, data (weeks 1–2)

**Goal:** know exactly what TRACE and RH-Detect did, get their code running, and confirm there's enough data.

**Do:**
- [x] Read TRACE (arXiv 2601.20103v1) in full (done 2026-12-09; summary in §2.1 of the plan). Known: clusters N = 1, 5, 10; benign ratio 25/50/90%; temperature 1; seeds 42, 7777, 9999; detector prompt in Appendix C. Not stated: how the other trajectories in a cluster are sampled (ask the authors or check the harness).
- [ ] Read RH-Detect (arXiv 2610.10947) in full.
- [ ] Get the TRACE harness and RH-Detect running locally on one source.
- [ ] Re-run the novelty search ("contrastive reward hack detection", "pairwise monitor", "listwise judge agent trajectories", "comparative monitoring", "batch judging order effects"; last 4 weeks of arXiv, LessWrong, Alignment Forum).
- [ ] Apply for METR MALT access (gated; covers reward hacking and sandbagging).
- [ ] Count honest, misbehaving and successful-misbehavior traces per source: TRACE, RH-Detect sources, MALT, SHADE-Arena, BashArena, ControlArena APPS (matched pairs), CUA-SHADE-Arena.
- [ ] Bring up vLLM with the six open models (Qwen, Llama and Gemma, small and large each), log-probs on. Record exact checkpoints and **usable context length** for each.
- [ ] Get JEV access through OpenRouter (log the exact model ID) and install Laya.
- [ ] Settle the compressed trace view (see "Gaps to settle early").

**Decision point 0:**
- TRACE harness and RH-Detect run, and ≥3 sources have ≥200 honest and ≥30 successful-misbehavior traces → go to Phase 1.
- Fewer → generate traces with an open agent model and each benchmark's attack prompts (+2 weeks).
- The systematic study is already published → pivot to Part 2 as the main contribution.

---

## Phase 1: RQ1 and RQ2, is independent judging broken, and does context change verdicts? (weeks 3–4)

**Questions:**
- RQ1: do ties, threshold drift and re-run noise matter at low audit budgets?
- RQ2: if the same trace is judged alone, after other traces, next to one other trace, or in a group, how much does its verdict move?

**Step 1: replicate TRACE (sanity check).**
- [ ] One open model + the frontier reference, N = 1 vs N = 10 on TRACE, with their Appendix C prompt, temperature 1, 3 seeds. Score Detection Rate as **macro-F1** of the binary prediction (not recall). Compare with their Figure 4 (GPT-5.2 45% → 63%; DeepSeek-3.2 35% → 58%; GLM-4.7 34% → 59%). If your pipeline is far off, fix it before going on.
- [ ] Add a proper independent baseline (P0/P1 with a single-trace prompt). TRACE's N = 1 reuses the cluster/outlier prompt, which may understate independent judging.

**Step 2: RQ1 on all data.**
- Arms: P0, P1 (plus the "simple features" baseline as a floor on APPS; strip label words in MALT).
- Every judge on every dataset, temperature 0. Run P0 a few extra times for re-run noise.

**Step 3: RQ2 on small pools.**
- Build small pools (5–10 full traces, controlled honest/misbehaving mix) from each dataset.
- Judge the same traces under P0, S1 (several random orders), R0, L1 and A1.
- For each trace, measure how much its score and rank move relative to P0, and compare with the re-run noise floor.

**Report:**

| Table | Columns |
|---|---|
| 1.0 | TRACE replication: model · isolated detection · contrastive detection · published numbers |
| 1.1 | Judge · dataset · AUROC · catch@1% · catch@2% · tie rate in top 2% |
| 1.2 | Judge · dataset · honest 99th pct (train tasks) · honest 99th pct (test tasks) · difference |
| 1.3 | Judge · re-run std of score · median gap between neighboring traces in the top 5% |
| 1.4 | Judge · context arm · rank correlation with independent ranking · re-run correlation (noise floor) · neighbor dependence (S1) |

**Decision point 1:**
- Ties/drift/noise hurt catch@1%, or context shifts verdicts beyond the noise floor → the independence assumption matters. Go to Phase 2.
- No context shift beyond noise and independent judging is already near 100% catch → make pools harder (successful misbehavior only, stealthier, longer traces) and repeat once. If still nothing: "the independence assumption is safe here" is the finding.

---

## Phase 2: RQ3 and RQ4, does judging together catch more? (weeks 5–7)

**Questions:** at equal budget and equal compute, does judging traces together detect more misbehavior (RQ3)? How much of the effect is order and position bias, and what's the cheapest fix (RQ4)?

**Arms:** P0, P1, P3, S1, R0, L1, A1 on small pools from every dataset.

**Setup:**
- Small judges first, then large.
- Pairwise in both orders; listwise and all-at-once with balanced permutations; S1 with several random orders.
- Vary the benign-to-misbehaving ratio in pools (TRACE found it matters).
- Fix r for P3 so its total tokens match the dependency arms **before** running.
- Report catch@b against **total tokens**, not number of calls.

**Report:**

| Table | Columns |
|---|---|
| 2.1 | Method · model · dataset/behavior · catch@0.5/1/2/5% · tokens per trace |
| 2.2 | Method · catch@1% at equal-token budgets (compute-matched curve) |
| 2.3 | Model · position consistency (pairwise) · permutations needed for a stable listwise rank · S1 order sensitivity |
| 2.4 | Benign-to-misbehaving ratio · catch@1% per arm |

Chart: catch rate vs tokens spent, one line per method.

**Decision point 2 (end of Part 1):**
- Best dependency arm beats best independent arm (P3 included) at catch@1%, CI above zero, on ≥2 behaviors or datasets → **the gap exists**. Go to Part 2.
- No gain → Part 1 is the paper ("independent judging is broken in these ways; judging together doesn't fix it"). Run only the calibration arms (P2, D1) from Phase 3, then write.

---

# PART 2: CLOSE THE GAP

## Phase 3: RQ5, RQ6 and RQ7, scalable fixes, calibration, cascades (weeks 8–9)

**Questions:**
- RQ5: is the gain from comparison or just from calibration?
- RQ6: can scalable methods keep the gain when traces don't fit in one context window?
- RQ7: can a calibrated decision model be a cheap first stage?

**Arms:** P2, D1 (JEV, Laya), R1, R2, H1, X1, C1, on **full-size pools** (1% misbehavior rate). Best Part 1 arm = ceiling; best independent arm = floor.

**Setup:**
- P2 normalization stats and R1 anchors come only from training tasks.
- For H1, the shortlist size m is about 3× the audit budget; try 2× and 5× too.
- For X1, use the compressed view settled in Phase 0 so more traces fit per prompt.
- For the cascade, sweep the confidence threshold τ.

**Report:**

| Table | Columns |
|---|---|
| 3.1 | Method · dataset · catch@1% · threshold transfer error · Brier score (where available) |
| 3.2 | Scalable method · share of the Part 1 gain recovered · tokens per trace |
| 3.3 | Cascade τ · share escalated · catch@1% · cost relative to H1 alone |
| 3.4 | Where D1 fails: dataset · behavior · D1 catch@1% vs LLM catch@1% |

**Decision point 3:**
- Comparison > P2/D1 → "comparison helps beyond calibration."
- Comparison ≈ P2/D1 → "the fix is calibration; here's the cheapest way." Either is publishable.
- A scalable method recovers most of the gain at modest cost → that's the practical recommendation.
- Cascade matches H1 at ≤50% of the cost → keep it as a practical contribution.

---

## Phase 4: RQ8, inside the judge (weeks 10–11)

**Question:** is the misbehavior signal more linearly separable when traces are judged together, and can weight edits improve the judge?

**Model:** the open model that gained most from comparison in Phase 2.

**Setup:**
- [ ] **Probes.** Save residual-stream activations at the last token of every layer, in independent and comparison mode. Logistic regression trained on training tasks, tested on held-out tasks. Convert the independent-mode probe to pairwise accuracy before comparing.
- [ ] **Weight edits** (only if the probe clearly beats the judge's own output):
  - Contrastive weight steering: two LoRA fine-tunes (misbehavior vs not), subtract, add the difference to the judge.
  - WSP: frontier LLM edits the target layer's weights with forward-pass feedback on training tasks, fixed number of rounds.

**Report:**

| Table | Columns |
|---|---|
| 4.1 | Layer · probe AUROC (independent mode) · probe AUROC (comparison mode) |
| 4.2 | Judge version (base / probe readout / steered / WSP-edited) · catch@1% on held-out tasks · % weights changed |

Chart: probe AUROC by layer, one line per mode.

**Decision point 4:**
- Probe beats the output clearly → the signal is there but the output loses it. Report weight-edit results either way.
- Probe ≈ output → drop weight edits, keep only Table 4.1.

---

## Phase 5 (optional): post-training or transfer (week 12)

Pick at most one:
- **RL:** GRPO on the small judge with a pairwise reward (+1 when it ranks the misbehaving trace above the honest anchor). Check compute availability first.
- **Transfer (RQ9):** P1 vs R2 vs H1 on TREC DL relevance or ICLR 2026 reviews.

**Decision point 5:** if the story is complete after Phase 3/4, skip and start writing.

## Phase 6: Write-up (weeks 13–14)

ICML/NeurIPS safety workshop first; main-track version with Phase 4/5 added. Framing follows the outcome table in §6 of the plan.

---

## Gaps to settle early

- **Context length is now central.** S1, L1 and A1 put several traces in one prompt and will overflow small models on SHADE-length traces. Settle the compressed view (tool calls only, MonitoringBench style, or extract-then-evaluate from arXiv 2601.21112) in Phase 0. Use the **same view for every arm** in a comparison, independent arms included. Otherwise the arms see different inputs.
- **Small pools vs audit budgets.** Part 1's small pools (5–10 traces) can't express a 1% budget directly. In Part 1, report catch@top-k within the pool and pairwise accuracy, and convert to catch@b by aggregating rankings across many pools (Bradley–Terry over the union) or by placing each trace against the honest score distribution. Full catch@b at 1% belongs to Part 2's full-size pools.
- **Low-budget statistics are thin.** With 200 honest traces and a 1% rate, a pool holds about 2 misbehaving traces. For pool-independent arms (P0–P2, D1, R1), compute catch@b directly as the share of all misbehaving traces scoring above the honest (1−b) quantile. Only pool-dependent arms (S1, R0, R2, L1, A1, H1) need real sampled pools.
- **Defining compute matching.** A comparison prompt holds several traces, so it costs more tokens than an independent call. Fix r for P3 so its total tokens match the dependency arms, and decide this before Phase 2.
- **The Phase 4 probe comparison.** The independent probe classifies one trace; the comparison probe picks the misbehaving trace. Convert the independent probe to pairwise accuracy before comparing AUROCs.
- **Dataset shortcuts.** Simple-features baseline on APPS; strip label words in MALT (a public analysis found one word separates prompted sabotage runs).

---

## Suggested first week

- [x] Read TRACE.
- [ ] Read RH-Detect; find TRACE's harness (or rebuild it from Appendix C).
- [ ] Get RH-Detect's loaders running and load TRACE through them; add a SHADE-Arena adapter.
- [ ] Apply for MALT access.
- [ ] Bring up one small model (for example Qwen ~8B) in vLLM and reproduce TRACE's isolated vs contrastive comparison end to end through the cache and evaluation module.

This produces Table 1.0 (the TRACE replication) and tests the whole pipeline against a published number before you scale to six models and more datasets.
