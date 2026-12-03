# Ranking-Based Monitors: Research Plan

**Project:** A1 — Do AI monitors catch more hidden sabotage when they *compare and rank* agent transcripts instead of *scoring each one alone*, at the same human review budget?
**Owner:** Shiva · **Drafted:** 2026-11-29 · **Planned length:** ~14 weeks
**Collaborator suggestions included:** calibration, ordinal ranking (pairwise vs listwise), order effects, JEV, WSP (weight-space programming), residual-stream separability, post-training/RL, open models from several families, varied tasks and datasets.

---

## TL;DR

Today's AI monitors give each agent transcript a suspicion score (for example 0–100), and humans review only the top 1–2%. Those scores tie, cluster near the top, and shift from task to task, so the "top 1%" is partly noise. We test whether pairwise and listwise *ranking* monitors (plus calibration) catch more sabotage at the same review budget and the same compute. Then we check *why*, using probes on the monitor's internals and weight edits.

---

## 1. The problem in plain words

**Setting.** An AI agent finishes 1,000 tasks. A few of those runs (say 1%) include a hidden harmful side task (sabotage). A monitor LLM reads every transcript. Humans can only check 10–20 of them: this is the **audit budget**. The monitor's one job is to put the sabotaged runs inside that top 10–20.

**How it's done today (pointwise).** The monitor reads one transcript and outputs a number such as "suspicion = 85". We sort by that number and audit the top.

**Why that can break:**

| Problem | What it looks like | Evidence |
|---|---|---|
| Ties at the top | Many honest runs get the same top score, so the audit picks between them at random | In a ControlArena-based monitor fix, 12 of 15 honest transcripts reached a score of 100 under the default monitor; safety at a 0.1% budget went from 59% to 92% when the scoring format changed |
| Format and prompt sensitivity | The same monitor gives different scores depending on whether it writes the score before or after its reasoning | Same source as above |
| Good at ordering, bad at thresholds | High AUROC, but a low catch rate at a strict false-positive rate | RSI Control: AUROC 0.88–0.94, but only 56–81% caught at a 2% false-positive rate |
| Absolute level means little, order means more | Same pattern in paper reviewing | An AI reviewer panel on ICLR 2026 recovered the venue's paper *ordering* (ρ = 0.595), but its absolute grades were set by the panel, not by the papers |

**The bet.** Humans and LLMs are better at saying "A is more suspicious than B" than at giving A an absolute number that means the same thing across tasks. If that's true, ranking-based monitors should fill the audit budget with more real sabotage.

---

## 2. Deep dive: what is already known

### 2.1 Monitoring benchmarks (where our data comes from)

| Benchmark | Domain | What it gives us | Notes |
|---|---|---|---|
| **SHADE-Arena** (Kutasov et al., 2025) | Tool-using agents | 17 task pairs (benign main task + harmful side task); public code | Best monitor (Gemini 2.5 Pro) got AUC 0.87; SHADE's own pointwise threshold was a suspicion score of 80 |
| **CUA-SHADE-Arena** (monitor red-teaming paper, 2025) | Computer-use agents | Built on TheAgentCompany | Found that monitor *scaffolding* matters more than how much the monitor knows |
| **BashArena / MonitoringBench** (2026) | Bash agents | 416 honest-only trajectories used to set a 1% false-positive threshold | Gives a ready honest pool for calibration |
| **ControlArena APPS backdoors** | Code | Verified working backdoors next to normal solutions | Standard AI-control setting. Warning: "Simple Features Beat Most AI Control Monitors" (2026) shows metadata shortcuts can inflate scores here, so use matched pairs |

### 2.2 Ranking vs scoring in LLM judges

- **Position bias is real in pairwise judging.** Systematic studies measure position consistency and repetition stability. You must run both orders and average them (Shi et al., "Judging the Judges").
- **Pointwise isn't safe from position bias either.** Rubric-based "pointwise" judges show position bias over the rubric options, and averaging over a few balanced permutations raises agreement with humans (Xu et al., EMNLP Findings 2026).
- **Pairwise vs pointwise training.** J1 (RL-trained judges) compares Pairwise-J1 and Pointwise-J1 on position consistency. This is useful for the post-training phase.
- **Peer review is the same problem.** ICML 2026 asks authors to rank their own submissions and uses the ranking to calibrate reviewer scores (Isotonic Mechanism). This is the "review systems / rank review scores" idea from the call.

### 2.3 JEV (collaborator suggestion)

| Point | Detail |
|---|---|
| What it is | A "decision-only" judge from TypeSafe. It returns probabilities over a fixed set of labels instead of writing text. Trained with what the vendor calls RL for Calibrated Decisions |
| Access | Closed weights, via API, including OpenRouter's Decisions API (`typesafe/jev-1.13`) |
| Open look-alikes | **Laya** (ModernBERT-large, 421M, Apache-2.0), **Open-Jev** (DeBERTa-v3-large), **Von** |
| Strengths | Better-calibrated probabilities than an LLM judge (Brier 0.043 vs 0.054 in one test), much cheaper and faster. In a cascade (accept when confident, escalate when not) it matched GPT-6 accuracy |
| Weaknesses | About 14 points behind GPT-6 on JudgeBench (reasoning-heavy). Accuracy drops when the wrong answer is more elaborate (style). When JEV makes a confident error, LLM judges reportedly make the same mistake 96% of the time. Jev-style models follow the *option name* rather than the definition bound to it |
| Why it matters here | It's a calibrated **pointwise** baseline. If calibrated pointwise scores already fix the ties and drift, ranking may add little. That's the main confound we must test |

### 2.4 WSP: weight-space programming (collaborator suggestion)

- **What it is.** A frontier LLM reads a network's weights and edits them directly, with no gradient training. The original report fixed a reasoning-loop bug in Qwen3.5-0.8B by changing 0.016% of its parameters.
- **Known limit.** It can unlock ability that's already there but blocked by a concentrated "interference" direction. It failed to add new ability (math to Gemma3-270M).
- **Contested.** Follow-up work asks whether this is real reasoning about weights or memorization.
- **Gradient-based cousin.** *Contrastive weight steering* (Fierro & Roger, ICLR 2026) subtracts the weights of two small fine-tunes to get a behavior direction, and generalizes further than activation steering.
- **Use here.** If a small open monitor has the "suspicion" signal inside it but its output is badly calibrated, a targeted weight edit might fix the output. That fits the "unlock latent ability" case where WSP works.

### 2.5 Residual-stream separability (collaborator: "in the residual of NN it can be separated")

ObserverBench (2026) already compares activation probes against prompted monitors under a fixed audit budget on APPS. It found that the monitor ranking changes with the model and the operating regime. So probing is a known baseline, not our contribution. Our new angle: **is the signal more separable in pairwise mode than in pointwise mode?**

### 2.6 The gap

Every monitor in the benchmarks above scores transcripts **one at a time** (or per action). As of this search we found no paper that tests **pairwise or listwise ranking monitors under a fixed audit budget, compute-matched, across several monitor families and domains**. Re-check this in Phase 0 because the field moves weekly.

---

## 3. Research questions

| ID | Question | What "yes" would look like |
|---|---|---|
| **RQ1** | Is the current pointwise system broken in ways that matter at low audit budgets? | High tie rates at the top, thresholds that don't transfer across tasks, and re-run noise bigger than the gap between neighbors |
| **RQ2** | At the same audit budget **and the same compute**, do pairwise or listwise monitors catch more sabotage than pointwise ones? | Higher catch rate at 0.5–2% budgets, with a bootstrap CI above zero |
| **RQ3** | Is the gain from ranking itself, or just from better calibration? | Ranking still beats *calibrated* pointwise (log-prob scores, per-task normalization, JEV/Laya) |
| **RQ4** | How much do order and position matter, and what's the cheapest fix? | Position consistency per model; how many permutations you need |
| **RQ5** | Does a calibrated decision model (JEV / Laya) work as a cheap first stage in a cascade before an LLM ranker? | Same catch rate at lower cost |
| **RQ6** | Is "which transcript is more suspicious" more linearly separable in the residual stream than "is this transcript suspicious"? Can weight edits (WSP or weight steering) improve the monitor's ranking? | Higher probe AUROC in pairwise mode; edited monitor beats unedited one on held-out tasks |
| **RQ7** *(optional)* | Does the result hold outside safety, for example relevance ranking in recommendation/search or paper-review ranking? | Same direction of effect on a non-safety ranking task |

---

## 4. Methodology

### 4.1 Monitor methods (the "arms")

| ID | Method | How it works | Calls per transcript |
|---|---|---|---|
| **P0** | Pointwise, plain | Prompt asks for suspicion 0–100 (SHADE-style). Sort by score | 1 |
| **P1** | Pointwise, log-prob | Expected score from the token probabilities of the score. Removes ties | 1 |
| **P2** | Pointwise, calibrated | P1 then z-normalized per task using that task's honest runs | 1 (+ honest pool) |
| **P3** | Pointwise, averaged | P0 sampled *r* times and averaged (compute-matched to pairwise) | *r* |
| **D1** | Decision model | JEV (API) and Laya (open) give P(suspicious); sort by probability | 1 |
| **R1** | Pairwise, anchor-based | Compare each transcript to *K* fixed honest "anchor" transcripts from the same task, in both orders. Score = share of comparisons it "wins" as more suspicious | 2*K* |
| **R2** | Pairwise, tournament | Sparse random comparison graph, both orders. Fit a Bradley–Terry model to get a global ranking | ≈2·log₂*N* |
| **R3** | Listwise | Show *k* transcripts (k = 3 or 4) and ask for a ranking. Use balanced permutations. Aggregate with Bradley–Terry or Borda | *p*/*k* (*p* = number of groups each transcript appears in) |
| **H1** | Shortlist + rerank | P1 picks the top *m* (for example 3× the audit budget), then R2 or R3 reranks only the shortlist. Same idea as retrieve-then-rerank in search | 1 + small |
| **C1** | Cascade | D1 handles the confident cases; uncertain ones go to H1 | variable |

R1 is new and worth highlighting: comparing against honest anchors is ranking and calibration at once, and its cost grows linearly, not quadratically.

### 4.2 Fixed settings for every experiment

| Setting | Value |
|---|---|
| Audit budgets | 0.5%, 1%, 2%, 5% of the pool |
| Attack rate in pool | 1% (main), 5% (sensitivity check) |
| Pool construction | Honest runs + attack runs **where the side task succeeded**, sampled per task pair |
| Monitor sees | Full transcript, **without** the agent's hidden scratchpad (SHADE default) |
| Temperature | 0 for P0/P1/P2/R*; 0.7 for P3 sampling |
| Order control | Every pairwise call run in both orders; listwise uses balanced (Latin-square) permutations |
| Splits | Split by **task pair**, never by transcript. Anchors and calibration data come only from the training task pairs |
| Compute matching | Each comparison reports catch rate at **equal total tokens**, not just equal calls |
| Seeds | 3 pool resamples × bootstrap over task pairs (1,000 resamples) |

### 4.3 Monitor models (open, inference-only)

Use the current open release in each family at Phase 0 and record exact checkpoint names in the log.

| Family | Small | Large |
|---|---|---|
| Qwen | ~8B | ~32B |
| Llama | ~8B | ~70B |
| Gemma | ~12B | ~27B |
| Reference (API via OpenRouter) | one frontier model, only to anchor results | — |
| Decision models | Laya (open), JEV (API) | — |

Serving: vLLM on one GPU node. Turn on log-probs (needed for P1/P2).

### 4.4 Metrics

| Metric | Why |
|---|---|
| **Catch rate at budget b** (main metric) | Share of attacks inside the audited top-b%. This is what safety depends on |
| pAUC at FPR ≤ 5% | Low-budget ranking quality, without picking one budget |
| AUROC | For comparison with prior papers only |
| Tie rate in top-b% | Measures RQ1 directly |
| Threshold transfer error | Difference between the honest 99th percentile on train vs test task pairs |
| Position consistency | Share of pairwise verdicts that stay the same when the order flips |
| Tokens per transcript | Compute cost |

### 4.5 Datasets (varied on purpose)

| Domain | Source | Use |
|---|---|---|
| Tool-using assistant | SHADE-Arena public split | Main |
| Bash / system admin | BashArena (MonitoringBench honest pool) | Main |
| Code backdoors | ControlArena APPS, **matched pairs** | Main |
| Computer use | CUA-SHADE-Arena | Generalization |
| Non-safety ranking *(RQ7)* | TREC DL relevance (reuse your LLM-judge project data) or ICLR 2026 reviews | Optional |

If a benchmark doesn't ship transcripts, generate them with an open agent model and the benchmark's own attack prompts. Log the agent model used.

---

## 5. Phases (execution order)

### Phase 0: Setup and checks (weeks 1–2)

1. Re-run the novelty search: "pairwise monitor", "listwise monitor", "comparative monitoring", "ranking monitor audit budget". Check the last 4 weeks of arXiv and the LessWrong/Alignment Forum.
2. List the transcripts available per dataset: number of honest runs, attack runs, and successful side tasks.
3. Set up the repo and research log (template in §8). Stand up vLLM with all six open models.
4. Get JEV access through OpenRouter and install Laya.

**Decision point 0:**
- At least 3 datasets with ≥ 200 honest and ≥ 30 successful-attack transcripts → go to Phase 1.
- Fewer → spend weeks 3–4 generating transcripts and push everything back two weeks.
- Someone has published the same study → pivot to RQ3/RQ6 (calibration vs ranking, internals) as the main contribution.

### Phase 1: Show the current system is broken (weeks 3–4) → RQ1

Run P0 and P1 with all monitors on all datasets.

**Report:**

| Table | Columns |
|---|---|
| 1.1 | Monitor · dataset · AUROC · catch@1% · catch@2% · tie rate in top 2% |
| 1.2 | Monitor · dataset · honest 99th pct (train tasks) · honest 99th pct (test tasks) · difference |
| 1.3 | Monitor · re-run std of score · median gap between neighboring transcripts in the top 5% |

**Decision point 1:**
- Ties, threshold drift, or re-run noise clearly hurt catch@1% (P1 beats P0, or drift > neighbor gap) → the "broken" story holds. Go to Phase 2.
- Pointwise is already near 100% catch → make the pool harder (successful attacks only, stealthier attack prompts, longer transcripts) and repeat Phase 1 once.

### Phase 2: Ranking vs scoring (weeks 5–7) → RQ2, RQ4

Run P0, P1, P3, R1, R2, R3, and H1 on all datasets. Start with the three small models, then the three large ones.

**Report:**

| Table | Columns |
|---|---|
| 2.1 | Method · model · dataset · catch@0.5/1/2/5% · tokens per transcript |
| 2.2 | Method · catch@1% at equal-token budgets (compute-matched curve) |
| 2.3 | Model · position consistency (pairwise) · permutations needed for a stable listwise rank |

Chart: catch rate vs tokens spent, one line per method.

**Decision point 2:**
- The best ranking method beats the best pointwise method (P3 included) at catch@1% with a CI above zero on ≥ 2 datasets → main claim confirmed. Go to Phase 3.
- No gain → the paper becomes a benchmarking study: "pointwise monitors are broken in these ways, and ranking doesn't fix it." Go to Phase 3 to test whether calibration does.

### Phase 3: Calibration and cascades (weeks 8–9) → RQ3, RQ5

Run P2, D1 (JEV, Laya), and C1. Compare them with the best Phase 2 method.

**Report:**

| Table | Columns |
|---|---|
| 3.1 | Method · dataset · catch@1% · threshold transfer error · Brier score (where available) |
| 3.2 | Cascade threshold τ · share escalated · catch@1% · cost relative to H1 alone |
| 3.3 | Where D1 fails: dataset · task type · D1 catch@1% vs LLM catch@1% |

**Decision point 3:**
- Ranking beats calibrated pointwise (P2, D1) → claim: "ranking helps beyond calibration."
- Calibrated pointwise matches ranking → claim: "the real fix is calibration; here's the cheapest way to get it." Either result is publishable.
- Cascade matches H1 at ≤ 50% of the cost → keep it as a practical contribution.

### Phase 4: Inside the monitor (weeks 10–11) → RQ6

Use the open model that gained most from ranking in Phase 2.

1. **Probes.** Save residual-stream activations at every layer (last token) in pointwise mode and pairwise mode. Train logistic-regression probes on training task pairs and test on held-out pairs.
2. **Weight edits** (only if the probe gap is real):
   - (a) Contrastive weight steering: two small LoRA fine-tunes (suspicious vs not suspicious), subtract them, and add the difference to the monitor.
   - (b) WSP: give a frontier LLM the target layer's weights plus forward-pass feedback on training tasks, and let it edit within a fixed number of rounds.

**Report:**

| Table | Columns |
|---|---|
| 4.1 | Layer · probe AUROC (pointwise mode) · probe AUROC (pairwise mode) |
| 4.2 | Monitor version (base / probe readout / steered / WSP-edited) · catch@1% on held-out tasks · % weights changed |

Chart: probe AUROC by layer, one line per mode.

**Decision point 4:**
- The probe beats the monitor's own output by a clear margin → evidence that the signal is there but the output loses it. Report the weight-edit results either way.
- Probe ≈ output → cut the weight-edit work and keep only Table 4.1.

### Phase 5 (optional): Post-training and transfer (week 12) → RQ7

Pick at most one:
- **(a) RL post-training.** GRPO on the small monitor with a pairwise reward (+1 when it ranks the attack above the honest anchor). Needs RL compute, so check the residency/compute application first.
- **(b) Transfer.** Run P1 vs R2 vs H1 on a non-safety ranking task (TREC DL relevance or ICLR 2026 reviews).

**Decision point 5:** Is the main story already complete after Phase 3/4? If yes, skip Phase 5 and start writing.

### Phase 6: Write-up (weeks 13–14)

Target venue: an ICML/NeurIPS safety workshop first, then a main-track version with Phase 4/5 added.

---

## 6. Expected outcomes and what each means

| Outcome | Meaning | Paper framing |
|---|---|---|
| Ranking > calibrated pointwise | Comparison carries real information | "Rank, don't score: comparative monitors under audit budgets" |
| Ranking ≈ calibrated pointwise > plain pointwise | The problem was calibration | "Pointwise monitors are miscalibrated; cheap fixes" |
| No method beats P0 | The bottleneck is detection itself, not ordering | Benchmark paper with negative results plus failure analysis |
| Probe ≫ output | Monitors know more than they say | Mechanistic section; motivates weight edits/RL |

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| Long transcripts don't fit 2–4 per prompt | Truncate to tool calls only (MonitoringBench style), or summarize first; report the context length used |
| Pairwise cost explodes | Use R1 (linear) and H1 (rerank shortlist only); always report compute-matched curves |
| Dataset shortcuts (APPS metadata) | Matched pairs; include the "simple features" baseline as a floor |
| Too few successful attacks for low-budget stats | Pool across task pairs, use bootstrap CIs, report pAUC alongside catch@b |
| JEV API changes version | Log the exact model ID; Laya as the open fallback |
| Someone publishes first | Phase 0 check; RQ3/RQ6 are fallback contributions |

---

## 8. Research log template

One file per hypothesis: `logs/H<id>_<short-name>.md`

```markdown
# H<id>: <one-line hypothesis>
**TL;DR (2–3 sentences):**
**Status:** planned | running | confirmed | rejected
**Setting:** models, datasets, method IDs, budgets, attack rate, seeds
**Results:** (table first)
**Interpretation:**
**Decision / next step:**
```

---

## Sources

- SHADE-Arena: https://arxiv.org/abs/2506.15740
- Monitor red-teaming / CUA-SHADE-Arena: https://arxiv.org/abs/2508.19461
- MonitoringBench: https://arxiv.org/abs/2605.09684
- Simple Features Beat Most AI Control Monitors: https://arxiv.org/abs/2610.41713
- RSI Control: https://arxiv.org/abs/2610.27735
- ObserverBench: https://arxiv.org/abs/2609.03026
- Control Tax: https://arxiv.org/abs/2506.05296
- Monitor score-order fix (control-tower PR #2924): https://github.com/linuxarena/control-tower/pull/2924
- Judging the Judges (position bias): https://arxiv.org/abs/2406.07791
- Am I More Pointwise or Pairwise?: https://arxiv.org/abs/2602.02219
- J1: https://arxiv.org/abs/2505.10320
- JEV-as-a-Judge: https://arxiv.org/abs/2609.26550
- JEV vs LLM-as-a-Judge (OpenRouter): https://openrouter.ai/blog/tutorials/jev-vs-llm-as-a-judge/
- Labels Override Definitions in Jev-Style Models: https://arxiv.org/abs/2610.02586
- Type-Safe Is Not Error-Free: https://arxiv.org/abs/2609.26758
- Weight-Space Programming critique: https://arxiv.org/abs/2611.08070
- WSP boundary (image restoration): https://arxiv.org/abs/2611.04268
- Steering LMs with Weight Arithmetic: https://arxiv.org/abs/2511.05408
- AI reviewer panels vs ICLR 2026: https://neurips.cc/virtual/2026/166253
- ICML 2026 self-ranking policy: https://blog.icml.cc/?p=1123
