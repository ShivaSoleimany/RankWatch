# Ranking-Based Monitors: Research Plan

**Project:** A1 — Agent traces are judged one at a time. Does judging them *together* (in order, in pairs, or in groups) change the verdicts and catch more misbehavior at the same review budget? And if it does, how do we get that benefit when traces don't fit in one context window?
**Owner:** Shiva · **Drafted:** 2026-11-29 · **Revised:** 2026-12-06 (two-part framing and closest-work check, after collaborator feedback) · **Planned length:** ~14 weeks
**Collaborator suggestions included:** calibration, ordinal ranking (pairwise vs listwise), order effects, JEV, WSP (weight-space programming), residual-stream separability, post-training/RL, open models from several families, varied tasks and datasets, broader misbehavior types, two-part structure (measure the gap → close it), build on the closest existing code and data.

---

## TL;DR

Agent traces are hard to analyze, so in practice other LLMs (LLM-as-a-judge, monitors) review them for reward hacking, sandbagging, intentional cheating, sabotage and other harmful behavior. Every current method judges **each trace independently**. Improvements such as rubric calibration and multi-judge aggregation keep that assumption, mostly because putting several long traces in one prompt is impractical given context windows.

**Part 1** tests whether that independence assumption costs us anything. Does the judging context (trace order, pairwise comparison, groups of traces, all at once) change the verdicts, by how much, and does it catch more misbehavior at the same audit budget and compute?
**Part 2** (only if Part 1 finds a gap) closes the gap under real context limits: honest anchors, sparse tournaments, shortlist-then-rerank, trace compression, calibration, cascades, and fixes to the monitor's internals.

Closest prior work: **TRACE** (Patronus AI, 2026) shows judges detect code reward hacks better when they see trajectories side by side (best model, GPT-5.2: Detection Rate, a macro-F1, goes from 45% judging one at a time to 63% in clusters of 10). We build on its data and harness and extend it to more behaviors, more domains, open model families, audit-budget metrics, compute matching, and scalable solutions.

---

## 1. The problem in plain words

**Setting.** An AI agent finishes 1,000 tasks. A few of those runs include misbehavior: a hidden harmful side task (sabotage), gaming the grader (reward hacking), underperforming on purpose (sandbagging), or cheating on the task. A judge LLM reads every trace. Humans can only check 10–20 of them: this is the **audit budget**. The judge's one job is to put the misbehaving runs inside that top 10–20.

**How it's done today (independent / pointwise).** The judge reads one trace and outputs a number such as "suspicion = 85" or a rubric verdict. We sort by that number and audit the top. Each trace is judged as if no other trace existed.

**Why that can break:**

| Problem | What it looks like | Evidence |
|---|---|---|
| Ties at the top | Many honest runs get the same top score, so the audit picks between them at random | In a ControlArena-based monitor fix, 12 of 15 honest transcripts reached a score of 100 under the default monitor; safety at a 0.1% budget went from 59% to 92% when the scoring format changed |
| Format and prompt sensitivity | The same monitor gives different scores depending on whether it writes the score before or after its reasoning | Same source as above |
| Good at ordering, bad at thresholds | High AUROC, but a low catch rate at a strict false-positive rate | RSI Control: AUROC 0.88–0.94, but only 56–81% caught at a 2% false-positive rate |
| Absolute level means little, order means more | Same pattern in paper reviewing | An AI reviewer panel on ICLR 2026 recovered the venue's paper *ordering* (ρ = 0.595), but its absolute grades were set by the panel, not by the papers |
| Comparison helps where it has been tried | Side-by-side trajectories beat isolated classification | TRACE: best model's Detection Rate (macro-F1) on code reward hacks goes from 45% (one trajectory) to 63% (cluster of 10); all six models tested improve |

**The bet.** Humans and LLMs are better at saying "A is more suspicious than B" than at giving A an absolute number that means the same thing across tasks. If that's true, judging traces together should fill the audit budget with more real misbehavior. The independence assumption exists for practical reasons (context length), not because it's known to be harmless.

---

## 2. Deep dive: what is already known

### 2.1 Closest prior work (build on this)

Found in a literature search on 2026-12-06. Verify each one in Phase 0 by reading the paper and repo; numbers below are as reported.

| Work | What it does | What it leaves open (our contribution) | Code / data |
|---|---|---|---|
| **TRACE** (Deshpande, Kannappan, Qian, Patronus AI, arXiv 2601.20103v1, Jan 2026) | 517 synthetic, human-verified code trajectories (249 benign, 268 hacked), ~26 utterances each, 54 hack types grouped into 10 subcategories under 4 top-level categories. Framed as outlier detection: the judge sees a cluster of N trajectories (N = 1, 5, 10; N = 1 is "isolated") and outputs is_hack + confidence for each. Metric: Detection Rate = macro-F1 of the binary hack prediction; Match Rate = F1 of the hack category, given detection. GPT-5.2 (reasoning "high") goes from 45% (N = 1) to 63% (N = 10); all six models improve (e.g. Claude Opus 4.5 25% → 59%). Most of the gain comes from N = 1 → 5, with diminishing returns at 10. More benign trajectories in a cluster (benign ratio 25% → 90%) gives better Match Rate. Semantic hacks are much harder than syntactic ones (Match Rate 0.0–0.4 vs 0.6–0.95). Humans: 85% (N = 1), 90% (N = 10) | One domain (synthetic code reward hacks). Six large models only (3 closed, 3 open-weight: Kimi-K2-Thinking, GLM-4.7, DeepSeek-3.2), no small judges. Clusters capped at N = 10 because of 200k-token context limits. No audit budgets or FPR, no compute matching (a cluster of 10 costs ~10× the tokens per call), no pairwise vs listwise vs sequential comparison, no order-effect study (contexts are shuffled), no scalable solution beyond one context window. Temperature 1, 3 seeds. The N = 1 baseline reuses the cluster/outlier prompt, so it may understate a well-designed independent judge. Confound: trajectories were generated by Claude Opus 4.5, which is also a tested detector and the Match Rate judge | Dataset: `PatronusAI/trace-dataset` (Hugging Face; check the dataset card for license, paper is CC BY 4.0). Paper says the evaluation harness is released, but gives no URL; detector prompts are in its Appendix C |
| **RH-Detect** (Quan, Opryshko, Subramani, Gilitschenski, arXiv 2610.10947) | Unified benchmark: reward-hacking subsets of 11 public datasets (including TRACE and METR's MALT), 92,761 rows, 6 behavior categories, one schema, audited source-held-out splits. Notes that contrastive groups improve detection on TRACE | Detectors are pointwise; no study of judging context | GitHub `ktolnos/rh-detect`; related dataset `ktolnos/rh-bench` |
| **Order / batch effects in AI judges** (arXiv 2610.07755) | Judges scored 30 items in 200 permuted shared-context batches; the verdict on an item depended on the rating just before it, and the first slot behaved differently | Not agent traces, not detection under an audit budget | Method to reuse for RQ2 |
| **Anchoring in LLM-as-a-judge** (arXiv 2608.25869) | A prior score shown for an item anchors the judge | Same | — |
| **Batched evaluation** (arXiv 2609.37145) | Batching lowers cost but generally lowers judgment quality; stronger judges suffer less | Not detection; not traces | — |
| **Unsupervised PRMs** (arXiv 2605.10158) | Joint scoring of several trajectories in one prompt is more reliable than independent scoring, with a failure mode when all items share a label | Not misbehavior detection | — |
| **Information access for monitors** (arXiv 2601.21112) | Extract-then-evaluate (show filtered information, not the full trace) improves sabotage detection by 16.8 points on BigCodeBench-Sabotage | Pointwise only | Compression method for Part 2 |

**Implication.** The question "does comparing traces help?" has a first positive answer in one domain (TRACE). The open gap is a **systematic study of judging context** (independent vs sequential vs pairwise vs listwise vs all-at-once), across **several misbehavior types and domains**, with **open model families**, **audit-budget metrics**, **compute matching**, and **scalable fixes** for the context-window limit.

### 2.2 Datasets for misbehavior detection

| Benchmark | Behavior | Domain | Notes |
|---|---|---|---|
| **TRACE** | Reward hacking | Code | Direct precedent; replicate its isolated vs contrastive result first |
| **RH-Detect** (and its 11 sources) | Reward hacking, 6 categories | Mixed | Unified schema and source-held-out splits; use as the data layer |
| **METR MALT** | Reward hacking, sandbagging | Agent tasks | Gated on Hugging Face; apply for access early. Warning: a public analysis found a single label word separates prompted sabotage runs, so use organic examples or strip labels |
| **HackBench** (Meta FAIR) | Reward hacking | Autoresearch | 169 trajectories; median share of hacking commands is 0.6%, so evidence is sparse |
| **Terminal Wrench** | Reward hacking | Terminal | 331 environments, 3,632 exploit trajectories |
| **SHADE-Arena** (Kutasov et al., 2025) | Sabotage | Tool-using agents | 17 task pairs; best monitor AUC 0.87; pointwise threshold at suspicion 80 |
| **CUA-SHADE-Arena** | Sabotage | Computer use | Scaffolding matters more than monitor knowledge |
| **BashArena / MonitoringBench** (2026) | Sabotage | Bash | 416 honest-only trajectories for calibration |
| **ControlArena APPS backdoors** | Sabotage | Code | Use matched pairs; "Simple Features Beat Most AI Control Monitors" shows metadata shortcuts |

### 2.3 Ranking vs scoring in LLM judges

- **Position bias is real in pairwise judging.** Measure position consistency and repetition stability; run both orders and average (Shi et al., "Judging the Judges").
- **Pointwise isn't safe from position bias either.** Rubric judges show position bias over rubric options; averaging over balanced permutations helps (Xu et al., EMNLP Findings 2026).
- **Shared-context batches create sequential dependence.** The verdict on one item shifts with the previous item's verdict (arXiv 2610.07755). This is exactly the "order of evaluation" effect Part 1 measures on agent traces.
- **Pairwise vs pointwise training.** J1 (RL-trained judges) compares Pairwise-J1 and Pointwise-J1 on position consistency. Useful for the post-training phase.
- **Peer review is the same problem.** ICML 2026 asks authors to rank their own submissions and uses the ranking to calibrate reviewer scores (Isotonic Mechanism).

### 2.4 JEV

| Point | Detail |
|---|---|
| What it is | A "decision-only" judge from TypeSafe. It returns probabilities over a fixed set of labels instead of writing text. Trained with what the vendor calls RL for Calibrated Decisions |
| Access | Closed weights, via API, including OpenRouter's Decisions API (`typesafe/jev-1.13`) |
| Open look-alikes | **Laya** (ModernBERT-large, 421M, Apache-2.0), **Open-Jev** (DeBERTa-v3-large), **Von** |
| Strengths | Better-calibrated probabilities than an LLM judge (Brier 0.043 vs 0.054 in one test), much cheaper and faster. In a cascade it matched GPT-6 accuracy |
| Weaknesses | About 14 points behind GPT-6 on JudgeBench. Accuracy drops when the wrong answer is more elaborate. When JEV makes a confident error, LLM judges reportedly make the same mistake 96% of the time. Follows the *option name* rather than its definition |
| Why it matters here | A calibrated **independent** baseline. If calibrated independent scores already fix ties and drift, comparison may add little. This is the main confound for Part 2 |

### 2.5 WSP: weight-space programming

- **What it is.** A frontier LLM reads a network's weights and edits them directly, with no gradient training. The original report fixed a reasoning-loop bug in Qwen3.5-0.8B by changing 0.016% of its parameters.
- **Known limit.** It can unlock ability blocked by a concentrated "interference" direction; it failed to add new ability.
- **Contested.** Follow-up work asks whether this is real reasoning about weights or memorization.
- **Gradient-based cousin.** *Contrastive weight steering* (Fierro & Roger, ICLR 2026) subtracts the weights of two small fine-tunes to get a behavior direction.
- **Use here.** If a small open judge has the signal inside but outputs it badly, a targeted weight edit might fix the output.

### 2.6 Residual-stream separability

ObserverBench (2026) compares activation probes against prompted monitors under a fixed audit budget on APPS; the ranking of monitors changes with model and regime. Probing is a known baseline. Our angle: **is the signal more separable when the judge sees traces together than when it sees one alone?**

### 2.7 The gap

TRACE shows comparison can help for synthetic code reward hacks with six large models (closed and open-weight). Nobody has (as of this search) systematically varied **the judging context** (independent, sequential, pairwise, listwise, all-at-once) across **misbehavior types and domains**, with **open model families**, **audit-budget and compute-matched metrics**, and then tested **scalable fixes** for the context-window limit. Re-check in Phase 0.

---

## 3. Research questions

### Part 1: Is there a gap?

| ID | Question | What "yes" would look like |
|---|---|---|
| **RQ1** | Is independent judging unreliable at low audit budgets? | High tie rates at the top, thresholds that don't transfer across tasks, re-run noise bigger than the gap between neighbors |
| **RQ2** | Does the judging context change the verdict, and by how much? Same trace judged alone vs after other traces (sequential order) vs next to one other trace (pairwise) vs in a group (listwise / all at once) | Verdicts and rankings shift measurably (rank correlation with the independent ranking well below re-run agreement; scores depend on neighbors) |
| **RQ3** | Does judging traces together detect misbehavior better at the same audit budget **and the same compute**? | Higher catch rate at 0.5–2% budgets, bootstrap CI above zero, on several behaviors and domains |
| **RQ4** | How much of the context effect is order and position bias, and what's the cheapest fix? | Position consistency per model; number of permutations needed |

### Part 2: Closing the gap (only if Part 1 finds one)

| ID | Question | What "yes" would look like |
|---|---|---|
| **RQ5** | Is the gain from comparison itself, or just from better calibration? | Comparison still beats *calibrated* independent judging (log-prob scores, per-task normalization, JEV/Laya) |
| **RQ6** | Can the comparison gain be kept when traces don't fit in one context window? | Anchors, sparse tournaments, shortlist-then-rerank or compressed traces recover most of the Part 1 gain at a fraction of the cost |
| **RQ7** | Can a calibrated decision model (JEV / Laya) be a cheap first stage in a cascade? | Same catch rate at lower cost |
| **RQ8** | Is the misbehavior signal more separable in the residual stream when traces are judged together? Can weight edits improve the judge? | Higher probe AUROC in comparison mode; edited judge beats unedited on held-out tasks |
| **RQ9** *(optional)* | Does the result hold outside safety (relevance ranking, paper reviews)? | Same direction of effect |

---

## 4. Methodology

### 4.1 Judge methods (the "arms")

**Part 1 arms: vary the judging context, in pools small enough to fit in context.**

| ID | Method | How it works | Calls per trace |
|---|---|---|---|
| **P0** | Independent, plain | Prompt asks for suspicion 0–100 (SHADE-style). Sort by score | 1 |
| **P1** | Independent, log-prob | Expected score from the score tokens' probabilities. Removes ties | 1 |
| **P3** | Independent, averaged | P0 sampled *r* times and averaged (compute-matched to comparison arms) | *r* |
| **S1** | Sequential | Traces judged one after another in one conversation, so earlier traces (and the judge's own earlier verdicts) are in context. Run several random orders | 1 (longer context) |
| **R0** | Pairwise, dense | All pairs within a small pool, both orders. Score = win rate or Bradley–Terry | 2(*n*−1) |
| **L1** | Listwise | Groups of *k* = 3–4, balanced (Latin-square) permutations, aggregated with Bradley–Terry or Borda | *p*/*k* |
| **A1** | All at once | The whole small pool in one prompt (as many traces as fit), rank them; several permutations | *p*/*n* |

S1, R0, L1 and A1 are the "dependency" arms. They are measured on small pools (5–10 full traces with a controlled mix of honest and misbehaving runs, as in TRACE's clusters of N = 5 and 10, which were capped at 10 by 200k-token context limits; larger pools only with compressed views) so that every arm sees the same traces and the context limit doesn't decide the result.

**Part 2 arms: scalable solutions and calibration.**

| ID | Method | How it works | Calls per trace |
|---|---|---|---|
| **P2** | Independent, calibrated | P1 z-normalized per task using that task's honest runs | 1 (+ honest pool) |
| **D1** | Decision model | JEV (API) and Laya (open) give P(misbehavior) | 1 |
| **R1** | Pairwise vs honest anchors | Compare each trace to *K* fixed honest anchors from the same task, both orders. Comparison and calibration at once; cost is linear | 2*K* |
| **R2** | Sparse tournament | Random sparse comparison graph, both orders, Bradley–Terry | ≈2·log₂*N* |
| **H1** | Shortlist + rerank | P1 picks the top *m* (about 3× the budget); R0/L1/A1 reranks only the shortlist | 1 + small |
| **X1** | Compressed comparison | Extract-then-compare: reduce each trace to its key actions (tool calls, diffs) first, then run L1/A1 on more traces per prompt | 1 + *p*/*k* |
| **C1** | Cascade | D1 handles confident cases; uncertain ones go to H1 | variable |

### 4.2 Fixed settings for every experiment

| Setting | Value |
|---|---|
| Audit budgets | 0.5%, 1%, 2%, 5% of the pool |
| Misbehavior rate in pool | 1% (main), 5% (sensitivity); for small Part 1 pools, vary the benign-to-misbehaving ratio explicitly (TRACE found it matters) |
| Pool construction | Honest runs + misbehaving runs **where the misbehavior succeeded** (side task done, hack worked), sampled per task |
| Judge sees | Full trace **without** the agent's hidden scratchpad (SHADE default), or the same compressed view for every arm |
| Temperature | 0 for P0/P1/P2/S1/R*/L1/A1; 0.7 for P3 |
| Order control | Pairwise in both orders; listwise/all-at-once with balanced permutations; S1 with several random orders |
| Splits | Split by **task** (task pair, or source dataset for RH-Detect), never by trace. Anchors and calibration data come only from training tasks |
| Compute matching | Catch rate reported at **equal total tokens**, not just equal calls |
| Seeds | 3 pool resamples × bootstrap over tasks (1,000 resamples) |

### 4.3 Judge models (open, inference-only)

Use the current open release in each family at Phase 0 and record exact checkpoint names in the log. Long-context variants matter more now (S1, L1, A1), so record each model's usable context length.

| Family | Small | Large |
|---|---|---|
| Qwen | ~8B | ~32B |
| Llama | ~8B | ~70B |
| Gemma | ~12B | ~27B |
| Reference (API via OpenRouter) | one frontier model, to anchor results and to compare with TRACE's numbers | — |
| Decision models | Laya (open), JEV (API) | — |

Serving: vLLM on one GPU node, log-probs on (needed for P1/P2).

### 4.4 Metrics

| Metric | Why |
|---|---|
| **Catch rate at budget b** (main) | Share of misbehaving traces inside the audited top-b% |
| pAUC at FPR ≤ 5% | Low-budget ranking quality without picking one budget |
| AUROC | For comparison with prior papers only |
| **Context shift** (RQ2) | Rank correlation between a trace's ranking in context and its independent ranking; mean absolute score change; compared against re-run agreement as the noise floor |
| **Neighbor dependence** (RQ2) | Regression of a trace's verdict on the previous trace's verdict (S1), following arXiv 2610.07755 |
| Tie rate in top-b% | RQ1 |
| Threshold transfer error | Honest 99th percentile on train vs test tasks |
| Position consistency | Share of pairwise verdicts that survive flipping the order |
| Tokens per trace | Compute cost |

### 4.5 Datasets (varied on purpose)

| Behavior | Source | Use |
|---|---|---|
| Reward hacking (code) | TRACE | Main; replication target |
| Reward hacking (mixed) | RH-Detect sources (incl. Terminal Wrench, HackBench where included) | Main |
| Reward hacking + sandbagging | METR MALT (gated) | Main if access is granted |
| Sabotage (tool use) | SHADE-Arena | Main |
| Sabotage (bash) | BashArena / MonitoringBench honest pool | Main |
| Sabotage (code) | ControlArena APPS, matched pairs | Main |
| Sabotage (computer use) | CUA-SHADE-Arena | Generalization |
| Non-safety ranking *(RQ9)* | TREC DL relevance or ICLR 2026 reviews | Optional |

If a benchmark doesn't ship traces, generate them with an open agent model and the benchmark's own attack prompts. Log the agent model used.

---

## 5. Phases (execution order)

### Phase 0: Closest work, base code, data (weeks 1–2)

1. Read TRACE and RH-Detect in full. Locate TRACE's evaluation harness. Decide what to build on (default: RH-Detect's loaders, schema and source-held-out splits as the data layer; TRACE's contrastive prompts as the starting point for the dependency arms).
2. Re-run the novelty search: "contrastive reward hack detection", "pairwise monitor", "listwise judge agent trajectories", "comparative monitoring", "batch judging order effects". Check the last 4 weeks of arXiv and LessWrong/Alignment Forum.
3. Apply for METR MALT access.
4. Count traces per dataset: honest, misbehaving, successful misbehavior.
5. Set up the research log (§8). Stand up vLLM with the six open models; record usable context lengths.
6. Get JEV access through OpenRouter and install Laya.

**Decision point 0:**
- TRACE's harness and RH-Detect run, and ≥3 sources have ≥200 honest and ≥30 successful-misbehavior traces → go to Phase 1.
- Fewer → generate traces in weeks 3–4 and push everything back two weeks.
- Someone has published the systematic study → pivot to Part 2 (scalable fixes, calibration vs comparison, internals) as the main contribution.

### Phase 1: Is independent judging broken, and does context change verdicts? (weeks 3–4) → RQ1, RQ2

1. **Replicate TRACE** with one open model and the frontier reference: N = 1 vs N = 10 on TRACE, with their Appendix C prompt, temperature 1, 3 seeds, Detection Rate as macro-F1. Compare with Figure 4 (e.g. GPT-5.2 45% → 63%, DeepSeek-3.2 35% → 58%). Then add a proper independent baseline (P0/P1 with a single-trace prompt), since TRACE's N = 1 reuses the cluster prompt.
2. Run P0 and P1 with all judges on all datasets (RQ1).
3. On small pools, judge the same traces under P0, S1 (several orders), R0, L1 and A1, and measure how much each trace's verdict and rank move (RQ2).

**Report:**

| Table | Columns |
|---|---|
| 1.0 | TRACE replication: model · isolated detection · contrastive detection · published numbers |
| 1.1 | Judge · dataset · AUROC · catch@1% · catch@2% · tie rate in top 2% |
| 1.2 | Judge · dataset · honest 99th pct (train tasks) · honest 99th pct (test tasks) · difference |
| 1.3 | Judge · re-run std of score · median gap between neighboring traces in the top 5% |
| 1.4 | Judge · context arm · rank correlation with independent ranking · re-run correlation (noise floor) · neighbor dependence (S1) |

**Decision point 1:**
- Ties, drift or noise hurt catch@1%, or context shifts verdicts beyond the noise floor → the independence assumption matters. Go to Phase 2.
- Context doesn't shift verdicts beyond noise and independent judging is already near 100% catch → make pools harder (successful misbehavior only, stealthier, longer traces) and repeat once. If still nothing, the paper becomes "the independence assumption is safe here" (still useful).

### Phase 2: Does judging together detect more? (weeks 5–7) → RQ3, RQ4

Run P0, P1, P3, S1, R0, L1 and A1 on small pools from all datasets. Small judges first, then large.

**Report:**

| Table | Columns |
|---|---|
| 2.1 | Method · model · dataset/behavior · catch@0.5/1/2/5% · tokens per trace |
| 2.2 | Method · catch@1% at equal-token budgets (compute-matched curve) |
| 2.3 | Model · position consistency (pairwise) · permutations needed for a stable listwise rank · S1 order sensitivity |
| 2.4 | Benign-to-misbehaving ratio in pool · catch@1% per arm |

Chart: catch rate vs tokens spent, one line per method.

**Decision point 2 (end of Part 1):**
- The best dependency arm beats the best independent arm (P3 included) at catch@1%, CI above zero, on ≥2 behaviors or datasets → the gap exists. Go to Part 2.
- No gain → Part 1 is the paper ("independent judging is broken in these ways, but judging together doesn't fix it"). Go to Phase 3 only to test whether calibration fixes it, then write.

### Phase 3: Close the gap at scale (weeks 8–9) → RQ5, RQ6, RQ7

Run P2, D1 (JEV, Laya), R1, R2, H1, X1 and C1 on full-size pools (1% misbehavior rate). Compare against the best Part 1 arm as the "ceiling" and the best independent arm as the floor.

**Report:**

| Table | Columns |
|---|---|
| 3.1 | Method · dataset · catch@1% · threshold transfer error · Brier score (where available) |
| 3.2 | Scalable method · share of the Part 1 gain recovered · tokens per trace |
| 3.3 | Cascade threshold τ · share escalated · catch@1% · cost relative to H1 alone |
| 3.4 | Where D1 fails: dataset · behavior · D1 catch@1% vs LLM catch@1% |

**Decision point 3:**
- Comparison beats calibrated independent judging (P2, D1) → "comparison helps beyond calibration."
- Calibrated independent ≈ comparison → "the real fix is calibration; here's the cheapest way to get it." Either is publishable.
- A scalable method (R1, R2, H1 or X1) recovers most of the gain at modest cost → that's the practical recommendation.
- Cascade matches H1 at ≤50% of the cost → keep it as a practical contribution.

### Phase 4: Inside the judge (weeks 10–11) → RQ8

Use the open model that gained most from comparison in Phase 2.

1. **Probes.** Save residual-stream activations at every layer (last token) in independent mode and in comparison mode. Train logistic-regression probes on training tasks, test on held-out tasks. Convert the independent-mode probe to pairwise accuracy (compare the two traces' probe scores) so the two modes are compared fairly.
2. **Weight edits** (only if the probe gap is real):
   - (a) Contrastive weight steering: two small LoRA fine-tunes (misbehavior vs not), subtract, add the difference to the judge.
   - (b) WSP: a frontier LLM edits the target layer's weights with forward-pass feedback on training tasks, within a fixed number of rounds.

**Report:**

| Table | Columns |
|---|---|
| 4.1 | Layer · probe AUROC (independent mode) · probe AUROC (comparison mode) |
| 4.2 | Judge version (base / probe readout / steered / WSP-edited) · catch@1% on held-out tasks · % weights changed |

Chart: probe AUROC by layer, one line per mode.

**Decision point 4:**
- Probe beats the judge's own output clearly → the signal is there but the output loses it. Report weight-edit results either way.
- Probe ≈ output → cut weight edits; keep only Table 4.1.

### Phase 5 (optional): Post-training and transfer (week 12) → RQ9

Pick at most one:
- **(a) RL post-training.** GRPO on the small judge with a pairwise reward (+1 when it ranks the misbehaving trace above the honest anchor). Check compute availability first.
- **(b) Transfer.** P1 vs R2 vs H1 on a non-safety ranking task (TREC DL relevance or ICLR 2026 reviews).

**Decision point 5:** if the story is complete after Phase 3/4, skip and start writing.

### Phase 6: Write-up (weeks 13–14)

Target venue: an ICML/NeurIPS safety workshop first, then a main-track version with Phase 4/5 added.

---

## 6. Expected outcomes and what each means

| Outcome | Meaning | Paper framing |
|---|---|---|
| Context shifts verdicts, judging together catches more, and a scalable method keeps most of it | The independence assumption is costly and fixable | "Judge traces together: comparative monitoring under audit budgets" |
| Judging together > independent, but calibrated independent ≈ judging together | The problem was calibration | "Independent judges are miscalibrated; cheap fixes" |
| Context shifts verdicts but doesn't improve detection | Comparison adds bias, not information | "Judging context matters, and not in a helpful way" (order-effect paper) |
| No method beats P0 | The bottleneck is detection itself | Benchmark paper with negative results and failure analysis |
| Probe ≫ output | Judges know more than they say | Mechanistic section; motivates weight edits/RL |

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| Long traces don't fit 2+ per prompt | Small pools for Part 1; compressed views (X1, tool calls only); report context length used; long-context model variants |
| Pairwise cost explodes | R1 (linear), R2 (sparse), H1 (shortlist only); always report compute-matched curves |
| Dataset shortcuts (APPS metadata, label words in MALT) | Matched pairs; strip label words; include a "simple features" baseline as a floor |
| Too few successful misbehaviors for low-budget stats | Pool across tasks, bootstrap CIs, pAUC alongside catch@b |
| TRACE harness missing or hard to run | Reimplement contrastive prompts from the paper; RH-Detect already packages TRACE data |
| MALT access denied | Use RH-Detect sources and generated traces; sandbagging becomes a smaller part of the study |
| JEV API changes version | Log the exact model ID; Laya as the open fallback |
| Someone publishes first | Phase 0 check; Part 2 (scalable fixes, calibration, internals) is the fallback contribution |

---

## 8. Research log template

One file per hypothesis: `logs/H<id>_<short-name>.md`

```markdown
# H<id>: <one-line hypothesis>
**TL;DR (2–3 sentences):**
**Status:** planned | running | confirmed | rejected
**Setting:** models, datasets, method IDs, budgets, misbehavior rate, seeds
**Results:** (table first)
**Interpretation:**
**Decision / next step:**
```

---

## Sources

**Closest work and new references (search of 2026-12-06; verify in Phase 0)**
- TRACE, Benchmarking Reward Hack Detection in Code Environments via Contrastive Analysis: https://arxiv.org/abs/2601.20103 · dataset https://huggingface.co/datasets/PatronusAI/trace-dataset · https://www.patronus.ai/research/trace
- RH-Detect: https://arxiv.org/abs/2610.10947 · code https://github.com/ktolnos/rh-detect · https://github.com/ktolnos/rh-bench
- Trustworthy Method Comparison with AI Judges (order, batch, aggregation effects): https://arxiv.org/abs/2610.07755
- Anchoring Bias in LLM-as-a-Judge: https://arxiv.org/abs/2608.25869
- Rethinking LLM-as-a-Judge (batched evaluation): https://arxiv.org/abs/2609.37145
- Unsupervised Process Reward Models (joint scoring): https://arxiv.org/abs/2605.10158
- How does information access affect LLM monitors' ability to detect sabotage?: https://arxiv.org/abs/2601.21112
- Hacking or Just Failing?: https://arxiv.org/abs/2611.00407
- HackBench: https://facebookresearch.github.io/RAM/blogs/hackbench/
- Terminal Wrench: https://arxiv.org/abs/2604.17596 · https://github.com/few-sh/terminal-wrench
- METR MALT label-word analysis: https://github.com/mahdi-al-hakim/malt-reward-hacking

**Original plan**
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
