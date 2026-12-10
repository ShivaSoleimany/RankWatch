# Ranking-Based Monitors

**TL;DR.** Agent traces are hard to analyze, so in practice other LLMs judge them for reward hacking, sandbagging, intentional cheating, sabotage and other harmful behavior, and humans audit only the top 1–2% they flag. Every current method judges each trace **independently**, mainly because several long traces don't fit in one context window. **Part 1** tests whether that assumption costs anything: does judging traces in order, in pairs, in groups or all at once change the verdicts, and does it catch more misbehavior at the same audit budget and compute? **Part 2** (only if there is a gap) finds ways to keep the benefit under real context limits, and checks whether calibration alone does as well.

Full plan (phases, decision points, literature): [`docs/ranking_monitors_research_plan.md`](docs/ranking_monitors_research_plan.md)
Execution guide (what to run at each stage, setup, checklists): [`docs/execution_guide.md`](docs/execution_guide.md)

---

## The gap

Judges and monitors for agent traces (SHADE-Arena, BashArena/MonitoringBench, ControlArena, reward-hacking detectors) score one trace at a time. Fixes such as rubric calibration and multi-judge aggregation keep that assumption. These scores tie at the top, depend on prompt format, and don't carry over from task to task, so the audited top-k is partly noise.

The closest prior work, **TRACE** (Patronus AI, 2026), found that judges detect code reward hacks better when they see trajectories side by side (best model's macro-F1 goes from 45% one at a time to 63% in clusters of 10), but with large models only, no audit budgets, no compute matching, and clusters capped at 10 by context limits. As of Dec 2026 we found no **systematic study of judging context** (independent, sequential, pairwise, listwise, all at once) across **several misbehavior types and domains**, with **open model families**, **audit-budget and compute-matched metrics**, and **scalable fixes** for the context-window limit. We build on TRACE's data and harness and on RH-Detect's unified datasets.

## Research questions

**Part 1: is there a gap?**

| ID | Question |
|---|---|
| RQ1 | Is independent judging unreliable at low audit budgets (ties, threshold drift, re-run noise)? |
| RQ2 | Does the judging context (order, pairwise, group, all at once) change the verdict on the same trace, and by how much? |
| RQ3 | At equal audit budget and equal compute, does judging traces together catch more misbehavior? |
| RQ4 | How much of the context effect is order and position bias, and what's the cheapest fix? |

**Part 2: closing the gap**

| ID | Question |
|---|---|
| RQ5 | Is the gain from comparison itself, or just from better calibration (log-prob scores, per-task normalization, JEV/Laya)? |
| RQ6 | Can anchors, sparse tournaments, shortlist-then-rerank or compressed traces keep the gain when traces don't fit in one context window? |
| RQ7 | Can a calibrated decision model (JEV / Laya) act as a cheap first stage in a cascade? |
| RQ8 | Is the misbehavior signal more separable in the residual stream when traces are judged together, and can weight edits (weight steering, WSP) improve the judge? |

## Methodology

**Judge methods**

| Part | Type | Methods |
|---|---|---|
| 1 | Independent | Plain 0–100 score · log-prob expected score · averaged over repeated samples |
| 1 | Dependent (small pools) | Sequential (earlier traces in context) · dense pairwise · listwise groups of 3–4 · all at once |
| 2 | Calibrated independent | Per-task calibrated score · decision models JEV (API) and Laya (open) |
| 2 | Scalable comparison | Pairwise against honest anchors · sparse tournament + Bradley–Terry · shortlist → rerank · compressed traces → listwise |
| 2 | Hybrid | Confidence cascade (decision model → LLM rerank) |

**Setup**

- **Data:** TRACE and RH-Detect sources (reward hacking), METR MALT (reward hacking, sandbagging; gated), SHADE-Arena (tool use), BashArena (bash), ControlArena APPS matched pairs (code), CUA-SHADE-Arena (computer use). Split by task.
- **Judges:** open models from the Qwen, Llama and Gemma families, at a small and a large size each, inference only. One frontier model through an API as a reference point.
- **Pools:** Part 1 uses small pools (5–10 full traces, as in TRACE) so every context arm sees the same traces; Part 2 uses full pools at a 1% misbehavior rate (5% as a sensitivity check).
- **Controls:** both orders for every pairwise call, balanced permutations for groups; compute-matched comparisons (equal tokens); bootstrap CIs over tasks.

**Metrics:** catch rate at 0.5 / 1 / 2 / 5% audit budgets (main) · pAUC at FPR ≤ 5% · context shift (rank change vs re-run noise) · tie rate in the audited set · threshold transfer error · position consistency · tokens per trace.
