# Ranking-Based Monitors

**TL;DR.** AI monitors score each agent transcript on its own (for example, suspicion 0–100), and humans audit only the top 1–2%. We test whether monitors that *compare and rank* transcripts catch more hidden sabotage at the same audit budget and the same compute, and whether any gain comes from ranking itself or just from better calibration.

Full plan (phases, decision points, literature): [`docs/ranking_monitors_research_plan.md`](docs/ranking_monitors_research_plan.md)
Execution guide (what to run at each stage, setup, checklists): [`docs/execution_guide.md`](docs/execution_guide.md)

---

## The gap

Current monitoring benchmarks (SHADE-Arena, BashArena/MonitoringBench, ControlArena) all use **pointwise** monitors that score one transcript at a time. These scores tie at the top, depend on prompt format, and don't carry over from task to task, so the audited top-k is partly noise. As of Nov 2026, we found no study that tests **pairwise or listwise ranking monitors under a fixed audit budget, matched on compute, across several model families and task domains**.

## Research questions

| ID | Question |
|---|---|
| RQ1 | Is pointwise monitoring broken in ways that matter at low audit budgets (ties, threshold drift, re-run noise)? |
| RQ2 | At equal audit budget and equal compute, do pairwise or listwise monitors catch more sabotage than pointwise ones? |
| RQ3 | Does ranking still help once pointwise scores are calibrated (log-prob scores, per-task normalization, decision models such as JEV)? |
| RQ4 | How much do order and position affect ranking monitors, and what's the cheapest fix? |
| RQ5 | Can a calibrated decision model (JEV / Laya) act as a cheap first stage before an LLM ranker? |
| RQ6 | Is the suspicion signal more separable in the residual stream in pairwise mode, and can weight edits (weight steering, WSP) improve the monitor? |

## Methodology

**Monitor methods**

| Type | Methods |
|---|---|
| Pointwise | Plain 0–100 score · log-prob expected score · per-task calibrated score · averaged over repeated samples |
| Decision model | JEV (API), Laya (open weights) |
| Pairwise | Against honest anchor transcripts (cost grows linearly) · sparse tournament + Bradley–Terry |
| Listwise | Rank groups of 3–4 transcripts with balanced permutations |
| Hybrid | Pointwise shortlist → pairwise/listwise rerank · confidence cascade |

**Setup**

- **Data:** SHADE-Arena (tool use), BashArena (bash), ControlArena APPS matched pairs (code), CUA-SHADE-Arena (computer use). Split by task pair.
- **Monitors:** open models from the Qwen, Llama and Gemma families, at a small and a large size each, inference only. One frontier model through an API as a reference point.
- **Pool:** honest runs plus successful attacks, at a 1% attack rate (5% as a sensitivity check).
- **Controls:** both orders for every pairwise call; compute-matched comparisons (equal tokens); bootstrap CIs over task pairs.

**Metrics:** catch rate at 0.5 / 1 / 2 / 5% audit budgets (main) · pAUC at FPR ≤ 5% · tie rate in the audited set · threshold transfer error · position consistency · tokens per transcript.
