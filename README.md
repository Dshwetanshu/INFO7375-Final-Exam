# Learned Source Routing for a Research Agent

Reinforcement learning for an agentic AI system that learns which information source — Wikipedia, arXiv, or Hacker News — to query for a given user question. Built for the *Reinforcement Learning for Agentic AI Systems* take-home final.

**Headline result.** Trained on live API data, the agent achieves an **8.9% improvement** in mean episode return over a random-policy baseline (0.989 ± 0.032 vs 0.909 ± 0.158, n=500), and the learned greedy policy independently recovers the expert routing pattern: Hacker News for news queries, arXiv for academic, Wikipedia for statistics — with no routing heuristics hand-coded.

## What's in this repo

```
.
├── rl_agentic_final.ipynb     # Main notebook — runs end-to-end
├── rl_agentic_final_report.pdf # 9-page technical report
├── api_cache.json              # Pre-warmed cache of real API responses
├── requirements.txt            # Python dependencies
└── README.md
```

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook rl_agentic_final.ipynb
```

Then "Restart Kernel and Run All". With the included `api_cache.json`, the full pipeline (simulated environment → real APIs → reward v1 → reward v2 → training → evaluation) runs in **under 5 minutes** with zero network calls.

To re-run against live APIs (clears the cache):

```python
import os; os.remove('api_cache.json')
# Then re-run the notebook with USE_REAL_APIS = True
```

First run takes ~30 seconds for calibration (mostly arXiv's 3-second-per-call rate limit); subsequent runs are instant from cache.

## RL methods implemented

Two from the rubric's "choose two" requirement:

1. **Exploration-strategy bandits** — ε-greedy, UCB1, Thompson Sampling, and LinUCB (contextual). Compared head-to-head on cumulative regret.
2. **Tabular Q-learning** — sequential MDP over (step, best-quality-bucket, query-type) state with source-choice as the action. Bellman updates with α=0.2, γ=0.9, ε-greedy decay 0.30→0.05.

## Agentic integration

Each information source exposes a common `query(query_type) → reward` interface, hiding HTTP, caching, retries, and reward computation. The trained Q-table drives a `ResearchAgent` that classifies an incoming query, runs a budget-2 source-selection loop, and returns the best evidence found alongside the chosen source. The same code switches between simulated sources (for development/regret computation) and three real public APIs (Wikipedia REST, arXiv Atom query, Hacker News Algolia) via a single `USE_REAL_APIS` flag.

## Reward engineering — the iteration story

The first real-API run produced only 0.4% improvement and a degenerate "always pick Wikipedia" policy. The reward function (keyword presence + length) saturated at 0.85–1.00 for every source because APIs always return text containing the search keywords. A v2 reward, query-type-aware (academic→depth, news→brevity, statistics→density), recovered 8.9% measurable improvement and produced context-dependent routing. Both results are preserved in the notebook for direct comparison; §6 of the PDF report walks through the diagnosis.

## Reproducibility

Random seeds are fixed throughout (`np.random.seed(0)` for training, `seed(r)` for run `r` of bandit experiments). Calibration uses n=3 probes per (source, query_type) pair, which is enough to differentiate sources clearly without exhausting API budgets. All numerical results in the PDF report are produced by the cells in this notebook.

## Limitations

- Reward is a keyword-density proxy, not a semantic-quality judge. A production deployment would want an LLM-based evaluator in the loop.
- Three sources is a small action space. The architecture extends to larger pools by replacing tabular Q-learning with a function approximator (linear or small MLP) — the agent loop and source interface stay the same.
- Query classifier is rule-based and could misroute. See §7.2 of the report.

## Ethics

See §8 of the PDF report. Brief version: a routing agent trained on cumulative reward will entrench high-scoring sources and starve others; mitigations include a floor on exploration rate, diversity bonuses, and periodic re-calibration. The current reward is also gameable by a source returning padded text for academic queries.

## Citation

If you use any of this:

```
RL for Agentic AI Systems — take-home final.
Implementation of tabular Q-learning + multi-armed bandits over real public APIs
(Wikipedia, arXiv, Hacker News) with disk-backed response caching. April 2026.
```

## License

Code: MIT. API responses cached in `api_cache.json` are subject to the terms of use of their respective sources (Wikipedia: CC BY-SA, arXiv: arXiv terms of use, Hacker News: HN Algolia API terms).
