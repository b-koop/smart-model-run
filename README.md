# smart-model-run

Benchmark-driven smart model selection and fallback execution for agent workloads.

## Install

```sh
pnpm add smart-model-run
```

For local development from `the-watch`:

```json
{
  "dependencies": {
    "smart-model-run": "file:../smart-model-run"
  }
}
```

## Usage

```ts
import { smartRun } from "smart-model-run";

const result = await smartRun({
  budget: "cheap",
  ceiling: "mid",
  thinking: "low",
  prompt: "Review this diff for correctness issues.",
  tools: ["read", "grep", "find", "ls"],
  needs: ["tools", "correctness", "codeQuality"],
  cwd: process.cwd(),
  runner: async (input) => runYourAgent(input),
  fallbackSelectors: ["openai/gpt-4o-mini"],
});
```

The library fetches model benchmark metadata from `aistupidlevel.info`, caches it at `~/.pi/agent/model-rankings.json` for 6 hours, and falls back to cached rankings on network failure.

## Core exports

- `smartRun()` — select ranked candidates, run them, and fallback on failure.
- `pickModels()` — rank models within a budget tier.
- `pickModelsAcrossBudget()` — escalate across allowed budget tiers when no model meets `minMatch`.
- `getRankings()` / `forceRefreshRankings()` — fetch and cache live benchmark rankings.
- `formatSmartRunSummary()` / `formatRankings()` — human-readable summaries.
