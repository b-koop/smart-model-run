import { beforeEach, describe, expect, it, vi } from "vitest";

const getRankingsMock = vi.hoisted(() => vi.fn());

vi.mock("../src/model-rankings.js", async (importOriginal) => {
	const actual =
		await importOriginal<typeof import("../src/model-rankings.ts")>();
	return {
		...actual,
		getRankings: getRankingsMock,
	};
});

import {
	pickModels,
	pickModelsAcrossBudget,
	smartRun,
	formatSmartRunSummary,
	createProviderTokenTracker,
	type AgentRunner,
	type SmartRunResult,
} from "../src/smart-run.ts";
import type {
	ModelAxes,
	ModelRanking,
	RankingsTable,
} from "../src/model-rankings.ts";

const ZERO_AXES: ModelAxes = {
	correctness: 0,
	spec: 0,
	codeQuality: 0,
	efficiency: 0,
	stability: 0,
	refusal: 0,
	recovery: 0,
};

function makeModel(overrides: Partial<ModelRanking>): ModelRanking {
	return {
		id: "1",
		name: "test-model",
		vendor: "anthropic",
		score: 70,
		confidenceLower: 60,
		confidenceUpper: 80,
		trend: "stable",
		costInput: 3,
		costOutput: 15,
		costNote: "$3/$15 per MTok",
		axes: { ...ZERO_AXES },
		supportsToolCalling: false,
		toolCallReliability: 0,
		maxToolsPerCall: 0,
		usesReasoningEffort: false,
		...overrides,
	};
}

function makeTable(models: ModelRanking[]): RankingsTable {
	return { fetchedAt: new Date().toISOString(), models };
}

function successResult(text = "ok"): SmartRunResult {
	return { exitCode: 0, stdout: text, stderr: "", finalText: text };
}

function failResult(msg = "boom"): SmartRunResult {
	return {
		exitCode: 1,
		stdout: "",
		stderr: msg,
		finalText: "",
		errorMessage: msg,
	};
}

function quotaResult(msg = "Provider is out of tokens"): SmartRunResult {
	return {
		exitCode: 1,
		stdout: "",
		stderr: msg,
		finalText: "",
		errorMessage: msg,
	};
}

beforeEach(() => {
	getRankingsMock.mockReset();
});

// ── local mode ──

describe("local model selection", () => {
	it("only offers local provider selectors when local mode is requested", () => {
		const table = makeTable([
			makeModel({ name: "remote", vendor: "openai", costOutput: 0 }),
			makeModel({ name: "ornith:7b", vendor: "ollama", costOutput: 0 }),
			makeModel({
				name: "qwen2.5-coder:14b",
				vendor: "lmstudio",
				costOutput: 0,
			}),
			makeModel({ name: "dev-model:8b", vendor: "local", costOutput: 0 }),
		]);

		const result = pickModels(table, "cheap", { local: true });

		expect(result.map((entry) => entry.selector)).toContain("ollama/ornith:7b");
		expect(result.map((entry) => entry.selector)).toContain(
			"lmstudio/qwen2.5-coder:14b",
		);
		expect(result.map((entry) => entry.selector)).toContain(
			"local/dev-model:8b",
		);
		expect(result.map((entry) => entry.selector)).not.toContain(
			"openai/remote",
		);
		expect(
			result.every((entry) =>
				/^(ollama|lmstudio|local)\//.test(entry.selector),
			),
		).toBe(true);
	});

	it("prefers enumerable local registry models over ranked local candidates", () => {
		const table = makeTable([
			makeModel({ name: "ornith:35b", vendor: "ollama", costOutput: 0 }),
			makeModel({ name: "remote", vendor: "openai", costOutput: 0 }),
		]);
		const registry = {
			getAvailable: () => [
				{ provider: "lmstudio", id: "workspace-code:7b", contextWindow: 4096 },
				{ provider: "ollama", id: "project-instruct:14b", contextWindow: 8192 },
				{ provider: "local", id: "reviewer:9b", contextWindow: 16384 },
			],
		};

		const result = pickModels(table, "cheap", { local: true, registry });

		expect(result.slice(0, 3).map((entry) => entry.selector)).toEqual([
			"ollama/project-instruct:14b",
			"local/reviewer:9b",
			"lmstudio/workspace-code:7b",
		]);
		expect(
			result.findIndex((entry) => entry.selector === "ollama/ornith:35b"),
		).toBeGreaterThan(2);
	});

	it("ranks curated local models before uncurated larger models", () => {
		const result = pickModels(makeTable([]), "cheap", {
			local: true,
			fallbackSelectors: ["ollama/random-code:70b", "ollama/qwen2.5-coder:7b"],
		});

		expect(result[0].selector).toBe("ollama/qwen2.5-coder:7b");
	});

	it("ranks larger local parameter counts before smaller peer models", () => {
		const result = pickModels(makeTable([]), "cheap", {
			local: true,
			fallbackSelectors: ["ollama/generic:7b", "ollama/generic:13b"],
		});

		expect(result[0].selector).toBe("ollama/generic:13b");
	});

	it("ranks code and instruct local models before generic chat peers", () => {
		const result = pickModels(makeTable([]), "cheap", {
			local: true,
			fallbackSelectors: ["ollama/generic-chat:7b", "ollama/code-instruct:7b"],
		});

		expect(result[0].selector).toBe("ollama/code-instruct:7b");
	});

	it("uses registry context window as the final local ranking tie-breaker", () => {
		const registry = {
			getAvailable: () => [
				{ provider: "ollama", id: "peer-a:7b", contextWindow: 4096 },
				{ provider: "ollama", id: "peer-b:7b", contextWindow: 32768 },
			],
		};

		const result = pickModels(makeTable([]), "cheap", {
			local: true,
			registry,
		});

		expect(result[0].selector).toBe("ollama/peer-b:7b");
	});

	it("includes the default local fallback chain without enumerable registry models", () => {
		const result = pickModels(makeTable([]), "cheap", { local: true });

		expect(result.map((entry) => entry.selector).slice(0, 7)).toEqual([
			"ollama/ornith:35b",
			"ollama/qwen2.5-coder:32b",
			"ollama/qwen2.5-coder:14b",
			"ollama/ornith:9b",
			"ollama/ornith:7b",
			"ollama/qwen2.5-coder:7b",
			"ollama/llama3.1:8b",
		]);
	});
});

// ── pickModels ──

describe("pickModels", () => {
	const table = makeTable([
		makeModel({
			name: "cheap-good",
			score: 80,
			costOutput: 2,
			vendor: "deepseek",
		}),
		makeModel({
			name: "mid-good",
			score: 75,
			costOutput: 10,
			vendor: "openai",
		}),
		makeModel({
			name: "expensive",
			score: 90,
			costOutput: 25,
			vendor: "anthropic",
		}),
		makeModel({
			name: "no-price",
			score: 85,
			costOutput: null,
			vendor: "anthropic",
		}),
	]);

	it("cheap tier filters to models ≤$5 output", () => {
		const result = pickModels(table, "cheap");
		expect(result).toHaveLength(1);
		expect(result[0].model.name).toBe("cheap-good");
	});

	it("mid tier filters to models ≤$15 output", () => {
		const result = pickModels(table, "mid");
		expect(result).toHaveLength(2);
	});

	it("high tier includes everything including unknown-price models", () => {
		const result = pickModels(table, "high");
		expect(result).toHaveLength(4);
	});

	it("ranks by match score when needs are provided", () => {
		const t = makeTable([
			makeModel({
				name: "no-tools",
				score: 90,
				costOutput: 3,
				vendor: "openai",
				supportsToolCalling: false,
				axes: { ...ZERO_AXES, correctness: 0.9 },
			}),
			makeModel({
				name: "has-tools",
				score: 60,
				costOutput: 4,
				vendor: "openai",
				supportsToolCalling: true,
				axes: { ...ZERO_AXES, correctness: 0.8 },
			}),
		]);
		const result = pickModels(t, "mid", { needs: ["tools", "correctness"] });
		expect(result[0].model.name).toBe("has-tools");
		expect(result[0].matchScore).toBeGreaterThan(result[1].matchScore);
	});

	it("scores partial axis matches", () => {
		const t = makeTable([
			makeModel({
				name: "partial",
				score: 70,
				costOutput: 3,
				vendor: "openai",
				axes: { ...ZERO_AXES, correctness: 0.5 },
			}),
		]);
		const result = pickModels(t, "mid", { needs: ["correctness"] });
		expect(result[0].matchScore).toBeGreaterThan(0);
		expect(result[0].matchScore).toBeLessThan(1);
		expect(result[0].partial).toContain("correctness");
	});

	it("reports unmet needs", () => {
		const t = makeTable([
			makeModel({
				name: "bare",
				score: 70,
				costOutput: 3,
				vendor: "openai",
				supportsToolCalling: false,
				usesReasoningEffort: false,
			}),
		]);
		const result = pickModels(t, "mid", { needs: ["tools", "thinking"] });
		expect(result[0].unmet).toContain("tools");
		expect(result[0].unmet).toContain("thinking");
		expect(result[0].matchScore).toBe(0);
	});

	it("uses overall score as tiebreaker when match scores are equal", () => {
		const t = makeTable([
			makeModel({
				name: "lower-score",
				score: 60,
				costOutput: 3,
				vendor: "openai",
				supportsToolCalling: true,
			}),
			makeModel({
				name: "higher-score",
				score: 80,
				costOutput: 4,
				vendor: "openai",
				supportsToolCalling: true,
			}),
		]);
		const result = pickModels(t, "mid", { needs: ["tools"] });
		expect(result[0].model.name).toBe("higher-score");
	});
});

// ── pickModelsAcrossBudget ──

describe("pickModelsAcrossBudget", () => {
	const table = makeTable([
		makeModel({
			name: "cheap-no-tools",
			score: 80,
			costOutput: 2,
			vendor: "deepseek",
			supportsToolCalling: false,
		}),
		makeModel({
			name: "mid-with-tools",
			score: 75,
			costOutput: 10,
			vendor: "openai",
			supportsToolCalling: true,
			toolCallReliability: 0.95,
		}),
		makeModel({
			name: "expensive-all",
			score: 90,
			costOutput: 25,
			vendor: "anthropic",
			supportsToolCalling: true,
			toolCallReliability: 0.95,
			usesReasoningEffort: true,
			axes: { ...ZERO_AXES, correctness: 1, codeQuality: 0.9 },
		}),
	]);

	it("stays in budget when match is good enough", () => {
		const result = pickModelsAcrossBudget(table, "mid", {
			ceiling: "high",
			needs: ["tools"],
		});
		expect(result.tier).toBe("mid");
		expect(result.escalated).toBe(false);
		expect(result.models[0].model.name).toBe("mid-with-tools");
	});

	it("escalates to ceiling when budget has no match", () => {
		const result = pickModelsAcrossBudget(table, "cheap", {
			ceiling: "mid",
			needs: ["tools"],
			minMatch: 0.8,
		});
		expect(result.tier).toBe("mid");
		expect(result.escalated).toBe(true);
		expect(result.models[0].model.name).toBe("mid-with-tools");
	});

	it("does NOT escalate when no ceiling set", () => {
		const result = pickModelsAcrossBudget(table, "cheap", {
			needs: ["tools"],
			minMatch: 0.8,
		});
		expect(result.tier).toBe("cheap");
		expect(result.escalated).toBe(false);
	});

	it("escalates through mid to high if mid also insufficient", () => {
		const result = pickModelsAcrossBudget(table, "cheap", {
			ceiling: "high",
			needs: ["tools", "thinking", "correctness"],
			minMatch: 0.8,
		});
		expect(result.tier).toBe("high");
		expect(result.escalated).toBe(true);
		expect(result.models[0].model.name).toBe("expensive-all");
	});

	it("stops at ceiling even if higher tiers have better matches", () => {
		const result = pickModelsAcrossBudget(table, "cheap", {
			ceiling: "mid",
			needs: ["tools", "thinking", "correctness"],
			minMatch: 0.8,
		});
		// mid doesn't have thinking+correctness, so falls back to best-effort from cheap
		expect(result.tier).toBe("cheap");
		expect(result.escalated).toBe(false);
	});

	it("returns budget tier models when no needs specified", () => {
		const result = pickModelsAcrossBudget(table, "cheap", { ceiling: "high" });
		expect(result.tier).toBe("cheap");
		expect(result.models.length).toBeGreaterThan(0);
	});
});

// ── smartRun ──

describe("smartRun", () => {
	it("runs local fallback candidates without fetching remote rankings", async () => {
		getRankingsMock.mockRejectedValue(
			new Error("remote rankings should not be fetched"),
		);
		const runner = vi
			.fn<AgentRunner>()
			.mockResolvedValueOnce(successResult("local done"));

		const result = await smartRun({
			budget: "cheap",
			thinking: "off",
			prompt: "test",
			tools: ["read"],
			cwd: "/tmp",
			runner,
			local: true,
		});

		expect(result.ok).toBe(true);
		expect(result.finalModel).toBe("ollama/ornith:35b");
		expect(getRankingsMock).not.toHaveBeenCalled();
		expect(runner).toHaveBeenCalledWith(
			expect.objectContaining({
				model: "ollama/ornith:35b",
				timeoutMs: 10 * 60_000,
			}),
		);
	});

	it("respects explicit timeout overrides in local mode", async () => {
		const runner = vi
			.fn<AgentRunner>()
			.mockResolvedValueOnce(successResult("local done"));

		await smartRun({
			budget: "cheap",
			thinking: "off",
			prompt: "test",
			tools: [],
			cwd: "/tmp",
			runner,
			local: true,
			timeoutMs: 12_345,
		});

		expect(runner).toHaveBeenCalledWith(
			expect.objectContaining({ timeoutMs: 12_345 }),
		);
	});

	it("runs enumerable local registry candidates before fallback candidates", async () => {
		const runner = vi
			.fn<AgentRunner>()
			.mockResolvedValue(successResult("done"));
		const registry = {
			getAvailable: () => [
				{ provider: "ollama", id: "workspace-code:13b", contextWindow: 8192 },
			],
		};

		const result = await smartRun({
			budget: "cheap",
			thinking: "off",
			prompt: "test",
			tools: [],
			cwd: "/tmp",
			runner,
			local: true,
			modelRegistry: registry,
		});

		expect(result.finalModel).toBe("ollama/workspace-code:13b");
	});

	it("uses fallbackSelectors when no rankings available", async () => {
		const runner = vi
			.fn<AgentRunner>()
			.mockResolvedValueOnce(successResult("done"));

		const result = await smartRun({
			budget: "cheap",
			thinking: "off",
			prompt: "test",
			tools: ["read"],
			cwd: "/tmp",
			runner,
			fallbackSelectors: ["openai/gpt-4o-mini"],
			_rankings: null,
		});

		expect(result.ok).toBe(true);
		expect(result.finalModel).toBe("openai/gpt-4o-mini");
		expect(runner).toHaveBeenCalledOnce();
	});

	it("reroutes future calls away from providers that run out of tokens", async () => {
		const providerTokenTracker = createProviderTokenTracker();
		const firstRunner = vi
			.fn<AgentRunner>()
			.mockResolvedValueOnce(quotaResult("insufficient_quota: out of tokens"))
			.mockResolvedValueOnce(successResult("ok from anthropic"));
		const secondRunner = vi
			.fn<AgentRunner>()
			.mockResolvedValueOnce(successResult("ok without openai"));
		const options = {
			budget: "cheap" as const,
			thinking: "off",
			prompt: "test",
			tools: [],
			cwd: "/tmp",
			fallbackSelectors: ["openai/empty", "anthropic/backup"],
			_rankings: null,
			providerTokenTracker,
		};

		const first = await smartRun({ ...options, runner: firstRunner });
		const second = await smartRun({ ...options, runner: secondRunner });

		expect(first.ok).toBe(true);
		expect(first.attempts[0]).toMatchObject({
			selector: "openai/empty",
			outOfTokens: true,
		});
		expect(first.finalModel).toBe("anthropic/backup");
		expect(second.attempts[0]).toMatchObject({
			selector: "openai/empty",
			status: "skipped",
			outOfTokens: true,
		});
		expect(second.finalModel).toBe("anthropic/backup");
		expect(secondRunner).toHaveBeenCalledOnce();
		expect(secondRunner).toHaveBeenCalledWith(
			expect.objectContaining({ model: "anthropic/backup" }),
		);
	});

	it("skips later candidates from a provider after token exhaustion in the same run", async () => {
		const runner = vi
			.fn<AgentRunner>()
			.mockResolvedValueOnce(quotaResult("credit balance is too low"))
			.mockResolvedValueOnce(successResult("ok from other provider"));

		const result = await smartRun({
			budget: "cheap",
			thinking: "off",
			prompt: "test",
			tools: [],
			cwd: "/tmp",
			runner,
			fallbackSelectors: [
				"openai/empty",
				"openai/also-empty",
				"anthropic/backup",
			],
			_rankings: null,
		});

		expect(result.finalModel).toBe("anthropic/backup");
		expect(result.attempts.map((attempt) => attempt.status)).toEqual([
			"failed",
			"skipped",
			"success",
		]);
		expect(result.attempts[1]).toMatchObject({
			selector: "openai/also-empty",
			outOfTokens: true,
		});
		expect(runner).toHaveBeenCalledTimes(2);
	});

	it("does not mark transient rate limits as out-of-token provider blocks", async () => {
		const providerTokenTracker = createProviderTokenTracker();
		const runner = vi
			.fn<AgentRunner>()
			.mockResolvedValueOnce(failResult("rate limited"))
			.mockResolvedValueOnce(successResult("ok"));

		const result = await smartRun({
			budget: "cheap",
			thinking: "off",
			prompt: "test",
			tools: [],
			cwd: "/tmp",
			runner,
			fallbackSelectors: ["openai/rate-limited", "openai/retryable"],
			_rankings: null,
			providerTokenTracker,
		});

		expect(result.finalModel).toBe("openai/retryable");
		expect(result.attempts[0].outOfTokens).toBe(false);
		expect(providerTokenTracker.isOutOfTokens("openai")).toBe(false);
		expect(runner).toHaveBeenCalledTimes(2);
	});

	it("falls back to next model on failure", async () => {
		const runner = vi
			.fn<AgentRunner>()
			.mockResolvedValueOnce(failResult("rate limited"))
			.mockResolvedValueOnce(successResult("ok from second"));

		const result = await smartRun({
			budget: "cheap",
			thinking: "low",
			prompt: "test",
			tools: ["read"],
			cwd: "/tmp",
			runner,
			fallbackSelectors: ["openai/bad-model", "anthropic/claude-haiku-4.5"],
			_rankings: null,
		});

		expect(result.ok).toBe(true);
		expect(result.finalModel).toBe("anthropic/claude-haiku-4.5");
		expect(result.attempts).toHaveLength(2);
		expect(result.attempts[0].status).toBe("failed");
		expect(result.attempts[1].status).toBe("success");
	});

	it("returns ok=false when all candidates fail", async () => {
		const runner = vi.fn<AgentRunner>().mockResolvedValue(failResult("nope"));

		const result = await smartRun({
			budget: "cheap",
			thinking: "off",
			prompt: "test",
			tools: [],
			cwd: "/tmp",
			runner,
			fallbackSelectors: ["a/b", "c/d"],
			_rankings: null,
		});

		expect(result.ok).toBe(false);
		expect(result.attempts).toHaveLength(2);
	});

	it("picks best-matching model from rankings with needs", async () => {
		const runner = vi
			.fn<AgentRunner>()
			.mockResolvedValue(successResult("reviewed"));
		const table = makeTable([
			makeModel({
				name: "bad-match",
				score: 90,
				costOutput: 3,
				vendor: "openai",
				supportsToolCalling: false,
			}),
			makeModel({
				name: "good-match",
				score: 70,
				costOutput: 4,
				vendor: "openai",
				supportsToolCalling: true,
				axes: { ...ZERO_AXES, correctness: 0.9 },
			}),
		]);

		const result = await smartRun({
			budget: "mid",
			thinking: "low",
			prompt: "review",
			tools: ["read"],
			cwd: "/tmp",
			runner,
			needs: ["tools", "correctness"],
			_rankings: table,
		});

		expect(result.ok).toBe(true);
		expect(result.finalModel).toBe("openai/good-match");
	});

	it("escalates tier when ceiling allows", async () => {
		const runner = vi.fn<AgentRunner>().mockResolvedValue(successResult("ok"));
		const table = makeTable([
			makeModel({
				name: "cheap-bad",
				score: 80,
				costOutput: 2,
				vendor: "openai",
				supportsToolCalling: false,
			}),
			makeModel({
				name: "mid-good",
				score: 75,
				costOutput: 10,
				vendor: "openai",
				supportsToolCalling: true,
			}),
		]);

		const result = await smartRun({
			budget: "cheap",
			ceiling: "mid",
			thinking: "off",
			prompt: "test",
			tools: ["read"],
			cwd: "/tmp",
			runner,
			needs: ["tools"],
			minMatch: 0.8,
			_rankings: table,
		});

		expect(result.ok).toBe(true);
		expect(result.escalated).toBe(true);
		expect(result.tier).toBe("mid");
	});

	it("returns noMatchReason when nothing fits and no fallbacks", async () => {
		const runner = vi.fn<AgentRunner>();
		const table = makeTable([
			makeModel({
				name: "only-model",
				score: 80,
				costOutput: 2,
				vendor: "openai",
			}),
		]);

		const result = await smartRun({
			budget: "cheap",
			thinking: "off",
			prompt: "test",
			tools: [],
			cwd: "/tmp",
			runner,
			needs: ["tools", "thinking"],
			minMatch: 0.8,
			_rankings: table,
		});

		expect(result.ok).toBe(false);
		expect(result.noMatchReason).toBeDefined();
		expect(runner).not.toHaveBeenCalled();
	});
	it("uses scoped models instead of falling back to ranked candidates", async () => {
		const runner = vi
			.fn<AgentRunner>()
			.mockResolvedValue(successResult("scoped"));
		const table = makeTable([
			makeModel({
				name: "higher-ranked",
				score: 99,
				costOutput: 1,
				vendor: "openai",
			}),
			makeModel({
				name: "chosen-scope",
				score: 10,
				costOutput: 100,
				vendor: "anthropic",
			}),
		]);

		const result = await smartRun({
			budget: "cheap",
			thinking: "off",
			prompt: "test",
			tools: [],
			cwd: "/tmp",
			runner,
			fallbackSelectors: ["openai/fallback"],
			scopedModels: [{ model: { provider: "anthropic", id: "chosen-scope" } }],
			_rankings: table,
		});

		expect(result.ok).toBe(true);
		expect(result.finalModel).toBe("anthropic/chosen-scope");
		expect(runner).toHaveBeenCalledTimes(1);
		expect(runner).toHaveBeenCalledWith(
			expect.objectContaining({ model: "anthropic/chosen-scope" }),
		);
	});
});

// ── scoped model selection ──

describe("scoped model selection", () => {
	it("offers scoped models before stronger available models", () => {
		const table = makeTable([
			makeModel({
				name: "global-best",
				score: 99,
				costOutput: 1,
				vendor: "openai",
			}),
			makeModel({
				name: "scoped-second",
				score: 50,
				costOutput: 20,
				vendor: "google",
			}),
			makeModel({
				name: "scoped-first",
				score: 40,
				costOutput: 30,
				vendor: "anthropic",
			}),
		]);

		const result = pickModels(table, "cheap", {
			scopedModels: [
				{ model: { provider: "anthropic", id: "scoped-first" } },
				{ model: { provider: "google", id: "scoped-second" } },
			],
		});

		expect(result.map((entry) => entry.selector)).toEqual([
			"anthropic/scoped-first",
			"google/scoped-second",
		]);
	});

	it("falls back to ranked models when no scoped model is available", () => {
		const table = makeTable([
			makeModel({
				name: "blocked",
				score: 99,
				costOutput: 1,
				vendor: "openai",
			}),
			makeModel({
				name: "global-best",
				score: 90,
				costOutput: 2,
				vendor: "openai",
			}),
		]);
		const registry = {
			find: (_provider: string, id: string) =>
				id === "missing-scope" || id === "blocked" ? null : { id },
		};

		const result = pickModels(table, "cheap", {
			registry,
			scopedModels: [{ model: { provider: "anthropic", id: "missing-scope" } }],
		});

		expect(result.map((entry) => entry.selector)).toEqual([
			"openai/global-best",
		]);
	});
});

// ── selector parsing & model availability ──

describe("selector parsing & model availability", () => {
	it("models with unknown vendors get 'openrouter' prefix in selector", () => {
		const table = makeTable([
			makeModel({
				name: "mystery-model",
				score: 80,
				costOutput: 3,
				vendor: "mistral",
			}),
		]);
		const result = pickModels(table, "mid");
		expect(result).toHaveLength(1);
		expect(result[0].selector).toBe("openrouter/mystery-model");
	});

	it("models with 'kimi' vendor map to 'openrouter'", () => {
		const table = makeTable([
			makeModel({
				name: "kimi-chat",
				score: 70,
				costOutput: 2,
				vendor: "kimi",
			}),
		]);
		const result = pickModels(table, "mid");
		expect(result[0].selector).toBe("openrouter/kimi-chat");
	});

	it("models with 'glm' vendor map to 'openrouter'", () => {
		const table = makeTable([
			makeModel({ name: "glm-4", score: 70, costOutput: 2, vendor: "glm" }),
		]);
		const result = pickModels(table, "mid");
		expect(result[0].selector).toBe("openrouter/glm-4");
	});

	it("registry returning falsy filters model out", () => {
		const table = makeTable([
			makeModel({
				name: "blocked",
				score: 80,
				costOutput: 3,
				vendor: "openai",
			}),
			makeModel({
				name: "allowed",
				score: 70,
				costOutput: 4,
				vendor: "openai",
			}),
		]);
		const registry = {
			find: (_provider: string, id: string) =>
				id === "allowed" ? { id } : null,
		};
		const result = pickModels(table, "mid", { registry });
		expect(result).toHaveLength(1);
		expect(result[0].model.name).toBe("allowed");
	});

	it("registry returning truthy keeps model in results", () => {
		const table = makeTable([
			makeModel({
				name: "present",
				score: 80,
				costOutput: 3,
				vendor: "anthropic",
			}),
		]);
		const registry = {
			find: (_provider: string, _id: string) => ({ exists: true }),
		};
		const result = pickModels(table, "mid", { registry });
		expect(result).toHaveLength(1);
		expect(result[0].model.name).toBe("present");
	});

	it("registry with no find method means all models pass", () => {
		const table = makeTable([
			makeModel({ name: "a", score: 80, costOutput: 3, vendor: "openai" }),
			makeModel({ name: "b", score: 70, costOutput: 4, vendor: "anthropic" }),
		]);
		const registry = {};
		const result = pickModels(table, "mid", { registry });
		expect(result).toHaveLength(2);
	});

	it("models filtered by registry don't appear in results at all", () => {
		const table = makeTable([
			makeModel({ name: "gone", score: 90, costOutput: 2, vendor: "deepseek" }),
			makeModel({
				name: "stays",
				score: 60,
				costOutput: 3,
				vendor: "deepseek",
			}),
		]);
		const registry = {
			find: (_provider: string, id: string) =>
				id === "stays" ? true : undefined,
		};
		const result = pickModels(table, "mid", { registry });
		expect(result).toHaveLength(1);
		expect(result[0].model.name).toBe("stays");
		expect(result.find((r) => r.model.name === "gone")).toBeUndefined();
	});
});

// ── cost boundaries & degenerate inputs ──

describe("cost boundaries & degenerate inputs", () => {
	it("model with costOutput exactly $5 IS included in cheap tier", () => {
		const table = makeTable([makeModel({ name: "boundary-5", costOutput: 5 })]);
		const result = pickModels(table, "cheap");
		expect(result).toHaveLength(1);
		expect(result[0].model.name).toBe("boundary-5");
	});

	it("model with costOutput $5.01 is NOT included in cheap tier", () => {
		const table = makeTable([makeModel({ name: "over-5", costOutput: 5.01 })]);
		const result = pickModels(table, "cheap");
		expect(result).toHaveLength(0);
	});

	it("model with costOutput exactly $15 IS included in mid tier", () => {
		const table = makeTable([
			makeModel({ name: "boundary-15", costOutput: 15 }),
		]);
		const result = pickModels(table, "mid");
		expect(result).toHaveLength(1);
		expect(result[0].model.name).toBe("boundary-15");
	});

	it("model with costOutput $15.01 is NOT included in mid tier", () => {
		const table = makeTable([
			makeModel({ name: "over-15", costOutput: 15.01 }),
		]);
		const result = pickModels(table, "mid");
		expect(result).toHaveLength(0);
	});

	it("empty model table returns empty results from pickModels", () => {
		const table = makeTable([]);
		expect(pickModels(table, "cheap")).toHaveLength(0);
		expect(pickModels(table, "mid")).toHaveLength(0);
		expect(pickModels(table, "high")).toHaveLength(0);
	});

	it("empty model table with pickModelsAcrossBudget returns empty models array", () => {
		const table = makeTable([]);
		const result = pickModelsAcrossBudget(table, "cheap", { ceiling: "high" });
		expect(result.models).toHaveLength(0);
	});

	it("table with only null-cost models: cheap returns empty, mid returns empty, high returns them", () => {
		const table = makeTable([
			makeModel({ name: "null-a", costOutput: null }),
			makeModel({ name: "null-b", costOutput: null }),
		]);
		expect(pickModels(table, "cheap")).toHaveLength(0);
		expect(pickModels(table, "mid")).toHaveLength(0);
		const high = pickModels(table, "high");
		expect(high).toHaveLength(2);
	});

	it("model with costOutput of 0 (free model) appears in all tiers", () => {
		const table = makeTable([makeModel({ name: "free", costOutput: 0 })]);
		expect(pickModels(table, "cheap")).toHaveLength(1);
		expect(pickModels(table, "mid")).toHaveLength(1);
		expect(pickModels(table, "high")).toHaveLength(1);
	});

	it("very high cost (1000) only in high tier", () => {
		const table = makeTable([
			makeModel({ name: "expensive", costOutput: 1000 }),
		]);
		expect(pickModels(table, "cheap")).toHaveLength(0);
		expect(pickModels(table, "mid")).toHaveLength(0);
		expect(pickModels(table, "high")).toHaveLength(1);
	});
});

// ── formatSmartRunSummary ──

describe("formatSmartRunSummary", () => {
	it("shows model on success", () => {
		const summary = formatSmartRunSummary({
			ok: true,
			finalModel: "openai/gpt-5.3-codex",
			output: "result",
			attempts: [
				{
					selector: "openai/gpt-5.3-codex",
					score: 61,
					cost: 5,
					matchScore: 0.9,
					status: "success",
				},
			],
			tier: "cheap",
			escalated: false,
			rankings: { fetchedAt: "2026-07-03T10:00:00Z", candidateCount: 5 },
		});
		expect(summary).toContain("openai/gpt-5.3-codex");
	});

	it("shows escalation info", () => {
		const summary = formatSmartRunSummary({
			ok: true,
			finalModel: "openai/model",
			output: "",
			attempts: [
				{
					selector: "openai/model",
					score: 70,
					cost: 10,
					matchScore: 0.8,
					status: "success",
				},
			],
			tier: "mid",
			escalated: true,
			rankings: null,
		});
		expect(summary).toContain("Escalated");
		expect(summary).toContain("mid");
	});

	it("shows all attempts on failure", () => {
		const summary = formatSmartRunSummary({
			ok: false,
			finalModel: null,
			output: "",
			attempts: [
				{
					selector: "a/b",
					score: 70,
					cost: 5,
					matchScore: 0.9,
					status: "failed",
					errorMessage: "timeout",
				},
				{
					selector: "c/d",
					score: 60,
					cost: 2,
					matchScore: 0.6,
					status: "failed",
					errorMessage: "exit 1",
				},
			],
			tier: "cheap",
			escalated: false,
			rankings: null,
		});
		expect(summary).toContain("All models failed");
		expect(summary).toContain("match=90%");
	});

	it("shows noMatchReason", () => {
		const summary = formatSmartRunSummary({
			ok: false,
			finalModel: null,
			output: "",
			attempts: [],
			tier: "cheap",
			escalated: false,
			rankings: null,
			noMatchReason: "No models have: tools, thinking",
		});
		expect(summary).toContain("No match:");
		expect(summary).toContain("tools, thinking");
	});
});
