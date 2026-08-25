/**
 * smart-run: benchmark-driven sub-agent execution.
 *
 * Usage:
 *   const result = await smartRun({
 *     budget: "cheap",
 *     ceiling: "mid",  // highest tier allowed if cheap has no match
 *     thinking: "low",
 *     prompt: "Review this diff for correctness issues.",
 *     tools: ["read", "grep", "find", "ls"],
 *     needs: ["tools", "correctness", "codeQuality"],
 *     cwd: "/path/to/repo",
 *     runner: spawnPiAgent,
 *   });
 *
 * Picks the closest-matching model from live aistupidlevel.info benchmarks.
 * Starts at the requested budget tier; if nothing matches well enough,
 * escalates up to the ceiling. Falls back through the ranked list on failure.
 */

import {
	getRankings,
	type AxisName,
	type ModelRanking,
	type RankingsTable,
} from "./model-rankings.js";

// ── Budget tiers ──

export type Tier = "cheap" | "mid" | "high";

const OUTPUT_COST_CEILING: Record<Tier, number> = {
	cheap: 5,
	mid: 15,
	high: Number.MAX_SAFE_INTEGER,
};

const LOCAL_PROVIDERS = new Set(["ollama", "lmstudio", "local"]);

export const DEFAULT_LOCAL_FALLBACK_SELECTORS = [
	"ollama/ornith:35b",
	"ollama/qwen2.5-coder:32b",
	"ollama/qwen2.5-coder:14b",
	"ollama/ornith:9b",
	"ollama/ornith:7b",
	"ollama/qwen2.5-coder:7b",
	"ollama/llama3.1:8b",
] as const;

const LOCAL_TIMEOUT_MS = 10 * 60_000;

const TIER_ORDER: Tier[] = ["cheap", "mid", "high"];

function tiersInRange(budget: Tier, ceiling?: Tier): Tier[] {
	const start = TIER_ORDER.indexOf(budget);
	const end = ceiling ? TIER_ORDER.indexOf(ceiling) : start;
	if (start < 0 || end < start) return [budget];
	return TIER_ORDER.slice(start, end + 1);
}

// ── Needs: what the caller wants from a model ──

const AXIS_NAMES: Set<string> = new Set<string>([
	"correctness",
	"spec",
	"codeQuality",
	"efficiency",
	"stability",
	"refusal",
	"recovery",
]);

export type Need = "tools" | "reliable-tools" | "thinking" | AxisName;

const AXIS_STRONG_THRESHOLD = 0.7;

function needScore(m: ModelRanking, need: Need): number {
	switch (need) {
		case "tools":
			return m.supportsToolCalling ? 1 : 0;
		case "reliable-tools":
			return m.toolCallReliability >= 0.9 ? 1 : m.toolCallReliability;
		case "thinking":
			return m.usesReasoningEffort ? 1 : 0;
		default:
			if (AXIS_NAMES.has(need)) return m.axes[need as AxisName] ?? 0;
			return 0;
	}
}

export type ModelMatch = {
	selector: string;
	model: ModelRanking;
	matchScore: number;
	met: Need[];
	partial: Need[];
	unmet: Need[];
};

function scoreModel(
	m: ModelRanking,
	needs: Need[],
): {
	matchScore: number;
	met: Need[];
	partial: Need[];
	unmet: Need[];
} {
	if (needs.length === 0)
		return { matchScore: 1, met: [], partial: [], unmet: [] };
	const met: Need[] = [];
	const partial: Need[] = [];
	const unmet: Need[] = [];
	let total = 0;
	for (const need of needs) {
		const s = needScore(m, need);
		total += s;
		if (AXIS_NAMES.has(need)) {
			if (s >= AXIS_STRONG_THRESHOLD) met.push(need);
			else if (s > 0) partial.push(need);
			else unmet.push(need);
		} else {
			if (s >= 1) met.push(need);
			else if (s > 0) partial.push(need);
			else unmet.push(need);
		}
	}
	return { matchScore: total / needs.length, met, partial, unmet };
}

// ── Vendor → Pi provider mapping ──

const VENDOR_TO_PROVIDER: Record<string, string> = {
	anthropic: "anthropic",
	openai: "openai",
	google: "google",
	deepseek: "deepseek",
	kimi: "openrouter",
	glm: "openrouter",
	ollama: "ollama",
	lmstudio: "lmstudio",
	local: "local",
};

function toPiSelector(model: ModelRanking): string {
	const provider = VENDOR_TO_PROVIDER[model.vendor] ?? "openrouter";
	return `${provider}/${model.name}`;
}

// ── Runner interface (matches vette-beta's PiAgentRunner) ──

export type SmartRunInput = {
	cwd: string;
	prompt: string;
	model: string;
	thinking: string;
	tools: string[];
	timeoutMs: number;
	signal?: AbortSignal;
	extensionPaths?: string[];
};

export type SmartRunResult = {
	exitCode: number;
	stdout: string;
	stderr: string;
	timedOut?: boolean;
	finalText: string;
	errorMessage?: string;
	durationMs?: number;
	inputTokens?: number;
	outputTokens?: number;
};

export type AgentRunner = (input: SmartRunInput) => Promise<SmartRunResult>;

export type ProviderTokenTracker = {
	isOutOfTokens: (provider: string) => boolean;
	markOutOfTokens: (
		provider: string,
		details?: { selector?: string; reason?: string },
	) => void;
	clear?: (provider?: string) => void;
};

export function createProviderTokenTracker(): ProviderTokenTracker {
	const blocked = new Set<string>();
	return {
		isOutOfTokens: (provider: string) => blocked.has(provider),
		markOutOfTokens: (provider: string) => {
			blocked.add(provider);
		},
		clear: (provider?: string) => {
			if (provider) blocked.delete(provider);
			else blocked.clear();
		},
	};
}

function isOutOfTokensResult(result: SmartRunResult): boolean {
	const text = [result.errorMessage, result.stderr, result.stdout]
		.filter(Boolean)
		.join("\n")
		.toLowerCase();
	return [
		"out of tokens",
		"out of token",
		"insufficient_quota",
		"quota exceeded",
		"token quota exceeded",
		"exceeded your current quota",
		"credit balance is too low",
		"no credits",
		"insufficient credits",
		"billing hard limit",
	].some((pattern) => text.includes(pattern));
}

// ── Model availability check ──

type RegistryModelLike = {
	provider?: string;
	id?: string;
	name?: string;
	reasoning?: boolean;
	contextWindow?: number;
	cost?: { input?: number; output?: number };
};

type ScopedModelLike = RegistryModelLike & {
	model?: RegistryModelLike;
	thinkingLevel?: string;
};

type ModelRegistryLike = {
	find?: (provider: string, id: string) => unknown;
	getAvailable?: () => unknown[];
};

function splitSelector(
	selector: string,
): { provider: string; id: string } | undefined {
	const slash = selector.indexOf("/");
	if (slash <= 0 || slash === selector.length - 1) return undefined;
	return { provider: selector.slice(0, slash), id: selector.slice(slash + 1) };
}

function isAvailable(selector: string, registry?: ModelRegistryLike): boolean {
	if (!registry?.find) return true;
	const split = splitSelector(selector);
	if (!split) return false;
	return Boolean(registry.find(split.provider, split.id));
}

function isLocalProvider(provider: string): boolean {
	return LOCAL_PROVIDERS.has(provider.toLowerCase());
}

function isLocalSelector(selector: string): boolean {
	const split = splitSelector(selector);
	return split ? isLocalProvider(split.provider) : false;
}

function registryModels(registry?: ModelRegistryLike): RegistryModelLike[] {
	if (!registry?.getAvailable) return [];
	try {
		return registry
			.getAvailable()
			.filter((m): m is RegistryModelLike =>
				Boolean(m && typeof m === "object"),
			);
	} catch {
		return [];
	}
}

function selectorFromRegistryModel(
	model: RegistryModelLike,
): string | undefined {
	if (!model.provider || !model.id) return undefined;
	return `${model.provider}/${model.id}`;
}

function selectorFromScopedModel(scoped: ScopedModelLike): string | undefined {
	return selectorFromRegistryModel(scoped.model ?? scoped);
}

function scopedModelEntries(
	scopedModels?: readonly ScopedModelLike[],
): Array<{ selector: string; model?: RegistryModelLike; thinking?: string }> {
	if (!scopedModels?.length) return [];
	const seen = new Set<string>();
	const entries: Array<{
		selector: string;
		model?: RegistryModelLike;
		thinking?: string;
	}> = [];
	for (const scoped of scopedModels) {
		const selector = selectorFromScopedModel(scoped);
		if (!selector || seen.has(selector)) continue;
		seen.add(selector);
		entries.push({
			selector,
			model: scoped.model ?? scoped,
			thinking: scoped.thinkingLevel,
		});
	}
	return entries;
}

function scopedAvailableSelectorSet(
	scopedModels: readonly ScopedModelLike[] | undefined,
	registry?: ModelRegistryLike,
	opts?: { local?: boolean },
): Set<string> {
	const selectors = new Set<string>();
	for (const entry of scopedModelEntries(scopedModels)) {
		if (opts?.local && !isLocalSelector(entry.selector)) continue;
		if (isAvailable(entry.selector, registry)) selectors.add(entry.selector);
	}
	return selectors;
}

function parseParameterCount(value: string): number {
	const matches = Array.from(
		value
			.toLowerCase()
			.matchAll(/(^|[^a-z0-9])(\d+(?:\.\d+)?)(b|m)(?=$|[^a-z0-9])/g),
	);
	if (matches.length === 0) return 0;
	return Math.max(
		...matches.map((match) => {
			const amount = Number.parseFloat(match[2]);
			return match[3] === "m" ? amount / 1000 : amount;
		}),
	);
}

function localCuratedScore(selector: string): number {
	const normalized = selector.toLowerCase();
	const exactIndex = DEFAULT_LOCAL_FALLBACK_SELECTORS.findIndex(
		(fallback) => fallback === normalized,
	);
	if (exactIndex >= 0) return 1000 - exactIndex;
	if (normalized.includes("ornith")) return 900;
	if (normalized.includes("qwen2.5-coder")) return 850;
	if (normalized.includes("qwen3-coder")) return 825;
	if (normalized.includes("deepseek-coder")) return 800;
	if (normalized.includes("devstral")) return 775;
	if (normalized.includes("codestral")) return 750;
	return 0;
}

function localOrientationScore(selector: string): number {
	const normalized = selector.toLowerCase();
	let score = 0;
	if (/coder|coding|code|dev|program/.test(normalized)) score += 3;
	if (/instruct|it|reason|review/.test(normalized)) score += 2;
	if (/chat|base/.test(normalized)) score -= 1;
	return score;
}

type LocalCandidateSource = "registry" | "rankings" | "fallback";

type LocalCandidate = {
	selector: string;
	model: ModelRanking;
	source: LocalCandidateSource;
	contextWindow: number;
};

function makeScopedRanking(
	selector: string,
	registryModel?: RegistryModelLike,
	ranking?: ModelRanking,
): ModelRanking {
	const split = splitSelector(selector);
	const fallback: ModelRanking = {
		id: selector,
		name: split?.id ?? selector,
		vendor: split?.provider ?? "custom",
		score: 0,
		confidenceLower: 0,
		confidenceUpper: 0,
		trend: "scoped",
		costInput: null,
		costOutput: null,
		costNote: "scoped",
		axes: {
			correctness: 0.5,
			spec: 0.5,
			codeQuality: 0.5,
			efficiency: 0.5,
			stability: 0.5,
			refusal: 0,
			recovery: 0.5,
		},
		supportsToolCalling: true,
		toolCallReliability: 0.8,
		maxToolsPerCall: 16,
		usesReasoningEffort: false,
	};
	const merged = ranking ? { ...fallback, ...ranking } : fallback;
	return {
		...merged,
		name: registryModel?.name ?? merged.name,
		vendor: split?.provider ?? merged.vendor,
		costInput: registryModel?.cost?.input ?? merged.costInput,
		costOutput: registryModel?.cost?.output ?? merged.costOutput,
		usesReasoningEffort: registryModel?.reasoning ?? merged.usesReasoningEffort,
	};
}

function makeLocalRanking(
	selector: string,
	registryModel?: RegistryModelLike,
	ranking?: ModelRanking,
): ModelRanking {
	const split = splitSelector(selector);
	const name = registryModel?.name ?? ranking?.name ?? split?.id ?? selector;
	const reasoning =
		registryModel?.reasoning ?? ranking?.usesReasoningEffort ?? false;
	const heuristicAxes =
		localCuratedScore(selector) > 0 || localOrientationScore(selector) > 0
			? 0.75
			: 0.5;
	return {
		id: ranking?.id ?? selector,
		name,
		vendor: split?.provider ?? ranking?.vendor ?? "local",
		score: ranking?.score ?? localCuratedScore(selector),
		confidenceLower: ranking?.confidenceLower ?? 0,
		confidenceUpper: ranking?.confidenceUpper ?? 0,
		trend: ranking?.trend ?? "local",
		costInput: registryModel?.cost?.input ?? ranking?.costInput ?? 0,
		costOutput: registryModel?.cost?.output ?? ranking?.costOutput ?? 0,
		costNote: ranking?.costNote ?? "local",
		axes: ranking?.axes ?? {
			correctness: heuristicAxes,
			spec: heuristicAxes,
			codeQuality: heuristicAxes,
			efficiency: 0.5,
			stability: 0.5,
			refusal: 0,
			recovery: 0.5,
		},
		supportsToolCalling: ranking?.supportsToolCalling ?? true,
		toolCallReliability: ranking?.toolCallReliability ?? 0.8,
		maxToolsPerCall: ranking?.maxToolsPerCall ?? 16,
		usesReasoningEffort: reasoning,
	};
}

function localCandidateSortScore(
	candidate: LocalCandidate,
): [number, number, number, number, number] {
	let sourceScore = 0;
	if (candidate.source === "registry") sourceScore = 2;
	else if (candidate.source === "rankings") sourceScore = 1;
	const selectorAndName = `${candidate.selector} ${candidate.model.name}`;
	return [
		sourceScore,
		localCuratedScore(candidate.selector),
		parseParameterCount(selectorAndName),
		localOrientationScore(selectorAndName),
		candidate.contextWindow,
	];
}

function sortLocalCandidates(a: LocalCandidate, b: LocalCandidate): number {
	const aScore = localCandidateSortScore(a);
	const bScore = localCandidateSortScore(b);
	for (let i = 0; i < aScore.length; i++) {
		if (bScore[i] !== aScore[i]) return bScore[i] - aScore[i];
	}
	return a.selector.localeCompare(b.selector);
}

function pickLocalModels(
	table: RankingsTable,
	opts?: {
		registry?: ModelRegistryLike;
		needs?: Need[];
		fallbackSelectors?: readonly string[];
		scopedModels?: readonly ScopedModelLike[];
	},
): ModelMatch[] {
	const bySelector = new Map<string, LocalCandidate>();
	const rankingBySelector = new Map<string, ModelRanking>();

	for (const ranking of table.models) {
		const selector = toPiSelector(ranking);
		if (!isLocalSelector(selector)) continue;
		rankingBySelector.set(selector, ranking);
		bySelector.set(selector, {
			selector,
			model: ranking,
			source: "rankings",
			contextWindow: 0,
		});
	}

	for (const registryModel of registryModels(opts?.registry)) {
		const selector = selectorFromRegistryModel(registryModel);
		if (!selector || !isLocalSelector(selector)) continue;
		bySelector.set(selector, {
			selector,
			model: makeLocalRanking(
				selector,
				registryModel,
				rankingBySelector.get(selector),
			),
			source: "registry",
			contextWindow: registryModel.contextWindow ?? 0,
		});
	}

	for (const selector of opts?.fallbackSelectors ??
		DEFAULT_LOCAL_FALLBACK_SELECTORS) {
		if (!isLocalSelector(selector) || bySelector.has(selector)) continue;
		bySelector.set(selector, {
			selector,
			model: makeLocalRanking(selector),
			source: "fallback",
			contextWindow: 0,
		});
	}

	const needs = opts?.needs ?? [];
	const toMatch = (candidate: LocalCandidate): ModelMatch => {
		const { matchScore, met, partial, unmet } = scoreModel(
			candidate.model,
			needs,
		);
		return {
			selector: candidate.selector,
			model: candidate.model,
			matchScore,
			met,
			partial,
			unmet,
		};
	};

	const scoped = pickScopedLocalModels(bySelector, opts?.scopedModels, toMatch);
	if (scoped.length > 0) return scoped;

	return Array.from(bySelector.values()).sort(sortLocalCandidates).map(toMatch);
}

function pickScopedLocalModels(
	bySelector: ReadonlyMap<string, LocalCandidate>,
	scopedModels: readonly ScopedModelLike[] | undefined,
	toMatch: (candidate: LocalCandidate) => ModelMatch,
): ModelMatch[] {
	return scopedModelEntries(scopedModels).flatMap((entry) => {
		if (!isLocalSelector(entry.selector)) return [];
		const candidate = bySelector.get(entry.selector);
		return candidate ? [toMatch(candidate)] : [];
	});
}

// ── Core: pick + rank models in a single tier ──

export function pickModels(
	table: RankingsTable,
	tier: Tier,
	opts?: {
		registry?: ModelRegistryLike;
		needs?: Need[];
		local?: boolean;
		fallbackSelectors?: readonly string[];
		scopedModels?: readonly ScopedModelLike[];
	},
): ModelMatch[] {
	if (opts?.local) return pickLocalModels(table, opts);

	const ceiling = OUTPUT_COST_CEILING[tier];
	const needs = opts?.needs ?? [];

	const inBudget = table.models.filter((m) => {
		if (m.costOutput === null) return tier === "high";
		return m.costOutput <= ceiling;
	});

	const rankingBySelector = new Map(
		table.models.map((m) => [toPiSelector(m), m] as const),
	);
	const toMatch = (selector: string, model: ModelRanking): ModelMatch => {
		const { matchScore, met, partial, unmet } = scoreModel(model, needs);
		return {
			selector,
			model,
			matchScore,
			met,
			partial,
			unmet,
		};
	};

	const scoped = scopedModelEntries(opts?.scopedModels).flatMap((entry) => {
		if (!isAvailable(entry.selector, opts?.registry)) return [];
		return [
			toMatch(
				entry.selector,
				makeScopedRanking(
					entry.selector,
					entry.model,
					rankingBySelector.get(entry.selector),
				),
			),
		];
	});
	if (scoped.length > 0) return scoped;

	const scored = inBudget.map((m) => toMatch(toPiSelector(m), m));

	scored.sort((a, b) => {
		if (b.matchScore !== a.matchScore) return b.matchScore - a.matchScore;
		if (b.model.score !== a.model.score) return b.model.score - a.model.score;
		const aCost = a.model.costOutput ?? Number.MAX_SAFE_INTEGER;
		const bCost = b.model.costOutput ?? Number.MAX_SAFE_INTEGER;
		return aCost - bCost;
	});

	return scored.filter((entry) => isAvailable(entry.selector, opts?.registry));
}

/**
 * Start at `budget`, escalate up to `ceiling` if nothing meets `minMatch`.
 * If no ceiling, stays in the budget tier.
 */
export function pickModelsAcrossBudget(
	table: RankingsTable,
	budget: Tier,
	opts?: {
		ceiling?: Tier;
		registry?: ModelRegistryLike;
		needs?: Need[];
		minMatch?: number;
		local?: boolean;
		fallbackSelectors?: readonly string[];
		scopedModels?: readonly ScopedModelLike[];
	},
): { tier: Tier; escalated: boolean; models: ModelMatch[] } {
	if (opts?.local) {
		return {
			tier: budget,
			escalated: false,
			models: pickModels(table, budget, opts),
		};
	}

	const tiers = tiersInRange(budget, opts?.ceiling);
	const needs = opts?.needs ?? [];
	const minMatch = opts?.minMatch ?? 0.5;

	for (const tier of tiers) {
		const models = pickModels(table, tier, {
			registry: opts?.registry,
			needs,
			local: opts?.local,
			fallbackSelectors: opts?.fallbackSelectors,
			scopedModels: opts?.scopedModels,
		});
		const scopedSelectors = scopedAvailableSelectorSet(
			opts?.scopedModels,
			opts?.registry,
		);
		if (
			scopedSelectors.size > 0 &&
			models.some((model) => scopedSelectors.has(model.selector))
		) {
			return { tier, escalated: tier !== budget, models };
		}
		const acceptable: ModelMatch[] = [];
		for (const model of models) {
			if (model.matchScore >= minMatch) acceptable.push(model);
		}
		if (acceptable.length > 0) {
			return { tier, escalated: tier !== budget, models: acceptable };
		}
		if (needs.length === 0 && models.length > 0) {
			return { tier, escalated: tier !== budget, models };
		}
	}

	// Nothing acceptable at any allowed tier — return best-effort from budget tier
	const fallback = pickModels(table, budget, {
		registry: opts?.registry,
		needs,
		scopedModels: opts?.scopedModels,
	});
	return { tier: budget, escalated: false, models: fallback };
}

// ── Public API ──

export type SmartRunOptions = {
	/** Preferred budget tier */
	budget: Tier;
	/** Highest tier allowed if budget tier has no match (omit = stay in budget) */
	ceiling?: Tier;
	thinking: string;
	prompt: string;
	tools: string[];
	cwd: string;
	runner: AgentRunner;
	/** What capabilities/strengths the model should have */
	needs?: Need[];
	/** Minimum match quality 0..1 (default 0.5) */
	minMatch?: number;
	timeoutMs?: number;
	signal?: AbortSignal;
	extensionPaths?: string[];
	modelRegistry?: ModelRegistryLike;
	/** Shared tracker used to skip providers that exhausted their token/credit quota */
	providerTokenTracker?: ProviderTokenTracker;
	/** Restrict selection and fallback to local providers (ollama/lmstudio/local) */
	local?: boolean;
	/** Models explicitly scoped by the caller; tried before global ranking. */
	scopedModels?: ScopedModelLike[];
	/** Safety-net selectors tried after all ranked models */
	fallbackSelectors?: string[];
	/** Inject rankings (for testing); undefined = fetch live, null = skip */
	_rankings?: RankingsTable | null;
};

export type SmartRunAttempt = {
	selector: string;
	score: number | null;
	cost: number | null;
	matchScore: number | null;
	status: "success" | "failed" | "skipped";
	provider?: string;
	outOfTokens?: boolean;
	errorMessage?: string;
	durationMs?: number;
	inputTokens?: number;
	outputTokens?: number;
};

export type SmartRunOutput = {
	ok: boolean;
	finalModel: string | null;
	output: string;
	attempts: SmartRunAttempt[];
	/** Which tier was actually used */
	tier: Tier | null;
	/** Whether it escalated beyond the first requested tier */
	escalated: boolean;
	rankings: { fetchedAt: string; candidateCount: number } | null;
	noMatchReason?: string;
};

const DEFAULT_TIMEOUT_MS = 3 * 60_000;

export async function smartRun(opts: SmartRunOptions): Promise<SmartRunOutput> {
	const attempts: SmartRunAttempt[] = [];
	const defaultTimeoutMs = opts.local ? LOCAL_TIMEOUT_MS : DEFAULT_TIMEOUT_MS;
	const timeoutMs = opts.timeoutMs ?? defaultTimeoutMs;
	let table: RankingsTable | null;
	if (opts.local) {
		table = opts._rankings ?? null;
	} else if (opts._rankings !== undefined) {
		table = opts._rankings;
	} else {
		table = await getRankings();
	}

	type Candidate = {
		selector: string;
		score: number | null;
		cost: number | null;
		matchScore: number | null;
	};
	let candidates: Candidate[] = [];
	let tier: Tier | null = null;
	let escalated = false;

	const localFallbackSelectors = opts.local
		? [...DEFAULT_LOCAL_FALLBACK_SELECTORS, ...(opts.fallbackSelectors ?? [])]
		: opts.fallbackSelectors;
	const selectionTable = table ?? { fetchedAt: "local", models: [] };

	if (table || opts.local) {
		const pick = pickModelsAcrossBudget(selectionTable, opts.budget, {
			ceiling: opts.ceiling,
			registry: opts.modelRegistry,
			needs: opts.needs,
			minMatch: opts.minMatch,
			local: opts.local,
			fallbackSelectors: localFallbackSelectors,
			scopedModels: opts.scopedModels,
		});
		tier = pick.tier;
		escalated = pick.escalated;
		candidates = pick.models.map((p) => ({
			selector: p.selector,
			score: p.model.score,
			cost: p.model.costOutput,
			matchScore: p.matchScore,
		}));

		const minMatch = opts.minMatch ?? 0.5;
		const bestMatch = candidates[0]?.matchScore ?? 0;
		if (
			!opts.local &&
			opts.needs &&
			opts.needs.length > 0 &&
			bestMatch < minMatch
		) {
			const allModels = pickModels(selectionTable, "high", {
				needs: opts.needs,
			});
			const bestAvailable = allModels[0];
			const reason = bestAvailable
				? `Best match across all tiers: ${bestAvailable.selector} (match=${(bestAvailable.matchScore * 100).toFixed(0)}%, unmet: ${bestAvailable.unmet.join(", ")})`
				: `No models have: ${opts.needs.join(", ")}`;
			if (!opts.fallbackSelectors?.length) {
				return {
					ok: false,
					finalModel: null,
					output: "",
					attempts: [],
					tier,
					escalated,
					rankings: { fetchedAt: selectionTable.fetchedAt, candidateCount: 0 },
					noMatchReason: reason,
				};
			}
			candidates = [];
		}
	}

	const scopedSelectors = scopedAvailableSelectorSet(
		opts.scopedModels,
		opts.modelRegistry,
		{ local: opts.local },
	);
	const usingScopedModels =
		scopedSelectors.size > 0 &&
		candidates.some((candidate) => scopedSelectors.has(candidate.selector));

	if (localFallbackSelectors && !usingScopedModels) {
		const seen = new Set(candidates.map((c) => c.selector));
		for (const sel of localFallbackSelectors) {
			if (opts.local && !isLocalSelector(sel)) continue;
			if (!seen.has(sel)) {
				candidates.push({
					selector: sel,
					score: null,
					cost: null,
					matchScore: null,
				});
				seen.add(sel);
			}
		}
	}

	if (candidates.length === 0) {
		return {
			ok: false,
			finalModel: null,
			output: "",
			attempts: [],
			tier,
			escalated,
			rankings: null,
		};
	}

	const blockedProviders = new Set<string>();

	for (const candidate of candidates) {
		if (opts.signal?.aborted) break;
		const split = splitSelector(candidate.selector);
		const provider = split?.provider;
		if (
			provider &&
			(blockedProviders.has(provider) ||
				opts.providerTokenTracker?.isOutOfTokens(provider))
		) {
			attempts.push({
				selector: candidate.selector,
				score: candidate.score,
				cost: candidate.cost,
				matchScore: candidate.matchScore,
				status: "skipped",
				provider,
				outOfTokens: true,
				errorMessage: "provider out of tokens",
			});
			continue;
		}

		const result = await opts.runner({
			cwd: opts.cwd,
			prompt: opts.prompt,
			model: candidate.selector,
			thinking: opts.thinking,
			tools: opts.tools,
			timeoutMs,
			signal: opts.signal,
			extensionPaths: opts.extensionPaths,
		});

		const failed =
			result.exitCode !== 0 || result.timedOut || Boolean(result.errorMessage);
		let errorMessage: string | undefined;
		let outOfTokens = false;
		if (failed) {
			errorMessage = result.errorMessage;
			if (!errorMessage && result.timedOut) errorMessage = "timeout";
			if (!errorMessage) errorMessage = `exit ${result.exitCode}`;
			outOfTokens = isOutOfTokensResult(result);
			if (outOfTokens && provider) {
				blockedProviders.add(provider);
				opts.providerTokenTracker?.markOutOfTokens(provider, {
					selector: candidate.selector,
					reason: errorMessage,
				});
			}
		}

		attempts.push({
			selector: candidate.selector,
			score: candidate.score,
			cost: candidate.cost,
			matchScore: candidate.matchScore,
			status: failed ? "failed" : "success",
			provider,
			outOfTokens,
			errorMessage,
			durationMs: result.durationMs,
			inputTokens: result.inputTokens,
			outputTokens: result.outputTokens,
		});

		if (!failed) {
			return {
				ok: true,
				finalModel: candidate.selector,
				output: result.finalText || result.stdout,
				attempts,
				tier,
				escalated,
				rankings: table
					? { fetchedAt: table.fetchedAt, candidateCount: candidates.length }
					: null,
			};
		}
	}

	return {
		ok: false,
		finalModel: null,
		output: "",
		attempts,
		tier,
		escalated,
		rankings: table
			? { fetchedAt: table.fetchedAt, candidateCount: candidates.length }
			: null,
	};
}

export function formatSmartRunSummary(result: SmartRunOutput): string {
	const lines: string[] = [];
	if (result.ok) {
		lines.push(`Model: ${result.finalModel}`);
	} else {
		lines.push("All models failed.");
	}
	if (result.escalated) {
		lines.push(`Escalated to tier: ${result.tier}`);
	}
	if (result.noMatchReason) {
		lines.push(`No match: ${result.noMatchReason}`);
	}
	if (result.rankings) {
		lines.push(
			`Rankings: ${result.rankings.candidateCount} candidates (cached ${result.rankings.fetchedAt})`,
		);
	}
	if (result.attempts.length > 1 || !result.ok) {
		lines.push("Attempts:");
		for (const a of result.attempts) {
			const cost = a.cost !== null ? `$${a.cost}/MTok` : "n/a";
			const match =
				a.matchScore !== null
					? `match=${(a.matchScore * 100).toFixed(0)}%`
					: "";
			const dur =
				a.durationMs !== undefined
					? `${(a.durationMs / 1000).toFixed(1)}s`
					: "";
			let status = a.errorMessage ?? "failed";
			if (a.status === "success") status = "ok";
			lines.push(
				`  ${a.selector} score=${a.score ?? "?"} ${match} cost=${cost} ${dur} → ${status}`,
			);
		}
	}
	return lines.join("\n");
}
