import { createHash } from "node:crypto";
import type {
  DailySnapshot,
  Importance,
  NoteProfile,
  RecallEvent,
  Recommendation,
  RecommendationLane,
  ScoringInput
} from "./types";

export const RECALL_ANCHOR = "<!-- RECALL:ANCHOR -->";
export const RECALL_BEGIN = "<!-- RECALL:BEGIN daily -->";
export const RECALL_END = "<!-- RECALL:END daily -->";
export const SEMANTIC_INPUT_SCHEMA_VERSION = 2;

const DAY_MS = 86_400_000;
const IMPORTANCE_TARGET_DAYS: Record<Exclude<Importance, "D">, number> = {
  S: 90,
  A: 90,
  B: 180,
  C: 360
};

export function normalizeVaultPath(value: string): string {
  return value.replace(/\\/g, "/").replace(/^\/+|\/+$/g, "").replace(/\/{2,}/g, "/");
}

export function isPathExcluded(path: string, excludedFolders: string[]): boolean {
  const normalized = normalizeVaultPath(path);
  return excludedFolders.some((folder) => {
    const candidate = normalizeVaultPath(folder);
    return candidate.length > 0 && (normalized === candidate || normalized.startsWith(`${candidate}/`));
  });
}

export function stripRecallManagedBlock(content: string): string {
  const start = content.indexOf(RECALL_BEGIN);
  if (start < 0) return content.replace(new RegExp(`^${escapeRegExp(RECALL_ANCHOR)}\\s*$`, "gm"), "");
  const end = content.indexOf(RECALL_END, start + RECALL_BEGIN.length);
  if (end < 0) {
    return content
      .replace(RECALL_BEGIN, "")
      .replace(new RegExp(`^${escapeRegExp(RECALL_ANCHOR)}\\s*$`, "gm"), "");
  }
  const after = end + RECALL_END.length;
  return `${content.slice(0, start)}${content.slice(after)}`
    .replace(new RegExp(`^${escapeRegExp(RECALL_ANCHOR)}\\s*$`, "gm"), "")
    .replace(/\n{3,}/g, "\n\n");
}

export function stripFrontmatter(content: string): string {
  const match = content.match(/^---\r?\n[\s\S]*?\r?\n---(?=\r?\n|$)/);
  return match ? content.slice(match[0].length).replace(/^\r?\n/, "") : content;
}

export function extractMeaningfulBody(content: string, maxChars = 1600): string {
  return clipText(extractCompleteMeaningfulBody(content), maxChars);
}

export function extractCompleteMeaningfulBody(content: string): string {
  const cleaned = stripFrontmatter(stripRecallManagedBlock(content))
    .replace(/<%[\s\S]*?%>/g, "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/!\[\[[^\]]+\]\]/g, " ")
    .replace(/!\[[^\]]*\]\([^)]+\)/g, " ");
  const lines = cleaned
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .filter((line) => !/^#{1,6}\s+(?:\d+\s+)?(?:待办|Todo|Summary|Notes)$/i.test(line))
    .filter((line) => !/^- \[ \]\s*$/.test(line))
    .filter((line) => line !== "---")
    .filter((line) => !/^(?:待补充|待总结|TBD|TODO)$/i.test(line));
  return clipText(lines.join("\n"), Number.POSITIVE_INFINITY);
}

export function buildSemanticText(
  profile: Omit<NoteProfile, "contentHash" | "semanticHash" | "semanticText">,
  excerpt = ""
): string {
  const fields = [
    `Title: ${profile.title}`,
    profile.contentRole ? `Content role: ${profile.contentRole}` : "",
    profile.sourceType ? `Source type: ${profile.sourceType}` : "",
    profile.tags.length ? `Tags: ${profile.tags.join(", ")}` : "",
    `Summary: ${profile.summary}`,
    excerpt ? `Excerpt: ${excerpt}` : ""
  ].filter(Boolean);
  return fields.join("\n");
}

export function buildSemanticExcerpt(body: string, temporarySummary: boolean): string {
  const value = body.trim();
  if (!value) return "";
  if (temporarySummary) {
    const remainder = value.slice(Math.min(1000, value.length)).trim();
    return representativeExcerpt(remainder, 1200);
  }
  return representativeExcerpt(value, 1200);
}

export function semanticHash(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

export function buildProfileHashes(semanticText: string, fullMeaningfulBody: string): {
  semanticHash: string;
  contentHash: string;
} {
  return {
    semanticHash: semanticHash(semanticText),
    contentHash: semanticHash([semanticText, semanticHash(fullMeaningfulBody)].join("\n"))
  };
}

function representativeExcerpt(value: string, maxChars: number): string {
  if (value.length <= maxChars) return value;
  const segment = Math.floor(maxChars / 3);
  const middleStart = Math.max(0, Math.floor((value.length - segment) / 2));
  return [
    clipText(value.slice(0, segment), segment),
    clipText(value.slice(middleStart, middleStart + segment), segment),
    clipText(value.slice(-segment), segment)
  ].filter(Boolean).join("\n");
}

export function isUsableIndexSummary(summary: string | undefined, status: string | undefined): boolean {
  const value = String(summary ?? "").trim();
  const normalizedStatus = String(status ?? "").toLowerCase();
  return Boolean(
    value &&
      !/^INDEX_(?:TODO|REVIEW|MISSING)$/i.test(value) &&
      !/^(?:待补充|待总结|TBD|TODO)$/i.test(value) &&
      normalizedStatus !== "todo" &&
      normalizedStatus !== "review" &&
      normalizedStatus !== "missing"
  );
}

export function parseImportance(value: unknown): Importance {
  const match = String(value ?? "").trim().match(/^([SABCD])(?:\b|\s*｜)/i);
  return (match?.[1]?.toUpperCase() as Importance | undefined) ?? "C";
}

export function parseReliableDate(path: string, createdValue?: unknown): string | null {
  const fileName = normalizeVaultPath(path).split("/").pop()?.replace(/\.md$/i, "") ?? "";
  const patterns = [
    /(?:^|\D)(20\d{2})[-.年 ](\d{1,2})[-.月 ](\d{1,2})(?:日|\D|$)/,
    /(?:^|\D)(\d{2})-(\d{2})-(\d{2})(?:\D|$)/
  ];
  for (const pattern of patterns) {
    const match = fileName.match(pattern);
    if (match) {
      const rawYear = Number(match[1]);
      const year = rawYear < 100 ? 2000 + rawYear : rawYear;
      const date = validDate(year, Number(match[2]), Number(match[3]));
      if (date) return localDateKey(date);
    }
  }
  const created = String(createdValue ?? "").trim();
  const match = created.match(/^(20\d{2}|\d{2})[ ./-](\d{1,2})[ ./-](\d{1,2})/);
  if (!match) return null;
  const rawYear = Number(match[1]);
  const date = validDate(rawYear < 100 ? 2000 + rawYear : rawYear, Number(match[2]), Number(match[3]));
  return date ? localDateKey(date) : null;
}

export function localDateKey(date: Date): string {
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
}

export function dailyRelativePath(folder: string, format: string, date: Date): string {
  const values: Record<string, string> = {
    YYYY: String(date.getFullYear()),
    YY: String(date.getFullYear()).slice(-2),
    MM: String(date.getMonth() + 1).padStart(2, "0"),
    DD: String(date.getDate()).padStart(2, "0")
  };
  let rendered = format;
  for (const token of ["YYYY", "YY", "MM", "DD"]) rendered = rendered.replaceAll(token, values[token] ?? token);
  return `${normalizeVaultPath(folder)}/${rendered}.md`;
}

export interface DailyRefreshSchedule {
  dueAt: number;
  dailyGenerationDueAt: number | null;
}

export function coalesceDailyRefreshSchedule(
  pendingDailyGenerationDueAt: number | null,
  now: number,
  delayMs: number,
  generateDaily: boolean
): DailyRefreshSchedule {
  const incomingDueAt = now + delayMs;
  if (generateDaily) {
    return { dueAt: incomingDueAt, dailyGenerationDueAt: incomingDueAt };
  }
  if (pendingDailyGenerationDueAt !== null) {
    return { dueAt: pendingDailyGenerationDueAt, dailyGenerationDueAt: pendingDailyGenerationDueAt };
  }
  return { dueAt: incomingDueAt, dailyGenerationDueAt: null };
}

export function selectRecommendations(input: ScoringInput): Recommendation[] {
  const now = startOfLocalDay(input.date).getTime();
  const todayOrdinal = localDayOrdinal(input.date);
  const today = localDateKey(input.date);
  const eventState = aggregateEvents(input.events, now);
  const recentDCount = input.events
    .filter((event) => event.type === "exposed")
    .slice(-20)
    .filter((event) => event.importance === "D").length;
  const eligible = input.profiles.filter((profile) => {
    if (profile.path === input.currentDailyPath) return false;
    if (todayOrdinal - localDayOrdinal(new Date(reliableProfileTime(profile))) < 14) return false;
    const state = eventState.get(profile.path);
    if (state?.outdated) return false;
    if ((state?.snoozedUntil ?? 0) > now) return false;
    const cooldownAt = Math.max(state?.lastExposed ?? 0, state?.lastOpened ?? 0);
    if (cooldownAt && calendarDaysBetween(now, cooldownAt) < input.exposureCooldownDays) return false;
    if (profile.importance === "D" && recentDCount >= 1) return false;
    return true;
  });
  if (!eligible.length) return [];

  const rng = seededRandom(today);
  const selected: Recommendation[] = [];
  const contextSignals = buildContextSignals(input.events, input.vectors, now);
  const inspiringPaths = input.events
    .filter((event) => event.type === "feedback")
    .slice(-30)
    .filter((event) => event.feedback === "inspiring")
    .map((event) => event.path);

  const laneRankers: Array<[RecommendationLane, () => ScoredCandidate[]]> = [
    ["time-resonance", () => rankTimeResonance(eligible, eventState, input.vectors, inspiringPaths, now, input.date)],
    ["current-relevance", () => rankCurrentRelevance(eligible, eventState, input.vectors, contextSignals, inspiringPaths)],
    ["important-overdue", () => rankImportantOverdue(eligible, eventState, input.vectors, inspiringPaths, now)],
    ["exploration", () => rankExploration(eligible, eventState, input.vectors, inspiringPaths, now, rng, selected)]
  ];

  for (const [lane, rank] of laneRankers) {
    if (selected.length >= input.count) break;
    const candidate = chooseDiverse(rank(), selected, input.vectors, false);
    if (candidate) selected.push(toRecommendation(candidate, lane));
  }

  if (selected.length < input.count) {
    const fallback = rankFallback(eligible, eventState, input.vectors, inspiringPaths, now, rng);
    while (selected.length < input.count) {
      const candidate = chooseDiverse(fallback, selected, input.vectors, selected.length + 1 >= input.count);
      if (!candidate) break;
      selected.push(toRecommendation(candidate, candidate.lane));
    }
  }
  return selected;
}

interface AggregatedEventState {
  lastExposed: number;
  lastOpened: number;
  outdated: boolean;
  snoozedUntil: number;
  irrelevantLanes: Set<RecommendationLane>;
}

interface ContextSignal {
  vector: Float32Array;
  weight: number;
}

interface ScoredCandidate {
  profile: NoteProfile;
  score: number;
  reason: string;
  lane: RecommendationLane;
}

function aggregateEvents(events: RecallEvent[], now: number): Map<string, AggregatedEventState> {
  const states = new Map<string, AggregatedEventState>();
  for (const event of events) {
    const state = states.get(event.path) ?? {
      lastExposed: 0,
      lastOpened: 0,
      outdated: false,
      snoozedUntil: 0,
      irrelevantLanes: new Set<RecommendationLane>()
    };
    const at = Date.parse(event.at);
    if (event.type === "exposed") state.lastExposed = Math.max(state.lastExposed, at);
    if (event.type === "opened") state.lastOpened = Math.max(state.lastOpened, at);
    if (event.type === "feedback") {
      if (event.feedback === "outdated") state.outdated = true;
      if (event.feedback === "restore") state.outdated = false;
      if (event.feedback?.startsWith("snooze-")) {
        const days = event.feedback === "snooze-custom"
          ? Number(event.value)
          : Number(event.feedback.slice("snooze-".length));
        if (Number.isFinite(days)) state.snoozedUntil = Math.max(state.snoozedUntil, at + days * DAY_MS);
      }
      if (event.feedback === "irrelevant" && event.lane) state.irrelevantLanes.add(event.lane);
    }
    states.set(event.path, state);
  }
  for (const state of states.values()) {
    if (state.snoozedUntil < now) state.snoozedUntil = 0;
  }
  return states;
}

function buildContextSignals(events: RecallEvent[], vectors: Map<string, Float32Array>, now: number): ContextSignal[] {
  const signals: ContextSignal[] = [];
  for (const event of events.slice(-300)) {
    if (event.type !== "engaged" && event.type !== "edited") continue;
    const vector = vectors.get(event.path);
    if (!vector) continue;
    const ageDays = Math.max(0, (now - Date.parse(event.at)) / DAY_MS);
    if (ageDays > 30) continue;
    const reliability = event.type === "edited" ? 1 : Math.min(1, Math.max(0.2, Number(event.value ?? 0) / 180));
    const halfLife = event.type === "edited" ? 14 : 7;
    const weight = reliability * Math.pow(0.5, ageDays / halfLife);
    if (weight >= 0.08) signals.push({ vector, weight });
  }
  return signals;
}

function rankTimeResonance(
  profiles: NoteProfile[],
  states: Map<string, AggregatedEventState>,
  vectors: Map<string, Float32Array>,
  inspiringPaths: string[],
  now: number,
  date: Date
): ScoredCandidate[] {
  const todayDay = dayOfYear(date);
  const todayMonth = date.getMonth() + 1;
  const todayDate = date.getDate();
  return profiles.flatMap((profile) => {
    if (!profile.reliableDate) return [];
    const parsed = parseLocalDate(profile.reliableDate);
    if (!parsed || parsed.getTime() >= now) return [];
    const diff = circularDayDifference(todayDay, dayOfYear(parsed), isLeapYear(date.getFullYear()) ? 366 : 365);
    let score = 0;
    let reason = "";
    if (parsed.getMonth() + 1 === todayMonth && parsed.getDate() === todayDate) {
      score = 1;
      reason = `${date.getFullYear() - parsed.getFullYear()} 年前的今天`;
    } else if (diff <= 7) {
      score = 0.82 - diff * 0.025;
      reason = "历史同期的记录";
    } else if (diff <= 14) {
      score = 0.58 - (diff - 7) * 0.02;
      reason = "临近当前日期的历史记录";
    } else {
      return [];
    }
    if (isPersonal(profile)) score += 0.12;
    score += inspirationBoost(profile.path, vectors, inspiringPaths);
    if (states.get(profile.path)?.irrelevantLanes.has("time-resonance")) score -= 0.35;
    return [{ profile, score, reason, lane: "time-resonance" as const }];
  }).sort(descending);
}

function rankCurrentRelevance(
  profiles: NoteProfile[],
  states: Map<string, AggregatedEventState>,
  vectors: Map<string, Float32Array>,
  context: ContextSignal[],
  inspiringPaths: string[]
): ScoredCandidate[] {
  if (!context.length || context.reduce((sum, item) => sum + item.weight, 0) < 0.25) return [];
  return profiles.flatMap((profile) => {
    const vector = vectors.get(profile.path);
    if (!vector) return [];
    let weighted = 0;
    let total = 0;
    for (const signal of context) {
      weighted += cosine(vector, signal.vector) * signal.weight;
      total += signal.weight;
    }
    let score = total ? weighted / total : 0;
    if (score < 0.28) return [];
    score += inspirationBoost(profile.path, vectors, inspiringPaths);
    if (states.get(profile.path)?.irrelevantLanes.has("current-relevance")) score -= 0.35;
    return [{ profile, score, reason: "与近期持续关注的内容相关", lane: "current-relevance" as const }];
  }).sort(descending);
}

function rankImportantOverdue(
  profiles: NoteProfile[],
  states: Map<string, AggregatedEventState>,
  vectors: Map<string, Float32Array>,
  inspiringPaths: string[],
  now: number
): ScoredCandidate[] {
  return profiles.flatMap((profile) => {
    if (profile.importance === "D") return [];
    const target = IMPORTANCE_TARGET_DAYS[profile.importance];
    const state = states.get(profile.path);
    const baseAt = state?.lastOpened || reliableProfileTime(profile);
    const elapsed = Math.max(0, calendarDaysBetween(now, baseAt));
    const urgency = elapsed / target;
    if (urgency < 0.7) return [];
    const importanceBoost = profile.importance === "S" ? 0.22 : profile.importance === "A" ? 0.16 : profile.importance === "B" ? 0.08 : 0;
    let score = Math.min(2, urgency) + importanceBoost + inspirationBoost(profile.path, vectors, inspiringPaths);
    if (state?.irrelevantLanes.has("important-overdue")) score -= 0.35;
    return [{
      profile,
      score,
      reason: `${importanceLabel(profile.importance)}，已接近或超过 ${target} 天回顾周期`,
      lane: "important-overdue" as const
    }];
  }).sort(descending);
}

function rankExploration(
  profiles: NoteProfile[],
  states: Map<string, AggregatedEventState>,
  vectors: Map<string, Float32Array>,
  inspiringPaths: string[],
  now: number,
  rng: () => number,
  selected: Recommendation[]
): ScoredCandidate[] {
  const modeRoll = rng();
  const reference = selected.map((item) => vectors.get(item.path)).find(Boolean);
  return profiles.map((profile) => {
    const state = states.get(profile.path);
    let score: number;
    let reason: string;
    if (modeRoll < 0.5 && reference && vectors.has(profile.path)) {
      const differentDirectory = selected.every((item) => topLevel(item.path) !== profile.topLevel);
      score = cosine(vectors.get(profile.path)!, reference) + (differentDirectory ? 0.2 : 0);
      reason = "跨目录的语义连接";
    } else if (modeRoll < 0.8) {
      const lastSeen = Math.max(state?.lastOpened ?? 0, state?.lastExposed ?? 0, reliableProfileTime(profile));
      score = Math.min(3, Math.max(0, calendarDaysBetween(now, lastSeen)) / 365) + rng() * 0.05;
      reason = "很久没有再次遇见";
    } else {
      score = rng();
      reason = "受控随机探索";
    }
    score += inspirationBoost(profile.path, vectors, inspiringPaths);
    if (state?.irrelevantLanes.has("exploration")) score -= 0.35;
    return { profile, score, reason, lane: "exploration" as const };
  }).sort(descending);
}

function rankFallback(
  profiles: NoteProfile[],
  states: Map<string, AggregatedEventState>,
  vectors: Map<string, Float32Array>,
  inspiringPaths: string[],
  now: number,
  rng: () => number
): ScoredCandidate[] {
  return profiles.map((profile) => {
    const state = states.get(profile.path);
    const unseenAt = Math.max(state?.lastOpened ?? 0, state?.lastExposed ?? 0, reliableProfileTime(profile));
    const unseen = Math.min(1.5, Math.max(0, calendarDaysBetween(now, unseenAt)) / 365);
    const importance = profile.importance === "S" ? 0.35 : profile.importance === "A" ? 0.25 : profile.importance === "B" ? 0.15 : 0.05;
    return {
      profile,
      score: unseen + importance + inspirationBoost(profile.path, vectors, inspiringPaths) + rng() * 0.08,
      reason: "补充一篇长期未见的历史笔记",
      lane: "exploration" as const
    };
  }).sort(descending);
}

function chooseDiverse(
  ranked: ScoredCandidate[],
  selected: Recommendation[],
  vectors: Map<string, Float32Array>,
  relax: boolean
): ScoredCandidate | null {
  const selectedPaths = new Set(selected.map((item) => item.path));
  for (const candidate of ranked) {
    if (selectedPaths.has(candidate.profile.path)) continue;
    if (candidate.profile.importance === "D" && selected.some((item) => item.importance === "D")) continue;
    const sameTop = selected.filter((item) => topLevel(item.path) === candidate.profile.topLevel).length;
    if (!relax && sameTop >= 2) continue;
    const vector = vectors.get(candidate.profile.path);
    if (!relax && vector) {
      const tooSimilar = selected.some((item) => {
        const other = vectors.get(item.path);
        return other ? cosine(vector, other) >= 0.88 : false;
      });
      if (tooSimilar) continue;
    }
    ranked.splice(ranked.indexOf(candidate), 1);
    return candidate;
  }
  return null;
}

function toRecommendation(candidate: ScoredCandidate, lane: RecommendationLane): Recommendation {
  return {
    path: candidate.profile.path,
    title: candidate.profile.title,
    summary: clipText(candidate.profile.summary, 120),
    temporarySummary: candidate.profile.temporarySummary,
    lane,
    reason: candidate.reason,
    importance: candidate.profile.importance,
    score: candidate.score
  };
}

export function renderRecallBlock(snapshot: DailySnapshot, links?: Map<string, string>): string {
  const lines = [RECALL_BEGIN, "## 今日回顾", ""];
  snapshot.items.forEach((item, index) => {
    const link = links?.get(item.path) ?? `[[${item.path.replace(/\.md$/i, "")}|${item.title}]]`;
    lines.push(`${index + 1}. ${link}`);
    lines.push(`   - 摘要${item.temporarySummary ? "（临时画像）" : ""}：${item.summary}`);
    lines.push(`   - 推荐理由：${item.reason}`);
  });
  lines.push("", RECALL_END);
  return lines.join("\n");
}

export function upsertRecallBlock(content: string, block: string, replaceExisting: boolean): string {
  const start = content.indexOf(RECALL_BEGIN);
  if (start >= 0) {
    const end = content.indexOf(RECALL_END, start + RECALL_BEGIN.length);
    if (end < 0) throw new Error("日记中的回顾托管区块缺少结束标记。请先修复标记后再生成。");
    if (!replaceExisting) return content;
    return `${content.slice(0, start)}${block}${content.slice(end + RECALL_END.length)}`;
  }
  const anchor = content.indexOf(RECALL_ANCHOR);
  if (anchor >= 0) {
    const afterAnchor = anchor + RECALL_ANCHOR.length;
    return `${content.slice(0, afterAnchor)}\n\n${block}${content.slice(afterAnchor)}`;
  }
  const trimmed = content.replace(/\s+$/g, "");
  return `${trimmed}\n\n${block}\n`;
}

export function hasRecallBlock(content: string): boolean {
  const start = content.indexOf(RECALL_BEGIN);
  return start >= 0 && content.indexOf(RECALL_END, start + RECALL_BEGIN.length) >= 0;
}

export function dailyWriteDecision(
  snapshot: Pick<DailySnapshot, "written" | "fileCtime" | "awaitingRecreation">,
  blockExists: boolean,
  currentFileCtime: number,
  force: boolean
): "write" | "already-present" | "respect-manual-removal" {
  if (force) return "write";
  if (blockExists) return "already-present";
  const recreated = snapshot.awaitingRecreation || (snapshot.fileCtime !== null && snapshot.fileCtime !== currentFileCtime);
  if (snapshot.written && !recreated) return "respect-manual-removal";
  return "write";
}

export function clipText(text: string, maxChars: number): string {
  const normalized = text.replace(/\s+/g, " ").trim();
  return normalized.length <= maxChars ? normalized : `${normalized.slice(0, Math.max(1, maxChars - 1))}…`;
}

export function formatSemanticSyncProgress(
  completed: number,
  total: number,
  newCount: number,
  changedCount: number
): string {
  const percent = total === 0 ? 100 : Math.floor((completed / total) * 100);
  return `语义索引同步 ${percent}% · ${completed}/${total} · 新增 ${newCount} · 更新 ${changedCount} · 剩余 ${total - completed}`;
}

export function cosine(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length || a.length === 0) return -1;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let index = 0; index < a.length; index += 1) {
    const av = a[index] ?? 0;
    const bv = b[index] ?? 0;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  if (!normA || !normB) return -1;
  return dot / Math.sqrt(normA * normB);
}

function inspirationBoost(path: string, vectors: Map<string, Float32Array>, inspiringPaths: string[]): number {
  const vector = vectors.get(path);
  if (!vector) return 0;
  let best = -1;
  for (const inspiringPath of inspiringPaths) {
    const other = vectors.get(inspiringPath);
    if (other) best = Math.max(best, cosine(vector, other));
  }
  return best >= 0.72 ? Math.min(0.18, (best - 0.72) * 0.5 + 0.06) : 0;
}

function reliableProfileTime(profile: NoteProfile): number {
  if (profile.reliableDate) return parseLocalDate(profile.reliableDate)?.getTime() ?? profile.createdAt;
  return profile.createdAt || profile.modifiedAt;
}

function isPersonal(profile: NoteProfile): boolean {
  return /original|原创/i.test(profile.sourceType) || /personal|journal|reflection|观点|经历|计划/i.test(profile.contentRole);
}

function importanceLabel(importance: Importance): string {
  return ({ S: "核心笔记", A: "重要笔记", B: "有用笔记", C: "一般笔记", D: "归档笔记" } as const)[importance];
}

function descending(a: ScoredCandidate, b: ScoredCandidate): number {
  return b.score - a.score || a.profile.path.localeCompare(b.profile.path, "zh-CN");
}

function topLevel(path: string): string {
  return normalizeVaultPath(path).split("/")[0] ?? "";
}

function validDate(year: number, month: number, day: number): Date | null {
  const date = new Date(year, month - 1, day);
  return date.getFullYear() === year && date.getMonth() === month - 1 && date.getDate() === day ? date : null;
}

function parseLocalDate(value: string): Date | null {
  const match = value.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  return match ? validDate(Number(match[1]), Number(match[2]), Number(match[3])) : null;
}

function startOfLocalDay(date: Date): Date {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate());
}

function dayOfYear(date: Date): number {
  const start = Date.UTC(date.getFullYear(), 0, 1);
  const current = Date.UTC(date.getFullYear(), date.getMonth(), date.getDate());
  return Math.floor((current - start) / DAY_MS) + 1;
}

function localDayOrdinal(date: Date): number {
  return Math.floor(Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / DAY_MS);
}

function calendarDaysBetween(later: number, earlier: number): number {
  return localDayOrdinal(new Date(later)) - localDayOrdinal(new Date(earlier));
}

function circularDayDifference(a: number, b: number, days: number): number {
  const diff = Math.abs(a - b);
  return Math.min(diff, days - diff);
}

function isLeapYear(year: number): boolean {
  return year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
}

function seededRandom(seed: string): () => number {
  let state = 2166136261;
  for (let index = 0; index < seed.length; index += 1) {
    state ^= seed.charCodeAt(index);
    state = Math.imul(state, 16777619);
  }
  return () => {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
