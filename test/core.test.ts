import assert from "node:assert/strict";
import test from "node:test";
import {
  buildSemanticExcerpt,
  buildProfileHashes,
  buildSemanticText,
  coalesceDailyRefreshSchedule,
  dailyRelativePath,
  dailyWriteDecision,
  extractCompleteMeaningfulBody,
  extractMeaningfulBody,
  formatSemanticSyncProgress,
  hasRecallBlock,
  RECALL_ANCHOR,
  RECALL_BEGIN,
  RECALL_END,
  renderRecallBlock,
  selectRecommendations,
  stripRecallManagedBlock,
  upsertRecallBlock
} from "../src/core";
import type { DailySnapshot, NoteProfile, RecallEvent } from "../src/types";

function profile(index: number, overrides: Partial<NoteProfile> = {}): NoteProfile {
  const path = `Topics/旧笔记-${index}.md`;
  return {
    path,
    title: `旧笔记 ${index}`,
    summary: `这是第 ${index} 篇历史笔记的摘要。`,
    summaryStatus: "done",
    temporarySummary: false,
    importance: index % 4 === 0 ? "A" : "B",
    contentRole: "reflection",
    sourceType: "original",
    tags: ["测试"],
    topLevel: index % 2 ? "Topics" : "Projects",
    reliableDate: `202${index % 5}-01-${String((index % 20) + 1).padStart(2, "0")}`,
    createdAt: new Date(2020, 0, index + 1).getTime(),
    modifiedAt: new Date(2024, 0, index + 1).getTime(),
    contentHash: `content-${index}`,
    semanticHash: `hash-${index}`,
    semanticText: `semantic ${index}`,
    meaningful: true,
    ...overrides
  };
}

test("semantic input v2 excludes scoring-only fields and avoids temporary-summary duplication", () => {
  const note = profile(1, {
    path: "Topics/路径噪声.md",
    importance: "S",
    summary: "临时摘要"
  });
  const body = `${"开".repeat(1000)}${"中".repeat(300)}${"尾".repeat(200)}`;
  const excerpt = buildSemanticExcerpt(body, true);
  const text = buildSemanticText(note, excerpt);
  assert.doesNotMatch(text, /Path:/);
  assert.doesNotMatch(text, /Importance:/);
  assert.match(text, /Title: 旧笔记 1/);
  assert.match(text, /Summary: 临时摘要/);
  assert.equal(excerpt, `${"中".repeat(300)}${"尾".repeat(200)}`);
  assert.doesNotMatch(excerpt, /开/);
});

test("semantic excerpt samples the beginning, middle and end of long indexed notes", () => {
  const excerpt = buildSemanticExcerpt(
    `${"A".repeat(800)}${"B".repeat(800)}${"C".repeat(800)}`,
    false
  );
  assert.equal(excerpt.length, 1202);
  assert.match(excerpt, /^A{400}\nB{400}\nC{400}$/);
});

test("semantic hash tracks model input while content hash tracks complete body edits", () => {
  const before = buildProfileHashes("same model input", "完整正文版本一");
  const after = buildProfileHashes("same model input", "完整正文版本二");
  assert.equal(before.semanticHash, after.semanticHash);
  assert.notEqual(before.contentHash, after.contentHash);
});

test("content hash includes meaningful text beyond one million characters", () => {
  const prefix = "长".repeat(1_000_100);
  const before = buildProfileHashes("same model input", extractCompleteMeaningfulBody(`${prefix}甲`));
  const after = buildProfileHashes("same model input", extractCompleteMeaningfulBody(`${prefix}乙`));
  assert.equal(before.semanticHash, after.semanticHash);
  assert.notEqual(before.contentHash, after.contentHash);
});

test("semantic sync progress reports completion ratio and incremental queue composition", () => {
  assert.equal(
    formatSemanticSyncProgress(2, 5, 3, 2),
    "语义索引同步 40% · 2/5 · 新增 3 · 更新 2 · 剩余 3"
  );
  assert.equal(
    formatSemanticSyncProgress(0, 0, 0, 0),
    "语义索引同步 100% · 0/0 · 新增 0 · 更新 0 · 剩余 0"
  );
});

function snapshot(): DailySnapshot {
  return {
    date: "2026-08-11",
    generatedAt: "2026-08-11T00:00:00.000Z",
    items: [{
      path: "Topics/旧笔记.md",
      title: "旧笔记",
      summary: "一段摘要",
      temporarySummary: false,
      lane: "exploration",
      reason: "很久没有再次遇见",
      importance: "B",
      score: 1
    }],
    written: false,
    filePath: "Diary/2026/08/26-08-11.md",
    fileCtime: null,
    awaitingRecreation: false
  };
}

test("managed recall block is completely ignored by meaningful-content detection", () => {
  const content = `---\ntags: [日记]\n---\n\n## 待办\n- [ ] \n\n${RECALL_ANCHOR}\n\n${RECALL_BEGIN}\n## 今日回顾\n1. [[旧笔记]]\n${RECALL_END}\n`;
  const stripped = stripRecallManagedBlock(content);
  assert.equal(stripped.includes("今日回顾"), false);
  assert.equal(extractMeaningfulBody(content), "");
});

test("an incomplete managed block never hides following user content", () => {
  const content = `${RECALL_ANCHOR}\n${RECALL_BEGIN}\n## 用户后来写下的结论\n必须保留`;
  const stripped = stripRecallManagedBlock(content);
  assert.doesNotMatch(stripped, /RECALL:(?:ANCHOR|BEGIN)/);
  assert.match(stripped, /用户后来写下的结论/);
  assert.match(extractMeaningfulBody(content), /必须保留/);
  assert.equal(hasRecallBlock(`${RECALL_END}\n${RECALL_BEGIN}\n正文`), false);
});

test("recall block is inserted at the anchor and then replaced in place", () => {
  const first = upsertRecallBlock(`正文\n\n${RECALL_ANCHOR}\n\n---\n`, renderRecallBlock(snapshot()), false);
  assert.equal(hasRecallBlock(first), true);
  assert.ok(first.indexOf(RECALL_ANCHOR) < first.indexOf(RECALL_BEGIN));
  const replacement = renderRecallBlock({ ...snapshot(), items: [{ ...snapshot().items[0]!, title: "替换后的笔记" }] });
  const second = upsertRecallBlock(first, replacement, true);
  assert.match(second, /替换后的笔记/);
  assert.equal((second.match(new RegExp(RECALL_BEGIN, "g")) ?? []).length, 1);
});

test("daily recreation restores the block but manual removal is respected", () => {
  assert.equal(dailyWriteDecision({ written: true, fileCtime: 100, awaitingRecreation: false }, false, 100, false), "respect-manual-removal");
  assert.equal(dailyWriteDecision({ written: true, fileCtime: 100, awaitingRecreation: false }, false, 200, false), "write");
  assert.equal(dailyWriteDecision({ written: true, fileCtime: 100, awaitingRecreation: true }, false, 100, false), "write");
  assert.equal(dailyWriteDecision({ written: true, fileCtime: 100, awaitingRecreation: false }, true, 100, false), "already-present");
});

test("recreated daily note keeps its restoration deadline through later template modifications", () => {
  const afterDelete = coalesceDailyRefreshSchedule(null, 0, 1000, true);
  const afterCreate = coalesceDailyRefreshSchedule(afterDelete.dailyGenerationDueAt, 500, 2500, true);
  const afterTemplateModify = coalesceDailyRefreshSchedule(afterCreate.dailyGenerationDueAt, 800, 90_000, false);
  assert.equal(afterCreate.dueAt, 3000);
  assert.equal(afterTemplateModify.dueAt, 3000);
  assert.equal(afterTemplateModify.dailyGenerationDueAt, 3000);
  assert.equal(
    dailyWriteDecision({ written: true, fileCtime: null, awaitingRecreation: true }, false, 200, false),
    "write"
  );
});

test("ordinary refreshes keep their own debounce when no daily recovery is pending", () => {
  const schedule = coalesceDailyRefreshSchedule(null, 800, 90_000, false);
  assert.equal(schedule.dueAt, 90_800);
  assert.equal(schedule.dailyGenerationDueAt, null);
});

test("daily path follows the configured nested format", () => {
  assert.equal(dailyRelativePath("Diary", "YYYY/MM/YY-MM-DD", new Date(2026, 7, 11)), "Diary/2026/08/26-08-11.md");
});

test("deterministic non-semantic selection returns four diverse historical notes", () => {
  const profiles = Array.from({ length: 12 }, (_, index) => profile(index));
  const input = {
    profiles,
    vectors: new Map<string, Float32Array>(),
    events: [] as RecallEvent[],
    date: new Date(2026, 7, 11),
    count: 4,
    exposureCooldownDays: 14,
    currentDailyPath: "Diary/2026/08/26-08-11.md"
  };
  const first = selectRecommendations(input);
  const second = selectRecommendations(input);
  assert.equal(first.length, 4);
  assert.deepEqual(first.map((item) => item.path), second.map((item) => item.path));
  assert.equal(new Set(first.map((item) => item.path)).size, 4);
});

test("recent exposure excludes a note without blocking the rest of the daily set", () => {
  const profiles = Array.from({ length: 12 }, (_, index) => profile(index));
  const initial = selectRecommendations({
    profiles,
    vectors: new Map(),
    events: [],
    date: new Date(2026, 7, 11),
    count: 4,
    exposureCooldownDays: 14,
    currentDailyPath: ""
  });
  const events: RecallEvent[] = [{
    id: "event-1",
    type: "exposed",
    at: new Date(2026, 7, 10).toISOString(),
    path: initial[0]!.path,
    importance: initial[0]!.importance
  }];
  const next = selectRecommendations({
    profiles,
    vectors: new Map(),
    events,
    date: new Date(2026, 7, 11),
    count: 4,
    exposureCooldownDays: 14,
    currentDailyPath: ""
  });
  assert.equal(next.length, 4);
  assert.equal(next.some((item) => item.path === initial[0]!.path), false);
});

test("eligibility and cooldown use local calendar days across daylight-saving changes", () => {
  const previousTimezone = process.env.TZ;
  process.env.TZ = "America/New_York";
  try {
    const candidate = profile(1, { reliableDate: "2026-03-08", importance: "A" });
    const selected = selectRecommendations({
      profiles: [candidate],
      vectors: new Map(),
      events: [],
      date: new Date(2026, 2, 22),
      count: 1,
      exposureCooldownDays: 14,
      currentDailyPath: ""
    });
    assert.deepEqual(selected.map((item) => item.path), [candidate.path]);

    const afterCooldown = selectRecommendations({
      profiles: [{ ...candidate, reliableDate: "2020-03-22" }],
      vectors: new Map(),
      events: [{
        id: "dst-exposure",
        type: "exposed",
        at: new Date(2026, 2, 8).toISOString(),
        path: candidate.path,
        importance: candidate.importance
      }],
      date: new Date(2026, 2, 22),
      count: 1,
      exposureCooldownDays: 14,
      currentDailyPath: ""
    });
    assert.deepEqual(afterCooldown.map((item) => item.path), [candidate.path]);
  } finally {
    if (previousTimezone === undefined) delete process.env.TZ;
    else process.env.TZ = previousTimezone;
  }
});

test("inspiration boost considers inspiring feedback only within the latest thirty feedback events", () => {
  const competitor = profile(1, {
    path: "a/competitor.md",
    reliableDate: "2020-08-11",
    importance: "A"
  });
  const boosted = profile(2, {
    path: "z/boosted.md",
    reliableDate: "2020-08-11",
    importance: "A"
  });
  const inspiringPath = "archive/old-inspiration.md";
  const events: RecallEvent[] = [{
    id: "old-inspiring",
    type: "feedback",
    at: "2025-01-01T00:00:00.000Z",
    path: inspiringPath,
    feedback: "inspiring"
  }, ...Array.from({ length: 30 }, (_, index) => ({
    id: `recent-skip-${index}`,
    type: "feedback" as const,
    at: new Date(Date.UTC(2026, 6, index + 1)).toISOString(),
    path: `recent/${index}.md`,
    feedback: "skip" as const
  }))];
  const vectors = new Map<string, Float32Array>([
    [competitor.path, Float32Array.from([0, 1, 0])],
    [boosted.path, Float32Array.from([1, 0, 0])],
    [inspiringPath, Float32Array.from([1, 0, 0])]
  ]);
  const selected = selectRecommendations({
    profiles: [boosted, competitor],
    vectors,
    events,
    date: new Date(2026, 7, 11),
    count: 1,
    exposureCooldownDays: 14,
    currentDailyPath: ""
  });
  assert.deepEqual(selected.map((item) => item.path), [competitor.path]);
});

test("D notes stay within the rolling exploration cap", () => {
  const profiles = Array.from({ length: 16 }, (_, index) => profile(index, { importance: index < 8 ? "D" : "B" }));
  const recommendations = selectRecommendations({
    profiles,
    vectors: new Map(),
    events: [],
    date: new Date(2026, 7, 11),
    count: 4,
    exposureCooldownDays: 14,
    currentDailyPath: ""
  });
  assert.ok(recommendations.filter((item) => item.importance === "D").length <= 1);
  const events: RecallEvent[] = Array.from({ length: 20 }, (_, index) => ({
    id: `exposure-${index}`,
    type: "exposed" as const,
    at: new Date(2026, 6, index + 1).toISOString(),
    path: `old-${index}.md`,
    importance: index === 19 ? "D" as const : "B" as const
  }));
  const capped = selectRecommendations({
    profiles,
    vectors: new Map(),
    events,
    date: new Date(2026, 7, 11),
    count: 4,
    exposureCooldownDays: 14,
    currentDailyPath: ""
  });
  assert.equal(capped.some((item) => item.importance === "D"), false);
});

test("recommendation selection remains unique and bounded with five thousand candidates", () => {
  const recommendations = selectRecommendations({
    profiles: Array.from({ length: 5_000 }, (_, index) => profile(index)),
    vectors: new Map(),
    events: [],
    date: new Date(2026, 7, 11),
    count: 4,
    exposureCooldownDays: 14,
    currentDailyPath: ""
  });
  assert.equal(recommendations.length, 4);
  assert.equal(new Set(recommendations.map((item) => item.path)).size, 4);
});
