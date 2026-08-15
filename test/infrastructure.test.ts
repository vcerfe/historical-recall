import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { collectSections, createCodexTaskPackage } from "../src/codex-export";
import { DashScopeEmbeddingProvider, EmbeddingApiError } from "../src/embedding-provider";
import {
  DailyLedgerStore,
  deleteVectorIndex,
  EventStore,
  fingerprintKey,
  listVectorIndexes,
  pruneOrphanVectors,
  vectorFileName,
  VectorStore
} from "../src/storage";
import { SemanticSidecar } from "../src/sidecar";
import type { NoteProfile, VectorFingerprint } from "../src/types";

const fingerprint: VectorFingerprint = {
  provider: "dashscope-api",
  modelId: "qwen3.7-text-embedding",
  dimension: 3,
  endpoint: "https://example.invalid/compatible-mode/v1",
  inputSchemaVersion: 2,
  maxTokens: null,
  modelRevision: "api-managed",
  textType: "document",
  normalization: "l2-v1"
};

function profile(): NoteProfile {
  return {
    path: "Topics/旧观点.md",
    title: "旧观点",
    summary: "关于长期学习的一条判断。",
    summaryStatus: "done",
    temporarySummary: false,
    importance: "A",
    contentRole: "reflection",
    sourceType: "original",
    tags: ["学习"],
    topLevel: "Topics",
    reliableDate: "2024-01-01",
    createdAt: 1,
    modifiedAt: 2,
    contentHash: "content-hash",
    semanticHash: "semantic-hash",
    semanticText: "旧观点 长期学习",
    meaningful: true
  };
}

function identities(...profiles: NoteProfile[]): Array<Pick<NoteProfile, "path" | "semanticHash">> {
  return profiles.map(({ path, semanticHash }) => ({ path, semanticHash }));
}

function vectorManifestPath(runtimeDirectory: string): string {
  return path.join(runtimeDirectory, "vector-indexes", fingerprintKey(fingerprint), "manifest.json");
}

test("vector fingerprints isolate providers and persist each completed API batch", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-vector-"));
  try {
    const store = new VectorStore(directory, fingerprint);
    store.load();
    const note = profile();
    const profiles = new Map([[note.path, note]]);
    assert.equal(store.reconcile([note]).pending.length, 1);
    assert.equal(store.applyVectors([{ path: note.path, semanticHash: note.semanticHash, vector: [3, 4, 0] }], identities(note), profiles), 1);
    assert.equal(store.reconcile([note]).pending.length, 0);
    const vector = store.loadVectors([note]).get(note.path)!;
    assert.ok(Math.abs(vector[0]! - 0.6) < 1e-6);
    assert.ok(Math.abs(vector[1]! - 0.8) < 1e-6);

    const other = { ...fingerprint, modelId: "future-embedding-model" };
    assert.notEqual(fingerprintKey(fingerprint), fingerprintKey(other));
    assert.notEqual(fingerprintKey(fingerprint), fingerprintKey({ ...fingerprint, maxTokens: 2048 }));
    assert.notEqual(fingerprintKey(fingerprint), fingerprintKey({ ...fingerprint, modelRevision: "revision-2" }));
    const otherStore = new VectorStore(directory, other);
    otherStore.load();
    assert.equal(otherStore.reconcile([note]).pending.length, 1);
    assert.throws(
      () => otherStore.applyVectors(
        [{ path: note.path, semanticHash: note.semanticHash, vector: [1, 0, 0] }],
        identities(note),
        profiles,
        fingerprintKey(fingerprint)
      ),
      /拒绝跨模型指纹写入/
    );
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("vector reconciliation queues only new or semantically changed notes and reuses renames", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-incremental-"));
  try {
    const store = new VectorStore(directory, fingerprint);
    store.load();
    const original = profile();
    const profiles = new Map([[original.path, original]]);
    store.applyVectors([{ path: original.path, semanticHash: original.semanticHash, vector: [1, 0, 0] }], identities(original), profiles);

    const unchangedBodyEdit = { ...original, contentHash: "complete-body-changed", modifiedAt: 3 };
    assert.deepEqual(store.reconcile([unchangedBodyEdit]).pending, []);

    const semanticEdit = {
      ...unchangedBodyEdit,
      semanticHash: "semantic-hash-v2",
      semanticText: "旧观点 长期学习 新判断"
    };
    const firstEditCheck = store.reconcile([semanticEdit]);
    assert.deepEqual(firstEditCheck.pending.map((note) => note.path), [semanticEdit.path]);
    assert.equal(firstEditCheck.newCount, 0);
    assert.equal(firstEditCheck.changedCount, 1);
    const repeatedEditCheck = store.reconcile([semanticEdit]);
    assert.equal(repeatedEditCheck.newCount, 0);
    assert.equal(repeatedEditCheck.changedCount, 1);

    const added = { ...profile(), path: "Topics/新增笔记.md", semanticHash: "new-hash" };
    const withAdded = store.reconcile([semanticEdit, added]);
    assert.deepEqual(withAdded.pending.map((note) => note.path).sort(), [added.path, semanticEdit.path].sort());
    assert.equal(withAdded.newCount, 1);
    assert.equal(withAdded.changedCount, 1);

    const renamed = { ...original, path: "Topics/重命名观点.md" };
    const renameStore = new VectorStore(path.join(directory, "rename"), fingerprint);
    renameStore.load();
    renameStore.applyVectors(
      [{ path: original.path, semanticHash: original.semanticHash, vector: [0, 1, 0] }],
      identities(original),
      profiles
    );
    const renameResult = renameStore.reconcile([renamed]);
    assert.equal(renameResult.pending.length, 0);
    assert.equal(renameResult.reused, 1);
    assert.deepEqual([...renameStore.loadVectors([renamed]).keys()], [renamed.path]);
    assert.equal(fs.readdirSync(renameStore.storeDirectory).filter((file) => file.endsWith(".f32")).length, 1);
    const deleteResult = renameStore.reconcile([]);
    assert.equal(deleteResult.removed, 1);
    assert.equal(fs.readdirSync(renameStore.storeDirectory).filter((file) => file.endsWith(".f32")).length, 0);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("vector storage inventory prunes only orphans and deletes only inactive indexes", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-storage-"));
  try {
    const note = profile();
    const profiles = new Map([[note.path, note]]);
    const activeStore = new VectorStore(directory, fingerprint);
    activeStore.load();
    activeStore.applyVectors([{ path: note.path, semanticHash: note.semanticHash, vector: [1, 0, 0] }], identities(note), profiles);
    fs.writeFileSync(path.join(activeStore.storeDirectory, "orphan.f32"), Buffer.alloc(12));

    const inactiveFingerprint = { ...fingerprint, modelId: "inactive-model" };
    const inactiveStore = new VectorStore(directory, inactiveFingerprint);
    inactiveStore.load();
    const before = listVectorIndexes(directory, fingerprintKey(fingerprint));
    assert.equal(before.length, 2);
    assert.equal(before.find((item) => item.active)?.orphanFiles, 1);
    assert.equal(pruneOrphanVectors(directory, fingerprintKey(fingerprint)), 1);
    assert.equal(activeStore.reconcile([note]).pending.length, 0);
    assert.throws(
      () => deleteVectorIndex(directory, fingerprintKey(fingerprint), fingerprintKey(fingerprint)),
      /不能删除当前/
    );
    deleteVectorIndex(directory, fingerprintKey(inactiveFingerprint), fingerprintKey(fingerprint));
    assert.equal(listVectorIndexes(directory, fingerprintKey(fingerprint)).length, 1);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("vector manifest repair rejects traversal paths without deleting runtime files", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-traversal-"));
  try {
    const note = profile();
    const profiles = new Map([[note.path, note]]);
    const store = new VectorStore(directory, fingerprint);
    store.load();
    store.applyVectors([{ path: note.path, semanticHash: note.semanticHash, vector: [1, 0, 0] }], identities(note), profiles);
    const sentinel = path.join(directory, "events.jsonl");
    fs.writeFileSync(sentinel, "sentinel\n", "utf8");
    const manifestPath = vectorManifestPath(directory);
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as {
      entries: Record<string, { file: string }>;
    };
    manifest.entries[note.path]!.file = "../../../events.jsonl";
    fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");

    const repaired = new VectorStore(directory, fingerprint);
    repaired.load();
    assert.equal(repaired.count, 0);
    assert.equal(repaired.reconcile([]).removed, 0);
    assert.equal(fs.readFileSync(sentinel, "utf8"), "sentinel\n");
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("invalid local vector files are skipped and queued for regeneration", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-invalid-vector-"));
  try {
    const note = profile();
    const profiles = new Map([[note.path, note]]);
    const store = new VectorStore(directory, fingerprint);
    store.load();
    store.applyVectors([{ path: note.path, semanticHash: note.semanticHash, vector: [1, 0, 0] }], identities(note), profiles);
    fs.writeFileSync(path.join(store.storeDirectory, vectorFileName(note.path)), Buffer.from(Float32Array.from([1, Number.NaN, 0]).buffer));

    const reloaded = new VectorStore(directory, fingerprint);
    reloaded.load();
    assert.equal(reloaded.loadVectors([note]).size, 0);
    assert.deepEqual(reloaded.reconcile([note]).pending.map((item) => item.path), [note.path]);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("local sidecar batches validate identity and vectors before manifest commit", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-local-batch-"));
  try {
    const first = profile();
    const second = { ...profile(), path: "Topics/第二篇.md", semanticHash: "semantic-hash-2" };
    const profiles = new Map([[first.path, first], [second.path, second]]);
    const store = new VectorStore(directory, fingerprint);
    store.load();

    assert.throws(
      () => store.applyResults([
        { path: first.path, semanticHash: first.semanticHash, file: vectorFileName(first.path), dimension: 3 },
        { path: first.path, semanticHash: first.semanticHash, file: vectorFileName(first.path), dimension: 3 }
      ], identities(first, second), profiles),
      /重复路径|顺序或语义哈希/
    );

    fs.writeFileSync(path.join(store.storeDirectory, vectorFileName(first.path)), Buffer.from(Float32Array.from([1, 0, 0]).buffer));
    fs.writeFileSync(path.join(store.storeDirectory, vectorFileName(second.path)), Buffer.from(Float32Array.from([1, Number.NaN, 0]).buffer));
    assert.throws(
      () => store.applyResults([
        { path: first.path, semanticHash: first.semanticHash, file: vectorFileName(first.path), dimension: 3 },
        { path: second.path, semanticHash: second.semanticHash, file: vectorFileName(second.path), dimension: 3 }
      ], identities(first, second), profiles),
      /未写出有效有限向量/
    );
    assert.equal(store.count, 0);
    assert.equal(store.reconcile([first, second]).pending.length, 2);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("API vector batches do not write any result when later validation fails", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-api-batch-"));
  try {
    const first = profile();
    const second = { ...profile(), path: "Topics/第二篇.md", semanticHash: "semantic-hash-2" };
    const profiles = new Map([[first.path, first], [second.path, second]]);
    const store = new VectorStore(directory, fingerprint);
    store.load();
    assert.throws(
      () => store.applyVectors([
        { path: first.path, semanticHash: first.semanticHash, vector: [1, 0, 0] },
        { path: second.path, semanticHash: second.semanticHash, vector: [1, Number.NaN, 0] }
      ], identities(first, second), profiles),
      /非有限数值/
    );
    assert.equal(store.count, 0);
    assert.deepEqual(fs.readdirSync(store.storeDirectory).filter((file) => file.endsWith(".f32")), []);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("event and daily-ledger stores reject structurally invalid persisted state", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-state-"));
  try {
    fs.writeFileSync(
      path.join(directory, "events.jsonl"),
      '{"id":"bad","type":"feedback","at":"2026-08-11T00:00:00.000Z","path":"a.md","feedback":42}\n',
      "utf8"
    );
    assert.throws(() => new EventStore(directory).load(), /第 1 行损坏/);
    fs.writeFileSync(path.join(directory, "daily-ledger.json"), '{"version":1,"days":[]}\n', "utf8");
    assert.throws(() => new DailyLedgerStore(directory).load(), /账本格式无效/);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("Codex package contains task, context, manifest and exact section lines", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-codex-"));
  try {
    const content = "# 第一节\n正文\n\n## 第二节\n证据\n";
    assert.deepEqual(collectSections(content), [
      { heading: "第一节", startLine: 1, endLine: 3 },
      { heading: "第二节", startLine: 4, endLine: 6 }
    ]);
    const result = createCodexTaskPackage({
      vaultRoot: "ExampleVault",
      exportRoot: directory,
      templateId: "viewpoint-change",
      objective: "比较观点变化",
      excludedFolders: ["Excluded"],
      sources: [{ profile: profile(), content }],
      now: new Date("2026-08-11T12:00:00.000Z")
    });
    assert.equal(fs.existsSync(result.taskPath), true);
    assert.equal(fs.existsSync(result.contextPath), true);
    assert.equal(fs.existsSync(result.manifestPath), true);
    assert.match(fs.readFileSync(result.taskPath, "utf8"), /只进行分析，不修改、移动或删除原始笔记/);
    assert.match(result.concisePrompt, /manifest\.json/);
    assert.match(result.fullContext, /## FILE: Topics\/旧观点\.md/);
    assert.match(result.fullContext, /第二节/);
    const manifest = JSON.parse(fs.readFileSync(result.manifestPath, "utf8")) as { notes: Array<{ sections: unknown[] }> };
    assert.equal(manifest.notes[0]!.sections.length, 2);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("Codex exports created in the same timestamp receive distinct directories", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-codex-collision-"));
  try {
    const options = {
      vaultRoot: "ExampleVault",
      exportRoot: directory,
      templateId: "viewpoint-change" as const,
      excludedFolders: [] as string[],
      sources: [{ profile: profile(), content: "# 正文\n证据" }],
      now: new Date("2026-08-11T12:00:00.000Z")
    };
    const first = createCodexTaskPackage({ ...options, objective: "第一个目标" });
    const second = createCodexTaskPackage({ ...options, objective: "第二个目标" });
    assert.notEqual(first.directory, second.directory);
    assert.match(fs.readFileSync(first.taskPath, "utf8"), /第一个目标/);
    assert.match(fs.readFileSync(second.taskPath, "utf8"), /第二个目标/);
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("DashScope provider sends one bounded batch and restores API response order", async () => {
  let requestBody: Record<string, unknown> | null = null;
  const provider = new DashScopeEmbeddingProvider({
    baseUrl: "https://workspace.example/compatible-mode/v1/",
    modelId: "qwen3.7-text-embedding",
    dimension: 3,
    batchSize: 20,
    timeoutMs: 1000,
    apiKey: "test-secret",
    requester: async (request) => {
      requestBody = JSON.parse(String(request.body)) as Record<string, unknown>;
      assert.equal(request.url, "https://workspace.example/compatible-mode/v1/embeddings");
      assert.equal(request.headers?.Authorization, "Bearer test-secret");
      return {
        status: 200,
        json: {
          data: [
            { index: 1, embedding: [0, 1, 0] },
            { index: 0, embedding: [1, 0, 0] }
          ]
        }
      };
    }
  });
  const results = await provider.encode([
    { path: "a.md", semanticHash: "a", text: "A" },
    { path: "b.md", semanticHash: "b", text: "B" }
  ]);
  assert.ok(requestBody);
  const parsedBody = requestBody as Record<string, unknown>;
  assert.equal(parsedBody.model, "qwen3.7-text-embedding");
  assert.equal(parsedBody.dimensions, 3);
  assert.deepEqual(results.map((result) => result.vector), [[1, 0, 0], [0, 1, 0]]);
});

test("DashScope provider classifies quota and other actionable API failures", async () => {
  const cases: Array<{
    status: number;
    body: unknown;
    kind: EmbeddingApiError["kind"];
    message: RegExp;
  }> = [
    {
      status: 400,
      body: { code: "Arrearage", message: "Account balance is insufficient", request_id: "req-quota" },
      kind: "quota-exhausted",
      message: /额度或余额已耗尽.*requestId=req-quota/
    },
    {
      status: 429,
      body: { error: { code: "Throttling.RateQuota", message: "Too many requests" } },
      kind: "rate-limited",
      message: /请求频率受限/
    },
    {
      status: 429,
      body: { error: { code: "Throttling.AllocationQuota", message: "Allocated quota exceeded" } },
      kind: "rate-limited",
      message: /请求频率受限/
    },
    {
      status: 403,
      body: { error: { code: "AllocationQuota.FreeTierOnly", message: "The free tier of the model has been exhausted" } },
      kind: "quota-exhausted",
      message: /额度或余额已耗尽/
    },
    { status: 401, body: { message: "Invalid API key" }, kind: "authentication", message: /密钥无效或已过期/ },
    { status: 403, body: { message: "Forbidden" }, kind: "permission", message: /无权访问/ },
    { status: 404, body: { message: "Model not found" }, kind: "configuration", message: /配置或请求参数无效/ },
    { status: 503, body: null, kind: "server", message: /服务端发生故障/ }
  ];

  for (const item of cases) {
    const provider = createTestApiProvider(async () => ({ status: item.status, json: item.body }));
    await assert.rejects(
      provider.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
      (error: unknown) => {
        assert.ok(error instanceof EmbeddingApiError);
        assert.equal(error.kind, item.kind);
        assert.match(error.message, item.message);
        return true;
      }
    );
  }
});

test("DashScope provider exposes network, timeout and invalid-response failures", async () => {
  const networkProvider = createTestApiProvider(async () => { throw new Error("getaddrinfo ENOTFOUND"); });
  await assert.rejects(
    networkProvider.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
    (error: unknown) => error instanceof EmbeddingApiError && error.kind === "network" && /ENOTFOUND/.test(error.message)
  );

  const timeoutProvider = createTestApiProvider(
    () => new Promise(() => undefined),
    5
  );
  await assert.rejects(
    timeoutProvider.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
    (error: unknown) => error instanceof EmbeddingApiError && error.kind === "timeout"
  );

  const invalidProvider = createTestApiProvider(async () => ({ status: 200, json: { data: [] } }));
  await assert.rejects(
    invalidProvider.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
    (error: unknown) => error instanceof EmbeddingApiError && error.kind === "invalid-response"
  );

  const nonFiniteProvider = createTestApiProvider(async () => ({
    status: 200,
    json: { data: [{ index: 0, embedding: [1, Number.NaN, 0] }] }
  }));
  await assert.rejects(
    nonFiniteProvider.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
    (error: unknown) => error instanceof EmbeddingApiError && error.kind === "invalid-response" && /非有限数值/.test(error.message)
  );

  const zeroVectorProvider = createTestApiProvider(async () => ({
    status: 200,
    json: { data: [{ index: 0, embedding: [0, 0, 0] }] }
  }));
  await assert.rejects(
    zeroVectorProvider.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
    (error: unknown) => error instanceof EmbeddingApiError && error.kind === "invalid-response" && /范数无效/.test(error.message)
  );

  const invalidStatusProvider = createTestApiProvider(async () => ({ status: Number.NaN, json: { data: [] } }));
  await assert.rejects(
    invalidStatusProvider.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
    (error: unknown) => error instanceof EmbeddingApiError && error.kind === "invalid-response" && /响应状态无效/.test(error.message)
  );

  const malformedEntryProvider = createTestApiProvider(async () => ({ status: 200, json: { data: [null] } }));
  await assert.rejects(
    malformedEntryProvider.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
    (error: unknown) => error instanceof EmbeddingApiError && error.kind === "invalid-response" && /格式无效/.test(error.message)
  );

  const duplicateIndexProvider = createTestApiProvider(async () => ({
    status: 200,
    json: { data: [{ index: 0, embedding: [1, 0, 0] }, { index: 0, embedding: [0, 1, 0] }] }
  }));
  await assert.rejects(
    duplicateIndexProvider.encode([
      { path: "a.md", semanticHash: "a", text: "A" },
      { path: "b.md", semanticHash: "b", text: "B" }
    ]),
    (error: unknown) => error instanceof EmbeddingApiError && error.kind === "invalid-response" && /重复索引/.test(error.message)
  );
});

test("DashScope provider validates configuration and redacts secrets from errors", async () => {
  assert.throws(
    () => new DashScopeEmbeddingProvider({
      baseUrl: "https://workspace.example/compatible-mode/v1",
      modelId: "model",
      dimension: 0,
      batchSize: 1,
      timeoutMs: 1000,
      apiKey: "secret",
      requester: async () => ({ status: 200, json: {} })
    }),
    /正整数/
  );
  const provider = createTestApiProvider(async () => {
    throw new Error("test-secret A");
  });
  await assert.rejects(
    provider.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
    (error: unknown) => {
      assert.ok(error instanceof EmbeddingApiError);
      assert.doesNotMatch(error.message, /test-secret/);
      assert.doesNotMatch(error.message, /底层错误：A(?:$|\s)/);
      assert.match(error.message, /\[REDACTED\]/);
      return true;
    }
  );
});

function createTestApiProvider(
  requester: (request: import("obsidian").RequestUrlParam) => Promise<{ status: number; json: unknown }>,
  timeoutMs = 1000
): DashScopeEmbeddingProvider {
  return new DashScopeEmbeddingProvider({
    baseUrl: "https://workspace.example/compatible-mode/v1",
    modelId: "qwen3.7-text-embedding",
    dimension: 3,
    batchSize: 20,
    timeoutMs,
    apiKey: "test-secret",
    requester
  });
}

test("local sidecar rejects an in-flight batch even when the child exits with code zero", async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-sidecar-"));
  try {
    const scriptPath = path.join(directory, "exit-after-request.js");
    fs.writeFileSync(scriptPath, [
      "process.stdout.write(JSON.stringify({ event: 'ready', protocol: 1, dimension: 3 }) + '\\n');",
      "process.stdin.once('data', () => process.exit(0));"
    ].join("\n"), "utf8");
    const sidecar = new SemanticSidecar();
    await sidecar.start({
      pythonPath: process.execPath,
      scriptPath,
      modelPath: directory,
      vectorDirectory: directory,
      idleSeconds: 600,
      maxTokens: 32,
      batchSize: 2,
      dimension: 3
    });
    await assert.rejects(
      sidecar.encode([{ path: "a.md", semanticHash: "a", text: "A" }]),
      /仍有未完成请求/
    );
    await sidecar.waitForStopped();
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("local sidecar rejects zero exit before ready and incompatible handshakes", async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "historical-recall-handshake-"));
  try {
    const exitPath = path.join(directory, "exit-before-ready.js");
    fs.writeFileSync(exitPath, "process.exit(0);\n", "utf8");
    const exited = new SemanticSidecar();
    await assert.rejects(exited.start({
      pythonPath: process.execPath,
      scriptPath: exitPath,
      modelPath: directory,
      vectorDirectory: directory,
      idleSeconds: 600,
      maxTokens: 32,
      batchSize: 2,
      dimension: 3
    }), /完成 ready 握手前退出/);
    await exited.waitForStopped();

    const mismatchPath = path.join(directory, "mismatched-ready.js");
    fs.writeFileSync(mismatchPath, [
      "process.stdout.write(JSON.stringify({ event: 'ready', protocol: 2, dimension: 4 }) + '\\n');",
      "setInterval(() => undefined, 1000);"
    ].join("\n"), "utf8");
    const mismatched = new SemanticSidecar();
    await assert.rejects(mismatched.start({
      pythonPath: process.execPath,
      scriptPath: mismatchPath,
      modelPath: directory,
      vectorDirectory: directory,
      idleSeconds: 600,
      maxTokens: 32,
      batchSize: 2,
      dimension: 3
    }), /握手不兼容/);
    await mismatched.waitForStopped();

    const invalidJsonValuePath = path.join(directory, "invalid-json-value.js");
    fs.writeFileSync(invalidJsonValuePath, "process.stdout.write('null\\n'); setInterval(() => undefined, 1000);\n", "utf8");
    const invalidJsonValue = new SemanticSidecar();
    await assert.rejects(invalidJsonValue.start({
      pythonPath: process.execPath,
      scriptPath: invalidJsonValuePath,
      modelPath: directory,
      vectorDirectory: directory,
      idleSeconds: 600,
      maxTokens: 32,
      batchSize: 2,
      dimension: 3
    }), /必须是 JSON 对象/);
    await invalidJsonValue.waitForStopped();
  } finally {
    fs.rmSync(directory, { recursive: true, force: true });
  }
});
