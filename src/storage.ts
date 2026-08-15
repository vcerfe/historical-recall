import { createHash, randomUUID } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type {
  DailyLedger,
  NoteProfile,
  RecallEvent,
  SidecarEncodeItem,
  SidecarVectorResult,
  VectorEntry,
  VectorFingerprint,
  VectorIndexSummary,
  VectorManifest
} from "./types";

export class VectorStore {
  private readonly manifestPath: string;
  private readonly vectorDirectory: string;
  private manifest: VectorManifest;

  constructor(
    private readonly runtimeDirectory: string,
    private readonly fingerprint: VectorFingerprint
  ) {
    const namespace = fingerprintKey(fingerprint);
    this.manifestPath = path.join(runtimeDirectory, "vector-indexes", namespace, "manifest.json");
    this.vectorDirectory = path.join(runtimeDirectory, "vector-indexes", namespace, "data");
    this.manifest = emptyManifest(fingerprint);
  }

  get key(): string {
    return fingerprintKey(this.fingerprint);
  }

  load(): void {
    fs.mkdirSync(this.vectorDirectory, { recursive: true });
    if (!fs.existsSync(this.manifestPath)) {
      this.manifest = emptyManifest(this.fingerprint);
      this.save();
      return;
    }
    const parsed = JSON.parse(fs.readFileSync(this.manifestPath, "utf8")) as unknown;
    if (!isVectorManifestRoot(parsed)) {
      throw new Error("语义向量清单格式无效。请使用“重建语义索引”显式重建。");
    }
    if (fingerprintKey(parsed.fingerprint) !== fingerprintKey(this.fingerprint)) {
      throw new Error(
        "语义向量指纹与当前提供者配置不一致。请切回原配置或显式重建当前索引。"
      );
    }
    const entries: Record<string, VectorEntry> = {};
    let repaired = false;
    for (const [notePath, entry] of Object.entries(parsed.entries)) {
      if (isVectorEntry(entry, notePath, this.fingerprint.dimension)) entries[notePath] = entry;
      else repaired = true;
    }
    this.manifest = { ...parsed, entries };
    if (repaired) this.save();
  }

  reconcile(profiles: NoteProfile[]): {
    pending: NoteProfile[];
    newCount: number;
    changedCount: number;
    removed: number;
    reused: number;
  } {
    const previous = new Map(Object.entries(this.manifest.entries));
    const current = new Map(profiles.map((profile) => [profile.path, profile]));
    const reusableEntries: VectorEntry[] = [];
    const detachedEntries: VectorEntry[] = [];
    let removed = 0;
    let manifestChanged = false;
    for (const [notePath, entry] of Object.entries(this.manifest.entries)) {
      const profile = current.get(notePath);
      if (!profile || !profile.meaningful) {
        if (this.isEntryReadable(entry)) reusableEntries.push(entry);
        detachedEntries.push(entry);
        delete this.manifest.entries[notePath];
        removed += 1;
        manifestChanged = true;
        continue;
      }
      if (profile.semanticHash !== entry.semanticHash && this.isEntryReadable(entry)) reusableEntries.push(entry);
    }

    let reused = 0;
    const reusable = new Map<string, VectorEntry>();
    for (const entry of reusableEntries) {
      if (!reusable.has(entry.semanticHash)) reusable.set(entry.semanticHash, entry);
    }
    for (const profile of profiles) {
      if (this.manifest.entries[profile.path] || !profile.meaningful) continue;
      const source = reusable.get(profile.semanticHash);
      if (!source) continue;
      const targetFile = vectorFileName(profile.path);
      if (source.file !== targetFile) {
        fs.copyFileSync(path.join(this.vectorDirectory, source.file), path.join(this.vectorDirectory, targetFile));
      }
      this.manifest.entries[profile.path] = {
        ...source,
        path: profile.path,
        file: targetFile,
        updatedAt: new Date().toISOString()
      };
      reusable.delete(profile.semanticHash);
      reused += 1;
      manifestChanged = true;
    }

    const pending = profiles.filter((profile) => {
      if (!profile.meaningful) return false;
      const entry = this.manifest.entries[profile.path];
      return !entry || entry.semanticHash !== profile.semanticHash || !this.isEntryReadable(entry);
    });
    const newCount = pending.filter((profile) => !previous.has(profile.path)).length;
    const changedCount = pending.length - newCount;
    if (manifestChanged) {
      this.save();
      const referencedFiles = new Set(Object.values(this.manifest.entries).map((entry) => entry.file));
      for (const entry of detachedEntries) {
        if (referencedFiles.has(entry.file)) continue;
        const filePath = this.resolveEntryFile(entry);
        if (!filePath) continue;
        if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
      }
    }
    return {
      pending,
      newCount,
      changedCount,
      removed,
      reused
    };
  }

  loadVectors(profiles: NoteProfile[]): Map<string, Float32Array> {
    const vectors = new Map<string, Float32Array>();
    for (const profile of profiles) {
      const entry = this.manifest.entries[profile.path];
      if (!entry || entry.semanticHash !== profile.semanticHash) continue;
      const vector = this.readEntryVector(entry);
      if (vector) vectors.set(profile.path, vector);
    }
    return vectors;
  }

  applyResults(
    results: SidecarVectorResult[],
    expected: Array<Pick<SidecarEncodeItem, "path" | "semanticHash">>,
    profiles: Map<string, NoteProfile>,
    expectedFingerprintKey = this.key
  ): number {
    this.assertFingerprint(expectedFingerprintKey);
    validateBatchIdentity(results, expected, "侧车");
    const entries: VectorEntry[] = [];
    for (const result of results) {
      const profile = profiles.get(result.path);
      if (!profile || profile.semanticHash !== result.semanticHash) {
        throw new Error(`侧车结果对应的笔记画像已变化：${result.path}`);
      }
      if (result.dimension !== this.fingerprint.dimension) {
        throw new Error(`侧车返回 ${result.dimension} 维向量，预期为 ${this.fingerprint.dimension} 维。`);
      }
      if (result.file !== vectorFileName(result.path)) {
        throw new Error(`侧车返回了无效的向量文件名：${result.path}`);
      }
      const entry: VectorEntry = {
        path: result.path,
        semanticHash: result.semanticHash,
        file: result.file,
        dimension: result.dimension,
        updatedAt: new Date().toISOString()
      };
      if (!this.readEntryVector(entry)) throw new Error(`侧车未写出有效有限向量：${result.path}`);
      entries.push(entry);
    }
    this.commitEntries(entries);
    return entries.length;
  }

  applyVectors(
    results: Array<{ path: string; semanticHash: string; vector: number[] }>,
    expected: Array<Pick<SidecarEncodeItem, "path" | "semanticHash">>,
    profiles: Map<string, NoteProfile>,
    expectedFingerprintKey = this.key
  ): number {
    this.assertFingerprint(expectedFingerprintKey);
    validateBatchIdentity(results, expected, "API");
    const prepared: Array<{ entry: VectorEntry; vector: Float32Array }> = [];
    fs.mkdirSync(this.vectorDirectory, { recursive: true });
    for (const result of results) {
      const profile = profiles.get(result.path);
      if (!profile || profile.semanticHash !== result.semanticHash) {
        throw new Error(`API 结果对应的笔记画像已变化：${result.path}`);
      }
      if (result.vector.length !== this.fingerprint.dimension) {
        throw new Error(`API 返回 ${result.vector.length} 维向量，预期为 ${this.fingerprint.dimension} 维。`);
      }
      const normalized = normalizeVector(result.vector);
      const file = vectorFileName(result.path);
      prepared.push({
        entry: {
          path: result.path,
          semanticHash: result.semanticHash,
          file,
          dimension: normalized.length,
          updatedAt: new Date().toISOString()
        },
        vector: normalized
      });
    }
    for (const { entry, vector } of prepared) {
      const target = path.join(this.vectorDirectory, entry.file);
      const temporary = `${target}.${process.pid}.tmp`;
      fs.writeFileSync(temporary, Buffer.from(vector.buffer, vector.byteOffset, vector.byteLength));
      fs.renameSync(temporary, target);
    }
    this.commitEntries(prepared.map(({ entry }) => entry));
    return prepared.length;
  }

  resetExplicitly(): string | null {
    const vectorRoot = path.dirname(this.manifestPath);
    let backup: string | null = null;
    if (fs.existsSync(vectorRoot)) {
      backup = `${vectorRoot}.backup-${new Date().toISOString().replace(/[:.]/g, "-")}`;
      fs.renameSync(vectorRoot, backup);
    }
    fs.mkdirSync(this.vectorDirectory, { recursive: true });
    this.manifest = emptyManifest(this.fingerprint);
    this.save();
    return backup;
  }

  get count(): number {
    return Object.keys(this.manifest.entries).length;
  }

  get storeDirectory(): string {
    return this.vectorDirectory;
  }

  private isEntryReadable(entry: VectorEntry): boolean {
    return this.readEntryVector(entry) !== null;
  }

  private resolveEntryFile(entry: VectorEntry): string | null {
    if (!isVectorEntry(entry, entry.path, this.fingerprint.dimension)) return null;
    const root = path.resolve(this.vectorDirectory);
    const target = path.resolve(root, entry.file);
    return path.dirname(target) === root ? target : null;
  }

  private readEntryVector(entry: VectorEntry): Float32Array | null {
    const filePath = this.resolveEntryFile(entry);
    if (!filePath || !fs.existsSync(filePath)) return null;
    const bytes = fs.readFileSync(filePath);
    if (bytes.byteLength !== this.fingerprint.dimension * 4) return null;
    const copied = new Uint8Array(bytes.byteLength);
    copied.set(bytes);
    const vector = new Float32Array(copied.buffer);
    return hasValidVectorValues(vector) ? vector : null;
  }

  private commitEntries(entries: VectorEntry[]): void {
    const next: VectorManifest = {
      ...this.manifest,
      entries: { ...this.manifest.entries },
      updatedAt: new Date().toISOString()
    };
    for (const entry of entries) next.entries[entry.path] = entry;
    atomicWriteJson(this.manifestPath, next);
    this.manifest = next;
  }

  private assertFingerprint(expectedFingerprintKey: string): void {
    if (expectedFingerprintKey !== this.key) {
      throw new Error(`拒绝跨模型指纹写入：运行指纹 ${expectedFingerprintKey}，存储指纹 ${this.key}。`);
    }
  }

  private save(): void {
    const next = { ...this.manifest, updatedAt: new Date().toISOString() };
    atomicWriteJson(this.manifestPath, next);
    this.manifest = next;
  }
}

export class EventStore {
  private readonly filePath: string;
  private events: RecallEvent[] = [];

  constructor(runtimeDirectory: string) {
    this.filePath = path.join(runtimeDirectory, "events.jsonl");
  }

  load(): RecallEvent[] {
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
    if (!fs.existsSync(this.filePath)) {
      fs.writeFileSync(this.filePath, "", "utf8");
      this.events = [];
      return this.events;
    }
    const lines = fs.readFileSync(this.filePath, "utf8").split(/\r?\n/);
    this.events = lines.flatMap((line, index) => {
      if (!line.trim()) return [];
      try {
        const parsed = JSON.parse(line) as unknown;
        if (!isRecallEvent(parsed)) throw new Error("事件字段格式无效");
        return [parsed];
      } catch (error) {
        throw new Error(`回顾事件日志第 ${index + 1} 行损坏：${String(error)}`);
      }
    });
    return [...this.events];
  }

  append(event: Omit<RecallEvent, "id" | "at"> & Partial<Pick<RecallEvent, "id" | "at">>): RecallEvent {
    const complete: RecallEvent = {
      ...event,
      id: event.id ?? randomUUID(),
      at: event.at ?? new Date().toISOString()
    } as RecallEvent;
    fs.appendFileSync(this.filePath, `${JSON.stringify(complete)}\n`, "utf8");
    this.events.push(complete);
    return complete;
  }

  all(): RecallEvent[] {
    return [...this.events];
  }
}

export class DailyLedgerStore {
  private readonly filePath: string;
  private ledger: DailyLedger = { version: 1, days: {} };

  constructor(runtimeDirectory: string) {
    this.filePath = path.join(runtimeDirectory, "daily-ledger.json");
  }

  load(): DailyLedger {
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
    if (!fs.existsSync(this.filePath)) {
      this.save();
      return this.ledger;
    }
    const parsed = JSON.parse(fs.readFileSync(this.filePath, "utf8")) as unknown;
    if (!isDailyLedger(parsed)) throw new Error("每日回顾账本格式无效。");
    this.ledger = parsed;
    return this.ledger;
  }

  get value(): DailyLedger {
    return this.ledger;
  }

  save(): void {
    atomicWriteJson(this.filePath, this.ledger);
  }
}

export function vectorFileName(notePath: string): string {
  return `${createHash("sha256").update(notePath, "utf8").digest("hex")}.f32`;
}

export function atomicWriteJson(filePath: string, value: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const temporary = `${filePath}.${process.pid}.tmp`;
  fs.writeFileSync(temporary, `${JSON.stringify(value, null, 2)}\n`, "utf8");
  fs.renameSync(temporary, filePath);
}

export function fingerprintKey(fingerprint: VectorFingerprint): string {
  const stable = JSON.stringify({
    provider: fingerprint.provider,
    modelId: fingerprint.modelId,
    dimension: fingerprint.dimension,
    endpoint: fingerprint.endpoint,
    inputSchemaVersion: fingerprint.inputSchemaVersion,
    maxTokens: fingerprint.maxTokens,
    modelRevision: fingerprint.modelRevision,
    textType: fingerprint.textType,
    normalization: fingerprint.normalization
  });
  return createHash("sha256").update(stable, "utf8").digest("hex").slice(0, 20);
}

export function listVectorIndexes(runtimeDirectory: string, activeFingerprintKey: string): VectorIndexSummary[] {
  const root = path.join(runtimeDirectory, "vector-indexes");
  if (!fs.existsSync(root)) return [];
  return fs.readdirSync(root, { withFileTypes: true }).flatMap((directory) => {
    if (!directory.isDirectory()) return [];
    const manifestPath = path.join(root, directory.name, "manifest.json");
    if (!fs.existsSync(manifestPath)) return [];
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as VectorManifest;
    if (manifest.version !== 2 || !manifest.fingerprint || !manifest.entries) return [];
    const dataDirectory = path.join(root, directory.name, "data");
    const vectorFiles = fs.existsSync(dataDirectory)
      ? fs.readdirSync(dataDirectory, { withFileTypes: true }).filter((entry) => entry.isFile() && entry.name.endsWith(".f32"))
      : [];
    const referenced = new Set(Object.values(manifest.entries).map((entry) => entry.file));
    const bytes = vectorFiles.reduce((total, entry) => total + fs.statSync(path.join(dataDirectory, entry.name)).size, 0);
    const key = fingerprintKey(manifest.fingerprint);
    return [{
      directoryName: directory.name,
      fingerprintKey: key,
      fingerprint: manifest.fingerprint,
      entries: Object.keys(manifest.entries).length,
      vectorFiles: vectorFiles.length,
      orphanFiles: vectorFiles.filter((entry) => !referenced.has(entry.name)).length,
      bytes,
      updatedAt: manifest.updatedAt,
      active: directory.name === activeFingerprintKey,
      backup: directory.name !== key
    }];
  }).sort((left, right) => right.updatedAt.localeCompare(left.updatedAt));
}

export function pruneOrphanVectors(runtimeDirectory: string, directoryName: string): number {
  const indexDirectory = resolveVectorIndexDirectory(runtimeDirectory, directoryName);
  const manifestPath = path.join(indexDirectory, "manifest.json");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as VectorManifest;
  if (manifest.version !== 2 || !manifest.entries) throw new Error("语义向量清单格式无效，无法清理孤儿文件。");
  const dataDirectory = path.join(indexDirectory, "data");
  if (!fs.existsSync(dataDirectory)) return 0;
  const referenced = new Set(Object.values(manifest.entries).map((entry) => entry.file));
  let removed = 0;
  for (const entry of fs.readdirSync(dataDirectory, { withFileTypes: true })) {
    if (!entry.isFile() || !entry.name.endsWith(".f32") || referenced.has(entry.name)) continue;
    fs.rmSync(path.join(dataDirectory, entry.name));
    removed += 1;
  }
  return removed;
}

export function deleteVectorIndex(runtimeDirectory: string, directoryName: string, activeFingerprintKey: string): void {
  if (directoryName === activeFingerprintKey) throw new Error("不能删除当前正在使用的语义索引。");
  const indexDirectory = resolveVectorIndexDirectory(runtimeDirectory, directoryName);
  fs.rmSync(indexDirectory, { recursive: true });
}

function resolveVectorIndexDirectory(runtimeDirectory: string, directoryName: string): string {
  if (!/^[a-f0-9]{20}(?:\.backup-[A-Za-z0-9-]+)?$/.test(directoryName)) {
    throw new Error("语义索引目录名称无效。");
  }
  const root = path.resolve(runtimeDirectory, "vector-indexes");
  const target = path.resolve(root, directoryName);
  if (path.dirname(target) !== root || !fs.existsSync(target)) throw new Error("语义索引目录不存在。");
  return target;
}

function normalizeVector(values: number[]): Float32Array {
  let squared = 0;
  for (const value of values) {
    if (!Number.isFinite(value)) throw new Error("向量包含非有限数值。");
    squared += value * value;
  }
  const norm = Math.sqrt(squared);
  if (!Number.isFinite(norm) || norm === 0) throw new Error("向量范数无效。");
  return Float32Array.from(values, (value) => value / norm);
}

function hasValidVectorValues(values: Float32Array): boolean {
  let squared = 0;
  for (const value of values) {
    if (!Number.isFinite(value)) return false;
    squared += value * value;
  }
  return Number.isFinite(squared) && squared > 0;
}

function validateBatchIdentity(
  results: Array<{ path: string; semanticHash: string }>,
  expected: Array<{ path: string; semanticHash: string }>,
  source: string
): void {
  if (results.length !== expected.length) {
    throw new Error(`${source}返回 ${results.length} 条结果，预期 ${expected.length} 条。`);
  }
  const expectedPaths = new Set<string>();
  const resultPaths = new Set<string>();
  for (let index = 0; index < expected.length; index += 1) {
    const wanted = expected[index]!;
    const actual = results[index]!;
    if (expectedPaths.has(wanted.path)) throw new Error(`批次输入包含重复路径：${wanted.path}`);
    if (resultPaths.has(actual.path)) throw new Error(`${source}返回了重复路径：${actual.path}`);
    expectedPaths.add(wanted.path);
    resultPaths.add(actual.path);
    if (actual.path !== wanted.path || actual.semanticHash !== wanted.semanticHash) {
      throw new Error(`${source}第 ${index + 1} 条结果与输入顺序或语义哈希不一致。`);
    }
  }
}

function isVectorManifestRoot(value: unknown): value is VectorManifest {
  if (!isRecord(value) || value.version !== 2 || !isVectorFingerprint(value.fingerprint)) return false;
  return isRecord(value.entries) && typeof value.updatedAt === "string";
}

function isVectorFingerprint(value: unknown): value is VectorFingerprint {
  if (!isRecord(value)) return false;
  return (value.provider === "dashscope-api" || value.provider === "local-openvino")
    && typeof value.modelId === "string"
    && Number.isInteger(value.dimension) && Number(value.dimension) > 0
    && typeof value.endpoint === "string"
    && Number.isInteger(value.inputSchemaVersion) && Number(value.inputSchemaVersion) > 0
    && (value.maxTokens === null || (Number.isInteger(value.maxTokens) && Number(value.maxTokens) > 0))
    && typeof value.modelRevision === "string"
    && value.textType === "document"
    && value.normalization === "l2-v1";
}

function isVectorEntry(value: unknown, notePath: string, dimension: number): value is VectorEntry {
  if (!isRecord(value)) return false;
  return value.path === notePath
    && typeof value.semanticHash === "string" && value.semanticHash.length > 0
    && value.file === vectorFileName(notePath)
    && value.dimension === dimension
    && typeof value.updatedAt === "string";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function isRecallEvent(value: unknown): value is RecallEvent {
  if (!isRecord(value)) return false;
  const validType = value.type === "exposed" || value.type === "opened" || value.type === "engaged"
    || value.type === "edited" || value.type === "feedback";
  const validLane = value.lane === undefined || value.lane === "time-resonance" || value.lane === "current-relevance"
    || value.lane === "important-overdue" || value.lane === "exploration";
  const validFeedback = value.feedback === "inspiring" || value.feedback === "irrelevant" || value.feedback === "outdated"
    || value.feedback === "restore" || value.feedback === "snooze-3" || value.feedback === "snooze-7"
    || value.feedback === "snooze-30" || value.feedback === "snooze-custom" || value.feedback === "skip";
  const validImportance = value.importance === undefined || value.importance === "S" || value.importance === "A"
    || value.importance === "B" || value.importance === "C" || value.importance === "D";
  return typeof value.id === "string" && value.id.length > 0
    && validType
    && typeof value.at === "string" && Number.isFinite(Date.parse(value.at))
    && typeof value.path === "string" && value.path.length > 0
    && (value.dailyDate === undefined || isLocalDateKey(value.dailyDate))
    && validLane
    && (value.type === "feedback" ? validFeedback : value.feedback === undefined)
    && (value.value === undefined || typeof value.value === "string"
      || (typeof value.value === "number" && Number.isFinite(value.value)))
    && validImportance;
}

function isDailyLedger(value: unknown): value is DailyLedger {
  if (!isRecord(value) || value.version !== 1 || !isRecord(value.days)) return false;
  return Object.entries(value.days).every(([date, snapshot]) => {
    if (!isLocalDateKey(date) || !isRecord(snapshot)) return false;
    return snapshot.date === date
      && typeof snapshot.generatedAt === "string" && Number.isFinite(Date.parse(snapshot.generatedAt))
      && Array.isArray(snapshot.items) && snapshot.items.every(isRecommendation)
      && typeof snapshot.written === "boolean"
      && typeof snapshot.filePath === "string"
      && (snapshot.fileCtime === null || (typeof snapshot.fileCtime === "number" && Number.isFinite(snapshot.fileCtime)))
      && typeof snapshot.awaitingRecreation === "boolean";
  });
}

function isLocalDateKey(value: unknown): value is string {
  if (typeof value !== "string") return false;
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value);
  if (!match) return false;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const parsed = new Date(Date.UTC(year, month - 1, day));
  return parsed.getUTCFullYear() === year && parsed.getUTCMonth() === month - 1 && parsed.getUTCDate() === day;
}

function isRecommendation(value: unknown): boolean {
  if (!isRecord(value)) return false;
  const validLane = value.lane === "time-resonance" || value.lane === "current-relevance"
    || value.lane === "important-overdue" || value.lane === "exploration";
  const validImportance = value.importance === "S" || value.importance === "A" || value.importance === "B"
    || value.importance === "C" || value.importance === "D";
  return typeof value.path === "string" && value.path.length > 0
    && typeof value.title === "string"
    && typeof value.summary === "string"
    && typeof value.temporarySummary === "boolean"
    && validLane
    && typeof value.reason === "string"
    && validImportance
    && typeof value.score === "number" && Number.isFinite(value.score);
}

function emptyManifest(fingerprint: VectorFingerprint): VectorManifest {
  return { version: 2, fingerprint, entries: {}, updatedAt: new Date().toISOString() };
}
