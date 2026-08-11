import { createHash, randomUUID } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type {
  DailyLedger,
  NoteProfile,
  RecallEvent,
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
    const parsed = JSON.parse(fs.readFileSync(this.manifestPath, "utf8")) as VectorManifest;
    if (parsed.version !== 2 || !parsed.entries || typeof parsed.entries !== "object") {
      throw new Error("语义向量清单格式无效。请使用“重建语义索引”显式重建。");
    }
    if (fingerprintKey(parsed.fingerprint) !== fingerprintKey(this.fingerprint)) {
      throw new Error(
        "语义向量指纹与当前提供者配置不一致。请切回原配置或显式重建当前索引。"
      );
    }
    this.manifest = parsed;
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
        const filePath = path.join(this.vectorDirectory, entry.file);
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
      if (!entry || entry.semanticHash !== profile.semanticHash || !this.isEntryReadable(entry)) continue;
      const bytes = fs.readFileSync(path.join(this.vectorDirectory, entry.file));
      if (bytes.byteLength !== entry.dimension * 4) {
        throw new Error(`向量文件长度无效：${profile.path}`);
      }
      const copied = new Uint8Array(bytes.byteLength);
      copied.set(bytes);
      vectors.set(profile.path, new Float32Array(copied.buffer));
    }
    return vectors;
  }

  applyResults(results: SidecarVectorResult[], profiles: Map<string, NoteProfile>, expectedFingerprintKey = this.key): number {
    this.assertFingerprint(expectedFingerprintKey);
    let applied = 0;
    for (const result of results) {
      const profile = profiles.get(result.path);
      if (!profile || profile.semanticHash !== result.semanticHash) continue;
      if (result.dimension !== this.fingerprint.dimension) {
        throw new Error(`侧车返回 ${result.dimension} 维向量，预期为 ${this.fingerprint.dimension} 维。`);
      }
      const entry: VectorEntry = {
        path: result.path,
        semanticHash: result.semanticHash,
        file: result.file,
        dimension: result.dimension,
        updatedAt: new Date().toISOString()
      };
      if (!this.isEntryReadable(entry)) throw new Error(`侧车未写出完整向量：${result.path}`);
      this.manifest.entries[result.path] = entry;
      applied += 1;
    }
    this.save();
    return applied;
  }

  applyVectors(
    results: Array<{ path: string; semanticHash: string; vector: number[] }>,
    profiles: Map<string, NoteProfile>,
    expectedFingerprintKey = this.key
  ): number {
    this.assertFingerprint(expectedFingerprintKey);
    const sidecarResults: SidecarVectorResult[] = [];
    fs.mkdirSync(this.vectorDirectory, { recursive: true });
    for (const result of results) {
      const profile = profiles.get(result.path);
      if (!profile || profile.semanticHash !== result.semanticHash) continue;
      if (result.vector.length !== this.fingerprint.dimension) {
        throw new Error(`API 返回 ${result.vector.length} 维向量，预期为 ${this.fingerprint.dimension} 维。`);
      }
      const normalized = normalizeVector(result.vector);
      const file = vectorFileName(result.path);
      const target = path.join(this.vectorDirectory, file);
      const temporary = `${target}.${process.pid}.tmp`;
      fs.writeFileSync(temporary, Buffer.from(normalized.buffer, normalized.byteOffset, normalized.byteLength));
      fs.renameSync(temporary, target);
      sidecarResults.push({
        path: result.path,
        semanticHash: result.semanticHash,
        file,
        dimension: normalized.length
      });
    }
    return this.applyResults(sidecarResults, profiles, expectedFingerprintKey);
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
    const filePath = path.join(this.vectorDirectory, entry.file);
    return fs.existsSync(filePath) && fs.statSync(filePath).size === entry.dimension * 4;
  }

  private assertFingerprint(expectedFingerprintKey: string): void {
    if (expectedFingerprintKey !== this.key) {
      throw new Error(`拒绝跨模型指纹写入：运行指纹 ${expectedFingerprintKey}，存储指纹 ${this.key}。`);
    }
  }

  private save(): void {
    this.manifest.updatedAt = new Date().toISOString();
    atomicWriteJson(this.manifestPath, this.manifest);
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
        return [JSON.parse(line) as RecallEvent];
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
    const parsed = JSON.parse(fs.readFileSync(this.filePath, "utf8")) as DailyLedger;
    if (parsed.version !== 1 || !parsed.days) throw new Error("每日回顾账本格式无效。");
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

function emptyManifest(fingerprint: VectorFingerprint): VectorManifest {
  return { version: 2, fingerprint, entries: {}, updatedAt: new Date().toISOString() };
}
