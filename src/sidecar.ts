import { EventEmitter } from "node:events";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import path from "node:path";
import readline from "node:readline";
import type { SidecarEncodeItem, SidecarVectorResult } from "./types";

interface SidecarRequest {
  id: string;
  op: string;
  [key: string]: unknown;
}

interface SidecarResponse {
  id?: string;
  event?: string;
  ok?: boolean;
  error?: string;
  results?: SidecarVectorResult[];
  [key: string]: unknown;
}

interface PendingRequest {
  resolve: (response: SidecarResponse) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

export interface SidecarOptions {
  pythonPath: string;
  scriptPath: string;
  modelPath: string;
  vectorDirectory: string;
  idleSeconds: number;
  maxTokens: number;
  batchSize: number;
  dimension: number;
}

export class SemanticSidecar extends EventEmitter {
  private child: ChildProcessWithoutNullStreams | null = null;
  private pending = new Map<string, PendingRequest>();
  private sequence = 0;
  private readyPromise: Promise<void> | null = null;
  private readyResolve: (() => void) | null = null;
  private readyReject: ((error: Error) => void) | null = null;
  private stderr = "";

  get running(): boolean {
    return this.child !== null;
  }

  async start(options: SidecarOptions): Promise<void> {
    if (this.child && this.readyPromise) return this.readyPromise;
    this.stderr = "";
    const args = [
      options.scriptPath,
      "serve",
      "--model-path",
      options.modelPath,
      "--vector-dir",
      options.vectorDirectory,
      "--idle-seconds",
      String(options.idleSeconds),
      "--max-tokens",
      String(options.maxTokens),
      "--batch-size",
      String(options.batchSize),
      "--dimension",
      String(options.dimension)
    ];
    this.child = spawn(options.pythonPath, args, {
      cwd: path.dirname(options.scriptPath),
      windowsHide: true,
      shell: false,
      env: { ...process.env, PYTHONUTF8: "1", PYTHONIOENCODING: "utf-8", TOKENIZERS_PARALLELISM: "false" }
    });
    this.readyPromise = new Promise<void>((resolve, reject) => {
      this.readyResolve = resolve;
      this.readyReject = reject;
    });
    const readyTimer = setTimeout(() => {
      this.failReady(new Error("语义模型在 10 分钟内未完成加载。"));
      this.terminate();
    }, 600_000);

    const lines = readline.createInterface({ input: this.child.stdout });
    lines.on("line", (line) => this.handleLine(line, readyTimer));
    this.child.stderr.on("data", (chunk: Buffer) => {
      const text = chunk.toString("utf8");
      this.stderr += text;
      this.emit("log", text);
    });
    this.child.on("error", (error) => {
      clearTimeout(readyTimer);
      this.failReady(error);
      this.rejectAll(error);
    });
    this.child.on("close", (code) => {
      clearTimeout(readyTimer);
      const hadPending = this.pending.size > 0;
      const error = code === 0 && !hadPending
        ? null
        : new Error(`语义侧车退出，代码 ${code}。${hadPending ? "仍有未完成请求。" : ""}${this.stderr.trim() ? `\n${this.stderr.trim()}` : ""}`);
      if (error) {
        this.failReady(error);
        this.rejectAll(error);
      }
      this.child = null;
      this.readyPromise = null;
      this.readyResolve = null;
      this.readyReject = null;
      this.emit("stopped", { code, error });
    });
    return this.readyPromise;
  }

  async encode(items: SidecarEncodeItem[]): Promise<SidecarVectorResult[]> {
    if (!items.length) return [];
    const response = await this.request({ op: "encode", items }, 3_600_000);
    if (!response.ok) throw new Error(response.error || "语义编码失败。");
    return response.results ?? [];
  }

  async stop(): Promise<void> {
    if (!this.child) return;
    try {
      await this.request({ op: "shutdown" }, 15_000);
    } catch {
      this.terminate();
    }
  }

  terminate(): void {
    this.child?.kill();
  }

  private request(payload: Omit<SidecarRequest, "id">, timeoutMs: number): Promise<SidecarResponse> {
    if (!this.child || !this.readyPromise) return Promise.reject(new Error("语义服务尚未启动。"));
    return this.readyPromise.then(() => new Promise<SidecarResponse>((resolve, reject) => {
      if (!this.child) {
        reject(new Error("语义服务已经停止。"));
        return;
      }
      const id = `request-${++this.sequence}`;
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`语义侧车请求超时：${payload.op}`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.child.stdin.write(`${JSON.stringify({ ...payload, id })}\n`, "utf8");
    }));
  }

  private handleLine(line: string, readyTimer: ReturnType<typeof setTimeout>): void {
    let message: SidecarResponse;
    try {
      message = JSON.parse(line) as SidecarResponse;
    } catch {
      this.emit("log", `无法解析侧车输出：${line}\n`);
      return;
    }
    if (message.event === "ready") {
      clearTimeout(readyTimer);
      this.readyResolve?.();
      this.emit("ready", message);
      return;
    }
    if (message.event) {
      this.emit(message.event, message);
      return;
    }
    if (!message.id) return;
    const pending = this.pending.get(message.id);
    if (!pending) return;
    clearTimeout(pending.timer);
    this.pending.delete(message.id);
    pending.resolve(message);
  }

  private failReady(error: Error): void {
    this.readyReject?.(error);
  }

  private rejectAll(error: Error): void {
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(error);
    }
    this.pending.clear();
  }
}

export async function runProcess(
  command: string,
  args: string[],
  cwd: string,
  onOutput?: (text: string) => void
): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      cwd,
      windowsHide: true,
      shell: false,
      env: { ...process.env, PYTHONUTF8: "1", PYTHONIOENCODING: "utf-8" }
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk: Buffer) => {
      const text = chunk.toString("utf8");
      stdout += text;
      onOutput?.(text);
    });
    child.stderr.on("data", (chunk: Buffer) => {
      const text = chunk.toString("utf8");
      stderr += text;
      onOutput?.(text);
    });
    child.on("error", reject);
    child.on("close", (code) => resolve({ code: code ?? -1, stdout, stderr }));
  });
}
