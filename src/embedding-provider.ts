import type { RequestUrlParam } from "obsidian";
import { SEMANTIC_INPUT_SCHEMA_VERSION } from "./core";
import type { EmbeddedVectorResult, SidecarEncodeItem, VectorFingerprint } from "./types";

interface EmbeddingResponse {
  data?: Array<{ embedding?: number[]; index?: number }>;
  error?: { message?: string; code?: string | number; type?: string };
  code?: string | number;
  message?: string;
  request_id?: string;
  requestId?: string;
}

export type EmbeddingApiErrorKind =
  | "quota-exhausted"
  | "rate-limited"
  | "authentication"
  | "permission"
  | "configuration"
  | "server"
  | "network"
  | "timeout"
  | "invalid-response"
  | "unknown";

export class EmbeddingApiError extends Error {
  readonly name = "EmbeddingApiError";

  constructor(
    readonly kind: EmbeddingApiErrorKind,
    message: string,
    readonly status: number | null = null,
    readonly code: string | null = null,
    readonly requestId: string | null = null
  ) {
    super(message);
  }
}

export interface DashScopeProviderOptions {
  baseUrl: string;
  modelId: string;
  dimension: number;
  batchSize: number;
  timeoutMs: number;
  apiKey: string;
  requester: (request: RequestUrlParam) => Promise<{ status: number; json: unknown }>;
}

export class DashScopeEmbeddingProvider {
  readonly fingerprint: VectorFingerprint;
  readonly batchSize: number;

  constructor(private readonly options: DashScopeProviderOptions) {
    const baseUrl = options.baseUrl.trim().replace(/\/+$/, "");
    if (!/^https:\/\//i.test(baseUrl)) throw new Error("API 基础 URL 必须使用 HTTPS。");
    if (!options.apiKey.trim()) throw new Error("尚未保存 API 密钥。");
    if (!Number.isInteger(options.batchSize) || options.batchSize < 1 || options.batchSize > 20) {
      throw new Error("qwen3.7-text-embedding 的 API 批量大小必须在 1–20 之间。");
    }
    this.batchSize = options.batchSize;
    this.fingerprint = {
      provider: "dashscope-api",
      modelId: options.modelId.trim(),
      dimension: options.dimension,
      endpoint: baseUrl,
      inputSchemaVersion: SEMANTIC_INPUT_SCHEMA_VERSION,
      maxTokens: null,
      modelRevision: "api-managed",
      textType: "document",
      normalization: "l2-v1"
    };
  }

  async encode(items: SidecarEncodeItem[]): Promise<EmbeddedVectorResult[]> {
    if (!items.length) return [];
    if (items.length > this.batchSize) throw new Error(`单次 API 请求超过配置的 ${this.batchSize} 条上限。`);
    const request = Promise.resolve().then(() => this.options.requester({
      url: `${this.fingerprint.endpoint}/embeddings`,
      method: "POST",
      headers: {
        Authorization: `Bearer ${this.options.apiKey}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        model: this.fingerprint.modelId,
        input: items.map((item) => item.text),
        dimensions: this.fingerprint.dimension,
        encoding_format: "float"
      }),
      throw: false
    })).catch((error: unknown) => {
      throw new EmbeddingApiError(
        "network",
        `无法连接向量 API。请检查网络、代理、DNS 和基础 URL。底层错误：${safeDetail(error)}`
      );
    });
    const response = await withTimeout(
      request,
      this.options.timeoutMs,
      new EmbeddingApiError("timeout", "向量 API 请求超时。请检查网络或增大 API 请求超时时间。")
    );
    const body = response.json && typeof response.json === "object"
      ? response.json as EmbeddingResponse
      : {};
    if (response.status < 200 || response.status >= 300) {
      throw classifyHttpError(response.status, body);
    }
    if (!Array.isArray(body.data) || body.data.length !== items.length) {
      throw new EmbeddingApiError(
        "invalid-response",
        `向量 API 返回 ${body.data?.length ?? 0} 条结果，预期 ${items.length} 条。服务响应不完整，当前批次未写入。`
      );
    }
    const byIndex = new Map(body.data.map((entry, index) => [entry.index ?? index, entry.embedding]));
    return items.map((item, index) => {
      const vector = byIndex.get(index);
      if (!Array.isArray(vector) || vector.length !== this.fingerprint.dimension) {
        throw new EmbeddingApiError(
          "invalid-response",
          `向量 API 第 ${index + 1} 条结果维度无效。请核对模型和向量维度，当前批次未写入。`
        );
      }
      if (!vector.every((value) => Number.isFinite(value))) {
        throw new EmbeddingApiError(
          "invalid-response",
          `向量 API 第 ${index + 1} 条结果包含非有限数值。当前批次未写入。`
        );
      }
      return { path: item.path, semanticHash: item.semanticHash, vector };
    });
  }
}

function classifyHttpError(status: number, body: EmbeddingResponse): EmbeddingApiError {
  const code = stringValue(body.error?.code ?? body.code);
  const requestId = stringValue(body.request_id ?? body.requestId);
  const detail = safeDetail(body.error?.message ?? body.message ?? "服务未返回错误详情");
  const signature = `${code ?? ""} ${body.error?.type ?? ""} ${detail}`;
  const metadata = [
    `HTTP ${status}`,
    code ? `code=${code}` : "",
    requestId ? `requestId=${requestId}` : ""
  ].filter(Boolean).join("，");
  const suffix = `（${metadata}）服务返回：${detail}`;

  if (status === 402 || isQuotaExhausted(signature)) {
    return new EmbeddingApiError(
      "quota-exhausted",
      `API 额度或余额已耗尽。请前往模型服务控制台检查免费额度、账户余额和工作空间配额，恢复额度后重新同步。${suffix}`,
      status,
      code,
      requestId
    );
  }
  if (status === 429 || isRateLimited(signature)) {
    return new EmbeddingApiError(
      "rate-limited",
      `API 请求频率受限。请等待服务商限流窗口结束后重新同步，或在设置中降低每批笔记数。${suffix}`,
      status,
      code,
      requestId
    );
  }
  if (status === 401) {
    return new EmbeddingApiError(
      "authentication",
      `API 密钥无效或已过期。请重新保存属于当前区域和业务空间的密钥。${suffix}`,
      status,
      code,
      requestId
    );
  }
  if (status === 403) {
    return new EmbeddingApiError(
      "permission",
      `当前 API 密钥无权访问该模型或业务空间。请检查模型授权、区域和工作空间。${suffix}`,
      status,
      code,
      requestId
    );
  }
  if (status === 400 || status === 404 || status === 413 || status === 422) {
    return new EmbeddingApiError(
      "configuration",
      `向量 API 配置或请求参数无效。请检查基础 URL、模型 ID、向量维度和服务区域。${suffix}`,
      status,
      code,
      requestId
    );
  }
  if (status >= 500) {
    return new EmbeddingApiError(
      "server",
      `向量 API 服务端发生故障。当前批次未写入，请稍后重新同步。${suffix}`,
      status,
      code,
      requestId
    );
  }
  return new EmbeddingApiError(
    "unknown",
    `向量 API 请求失败。请根据状态码、错误码和请求标识检查服务商控制台。${suffix}`,
    status,
    code,
    requestId
  );
}

function isQuotaExhausted(value: string): boolean {
  return /allocation[\s_.-]*quota[\s_.-]*free[\s_.-]*tier[\s_.-]*only|arrearage|free[\s_.-]*tier.{0,24}(exhausted|depleted)|run[\s_.-]*out[\s_.-]*of[\s_.-]*credits|insufficient[\s_.-]*(balance|credit)|balance[\s_.-]*(insufficient|exhausted)|credit[\s_.-]*(insufficient|exhausted)|billing.{0,24}(quota|credit|limit)|免费额度.{0,8}(耗尽|用完)|余额不足|欠费/i.test(value);
}

function isRateLimited(value: string): boolean {
  return /throttling[\s_.-]*(rate|allocation|burst)[\s_.-]*quota|insufficient[\s_.-]*quota|limit[\s_.-]*(requests|burst[\s_.-]*rate)|allocated[\s_.-]*quota[\s_.-]*exceeded/i.test(value);
}

function safeDetail(value: unknown): string {
  const text = value instanceof Error ? value.message : String(value);
  const normalized = text.replace(/\s+/g, " ").trim();
  return normalized.length <= 500 ? normalized : `${normalized.slice(0, 499)}…`;
}

function stringValue(value: unknown): string | null {
  if (typeof value === "string" && value.trim()) return value.trim();
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return null;
}

function withTimeout<T>(promise: Promise<T>, timeoutMs: number, timeoutError: Error): Promise<T> {
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) throw new Error("API 超时时间必须大于 0。");
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(timeoutError), timeoutMs);
    promise.then(
      (value) => { clearTimeout(timer); resolve(value); },
      (error) => { clearTimeout(timer); reject(error); }
    );
  });
}
