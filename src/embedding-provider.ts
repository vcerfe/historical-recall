import type { RequestUrlParam } from "obsidian";
import { SEMANTIC_INPUT_SCHEMA_VERSION } from "./core";
import type { EmbeddedVectorResult, SidecarEncodeItem, VectorFingerprint } from "./types";

interface EmbeddingResponse {
  data?: Array<{ embedding?: number[]; index?: number }>;
  error?: { message?: string };
  message?: string;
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
    const request = this.options.requester({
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
    });
    const response = await withTimeout(request, this.options.timeoutMs, "向量 API 请求超时。");
    const body = response.json as EmbeddingResponse;
    if (response.status < 200 || response.status >= 300) {
      throw new Error(`向量 API 请求失败（HTTP ${response.status}）：${body.error?.message ?? body.message ?? "未知错误"}`);
    }
    if (!Array.isArray(body.data) || body.data.length !== items.length) {
      throw new Error(`向量 API 返回 ${body.data?.length ?? 0} 条结果，预期 ${items.length} 条。`);
    }
    const byIndex = new Map(body.data.map((entry, index) => [entry.index ?? index, entry.embedding]));
    return items.map((item, index) => {
      const vector = byIndex.get(index);
      if (!Array.isArray(vector) || vector.length !== this.fingerprint.dimension) {
        throw new Error(`向量 API 第 ${index + 1} 条结果维度无效。`);
      }
      return { path: item.path, semanticHash: item.semanticHash, vector };
    });
  }
}

function withTimeout<T>(promise: Promise<T>, timeoutMs: number, message: string): Promise<T> {
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) throw new Error("API 超时时间必须大于 0。");
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(message)), timeoutMs);
    promise.then(
      (value) => { clearTimeout(timer); resolve(value); },
      (error) => { clearTimeout(timer); reject(error); }
    );
  });
}
