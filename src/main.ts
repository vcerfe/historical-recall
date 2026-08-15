import {
  App,
  FuzzySuggestModal,
  ItemView,
  Modal,
  Notice,
  Plugin,
  PluginSettingTab,
  requestUrl,
  Setting,
  TAbstractFile,
  TFile,
  TFolder,
  WorkspaceLeaf
} from "obsidian";
import fs, { type FSWatcher } from "node:fs";
import path from "node:path";
import {
  buildSemanticExcerpt,
  buildProfileHashes,
  buildSemanticText,
  coalesceDailyRefreshSchedule,
  dailyWriteDecision,
  dailyRelativePath,
  extractMeaningfulBody,
  extractCompleteMeaningfulBody,
  formatSemanticSyncProgress,
  hasRecallBlock,
  isPathExcluded,
  isUsableIndexSummary,
  localDateKey,
  normalizeVaultPath,
  parseImportance,
  parseReliableDate,
  renderRecallBlock,
  RECALL_ANCHOR,
  SEMANTIC_INPUT_SCHEMA_VERSION,
  selectRecommendations,
  semanticHash,
  stripFrontmatter,
  stripRecallManagedBlock,
  upsertRecallBlock
} from "./core";
import { CODEX_TASK_TEMPLATES, createCodexTaskPackage } from "./codex-export";
import { DashScopeEmbeddingProvider, EmbeddingApiError } from "./embedding-provider";
import { SemanticSidecar, runProcess } from "./sidecar";
import {
  DailyLedgerStore,
  deleteVectorIndex,
  EventStore,
  fingerprintKey,
  listVectorIndexes,
  pruneOrphanVectors,
  VectorStore
} from "./storage";
import type {
  CodexExportResult,
  CodexTaskTemplateId,
  ContentIndexFileState,
  ContentIndexState,
  DailySnapshot,
  EmbeddingProviderKind,
  FeedbackValue,
  HistoricalRecallSettings,
  NoteProfile,
  RecallEvent,
  Recommendation,
  SidecarEncodeItem,
  VectorFingerprint,
  VectorIndexSummary
} from "./types";

const VIEW_TYPE = "historical-recall-view";
const PLUGIN_RELATIVE_ROOT = ".obsidian/plugins/historical-recall";
const RUNTIME_RELATIVE_ROOT = `${PLUGIN_RELATIVE_ROOT}/.runtime`;

interface SemanticRun {
  provider: EmbeddingProviderKind;
  fingerprintKey: string;
  store: VectorStore;
  stopRequested: boolean;
}

interface ApiConfigurationInput {
  baseUrl: string;
  modelId: string;
  dimension: number;
  batchSize: number;
}

const DEFAULT_SETTINGS: HistoricalRecallSettings = {
  contentIndexStatePath: ".obsidian/plugins/content-index-sync/runtime/state.json",
  dailyFolder: "Diary",
  dailyFormat: "YYYY/MM/YY-MM-DD",
  createDailyIfMissing: false,
  excludedFolders: [],
  recommendationCount: 4,
  exposureCooldownDays: 14,
  embeddingProvider: "dashscope-api",
  apiBaseUrl: "",
  apiModelId: "qwen3.7-text-embedding",
  apiEmbeddingDimension: 2560,
  apiBatchSize: 20,
  apiRequestTimeoutMs: 180_000,
  apiAutoSync: true,
  apiSecretId: "historical-recall-dashscope-api-key",
  localModelId: "Qwen/Qwen3-Embedding-4B",
  localEmbeddingDimension: 2560,
  maxTokens: 2048,
  localBatchSize: 2,
  idleSeconds: 600,
  condaCommand: "conda",
  environmentMode: "managed",
  managedEnvironmentPath: `${RUNTIME_RELATIVE_ROOT}/conda-env`,
  customPythonPath: "",
  modelPath: `${RUNTIME_RELATIVE_ROOT}/model/qwen3-embedding-4b-int8`,
  startupDelayMs: 3000,
  changeDebounceMs: 90_000,
  lastSemanticSyncAt: "",
  lastSemanticStatus: "not_initialized",
  codexExportDirectory: `${RUNTIME_RELATIVE_ROOT}/AI-Export`
};

export default class HistoricalRecallPlugin extends Plugin {
  declare settings: HistoricalRecallSettings;
  profiles = new Map<string, NoteProfile>();
  vectors = new Map<string, Float32Array>();
  pendingProfiles: NoteProfile[] = [];
  serviceStatus = "未启动";
  serviceDetail = "";
  selectedPaths = new Set<string>();
  codexSearchQuery = "";
  lastCodexExport: CodexExportResult | null = null;

  private vaultPath = "";
  private runtimeDirectory = "";
  private vectorStore!: VectorStore;
  private eventStore!: EventStore;
  private ledgerStore!: DailyLedgerStore;
  private sidecar = new SemanticSidecar();
  private contentStateWatcher: FSWatcher | null = null;
  private refreshTimer: number | null = null;
  private scheduledGenerateDaily = false;
  private dailyGenerationDueAt: number | null = null;
  private refreshRunning = false;
  private refreshAgain = false;
  private refreshGenerateDaily = false;
  private refreshSyncSemanticChanges = false;
  private refreshWaiters: Array<() => void> = [];
  private semanticRunPromise: Promise<void> | null = null;
  private activeSemanticRun: SemanticRun | null = null;
  private setupRunning = false;
  private initialized = false;
  private suppressModifyPaths = new Set<string>();
  private activePath: string | null = null;
  private activeOpenedAt = 0;
  private statusBar!: HTMLElement;
  private activeVectorFingerprint = "";

  async onload(): Promise<void> {
    await this.loadSettings();
    this.vaultPath = this.getVaultPath();
    this.runtimeDirectory = this.resolveVaultPath(RUNTIME_RELATIVE_ROOT);
    const fingerprint = this.currentVectorFingerprint();
    this.vectorStore = new VectorStore(this.runtimeDirectory, fingerprint);
    this.activeVectorFingerprint = fingerprintKey(fingerprint);
    this.eventStore = new EventStore(this.runtimeDirectory);
    this.ledgerStore = new DailyLedgerStore(this.runtimeDirectory);
    this.vectorStore.load();
    this.eventStore.load();
    this.ledgerStore.load();

    this.statusBar = this.addStatusBarItem();
    this.updateStatus();
    this.registerView(VIEW_TYPE, (leaf) => new HistoricalRecallView(leaf, this));
    this.addRibbonIcon("history", "打开历史回顾", () => void this.openPanel());
    this.addRibbonIcon("brain-circuit", "同步语义索引", () => void this.startSemanticService());

    this.addCommand({ id: "open-recall-panel", name: "打开历史回顾面板", callback: () => void this.openPanel() });
    this.addCommand({ id: "start-semantic-service", name: "同步语义索引", callback: () => void this.startSemanticService() });
    this.addCommand({ id: "stop-semantic-service", name: "停止语义服务", callback: () => void this.stopSemanticService() });
    this.addCommand({ id: "refresh-recall-data", name: "刷新回顾数据", callback: () => void this.refreshAll(true) });
    this.addCommand({ id: "regenerate-today", name: "重新生成今日回顾", callback: () => void this.generateToday(true) });
    this.addCommand({ id: "setup-semantic-environment", name: "安装语义环境和模型", callback: () => void this.setupSemanticEnvironment() });
    this.addCommand({ id: "diagnose-semantic-environment", name: "诊断语义环境", callback: () => void this.diagnoseSemanticEnvironment() });
    this.addCommand({ id: "export-codex-task-package", name: "导出 Codex 任务包", callback: () => this.openCodexExportModal() });
    this.addSettingTab(new HistoricalRecallSettingTab(this.app, this));

    this.registerEvent(this.app.vault.on("create", (file) => this.handleVaultCreate(file)));
    this.registerEvent(this.app.vault.on("modify", (file) => this.handleVaultModify(file)));
    this.registerEvent(this.app.vault.on("delete", (file) => this.handleVaultDelete(file)));
    this.registerEvent(this.app.vault.on("rename", (file, oldPath) => this.handleVaultRename(file, oldPath)));
    this.registerEvent(this.app.workspace.on("file-open", (file) => this.handleFileOpen(file)));

    this.sidecar.on("ready", () => {
      this.serviceStatus = "运行中";
      this.serviceDetail = "模型已加载";
      this.updateStatus();
      this.renderViews();
    });
    this.sidecar.on("idle-timeout", () => {
      this.serviceStatus = "正在卸载";
      this.serviceDetail = "空闲时间已达到设置值";
      this.updateStatus();
      this.renderViews();
    });
    this.sidecar.on("stopped", (result: { error?: Error | null }) => {
      this.serviceStatus = result.error ? "错误" : "未启动";
      this.serviceDetail = result.error?.message ?? "模型已卸载";
      this.updateStatus();
      this.renderViews();
    });
    this.sidecar.on("log", (text: string) => this.appendSemanticLog(text));

    this.watchContentIndexState();
    this.app.workspace.onLayoutReady(() => {
      window.setTimeout(() => void this.initializeRuntime(), this.settings.startupDelayMs);
    });
  }

  onunload(): void {
    this.finishActiveEngagement();
    this.sidecar.terminate();
    this.contentStateWatcher?.close();
    this.contentStateWatcher = null;
    if (this.refreshTimer !== null) window.clearTimeout(this.refreshTimer);
    this.app.workspace.detachLeavesOfType(VIEW_TYPE);
  }

  async loadSettings(): Promise<void> {
    const loaded = (await this.loadData()) as Partial<HistoricalRecallSettings> | null;
    this.settings = { ...DEFAULT_SETTINGS, ...(loaded ?? {}) };
    if (!Array.isArray(this.settings.excludedFolders)) this.settings.excludedFolders = [];
    this.settings.excludedFolders = [...new Set(this.settings.excludedFolders.map(normalizeVaultPath).filter(Boolean))];
  }

  async saveSettings(): Promise<void> {
    await this.saveData(this.settings);
    this.updateStatus();
  }

  async switchEmbeddingProvider(provider: EmbeddingProviderKind): Promise<void> {
    if (provider === this.settings.embeddingProvider) return;
    await this.pauseSemanticWork("正在切换语义提供者");
    this.settings.embeddingProvider = provider;
    await this.saveSettings();
    this.ensureVectorStoreActive();
    this.serviceStatus = "未启动";
    this.serviceDetail = provider === "dashscope-api" ? "API 配置已启用" : "本地模型需要手动启动";
    await this.refreshAll(false);
  }

  async applyApiConfiguration(input: ApiConfigurationInput): Promise<void> {
    this.validateApiConfiguration(input);
    const normalized = {
      baseUrl: input.baseUrl.trim().replace(/\/+$/, ""),
      modelId: input.modelId.trim(),
      dimension: input.dimension,
      batchSize: input.batchSize
    };
    const fingerprintChanged = normalized.baseUrl !== this.settings.apiBaseUrl.trim().replace(/\/+$/, "")
      || normalized.modelId !== this.settings.apiModelId
      || normalized.dimension !== this.settings.apiEmbeddingDimension;
    if (fingerprintChanged) await this.pauseSemanticWork("正在应用新的 API 模型配置");
    this.settings.apiBaseUrl = normalized.baseUrl;
    this.settings.apiModelId = normalized.modelId;
    this.settings.apiEmbeddingDimension = normalized.dimension;
    this.settings.apiBatchSize = normalized.batchSize;
    await this.saveSettings();
    if (this.settings.embeddingProvider === "dashscope-api" && fingerprintChanged) {
      this.ensureVectorStoreActive();
      this.serviceStatus = "未启动";
      this.serviceDetail = "API 模型配置已应用，等待同步";
      await this.refreshAll(false);
    }
  }

  getVectorIndexSummaries(): VectorIndexSummary[] {
    return listVectorIndexes(this.runtimeDirectory, this.activeVectorFingerprint);
  }

  async pruneVectorIndexStorage(directoryName: string): Promise<number> {
    await this.pauseSemanticWork("正在清理孤儿向量文件");
    return pruneOrphanVectors(this.runtimeDirectory, directoryName);
  }

  async deleteVectorIndexStorage(directoryName: string): Promise<void> {
    await this.pauseSemanticWork("正在删除非当前语义索引");
    deleteVectorIndex(this.runtimeDirectory, directoryName, this.activeVectorFingerprint);
  }

  private validateApiConfiguration(input: ApiConfigurationInput): void {
    if (!/^https:\/\//i.test(input.baseUrl.trim())) throw new Error("API 基础 URL 必须使用 HTTPS。");
    if (!input.modelId.trim()) throw new Error("API 模型名称不能为空。");
    if (!Number.isInteger(input.dimension) || input.dimension <= 0) throw new Error("API 向量维度必须是正整数。");
    if (!Number.isInteger(input.batchSize) || input.batchSize < 1 || input.batchSize > 20) {
      throw new Error("API 每批笔记数必须在 1–20 之间。");
    }
  }

  private async pauseSemanticWork(detail: string): Promise<void> {
    const promise = this.semanticRunPromise;
    const run = this.activeSemanticRun;
    if (run) {
      run.stopRequested = true;
      this.serviceStatus = "正在暂停";
      this.serviceDetail = detail;
      this.updateStatus();
      this.renderViews();
      if (run.provider === "local-openvino" && this.sidecar.running) await this.sidecar.stop();
    }
    if (promise) {
      try {
        await promise;
      } catch (error) {
        console.error("Historical Recall semantic run stopped with error", error);
        new Notice(`原语义任务停止时出错：${errorMessage(error)}`, 10_000);
      }
    }
    if (this.sidecar.running) await this.sidecar.stop();
  }

  async openPanel(): Promise<void> {
    let leaf = this.app.workspace.getLeavesOfType(VIEW_TYPE)[0];
    if (!leaf) {
      leaf = this.app.workspace.getRightLeaf(false) ?? this.app.workspace.getLeaf(true);
      await leaf.setViewState({ type: VIEW_TYPE, active: true });
    }
    this.app.workspace.revealLeaf(leaf);
  }

  async refreshAll(generateDaily: boolean, syncSemanticChanges = true): Promise<void> {
    this.refreshGenerateDaily ||= generateDaily;
    this.refreshSyncSemanticChanges ||= syncSemanticChanges;
    if (this.refreshRunning) {
      this.refreshAgain = true;
      await new Promise<void>((resolve) => this.refreshWaiters.push(resolve));
      return;
    }
    this.refreshRunning = true;
    try {
      if (this.semanticRunPromise) await this.semanticRunPromise;
      do {
        this.refreshAgain = false;
        const shouldGenerateDaily = this.refreshGenerateDaily;
        const shouldSyncSemanticChanges = this.refreshSyncSemanticChanges;
        this.refreshGenerateDaily = false;
        this.refreshSyncSemanticChanges = false;
        this.ensureVectorStoreActive();
        const previous = this.profiles;
        const next = await this.scanProfiles();
        this.profiles = new Map(next.map((profile) => [profile.path, profile]));
        const reconciliation = this.vectorStore.reconcile(next);
        this.pendingProfiles = reconciliation.pending;
        this.vectors = this.vectorStore.loadVectors(next);
        this.recordSubstantiveEdits(previous, this.profiles);
        if (shouldSyncSemanticChanges && this.settings.embeddingProvider === "local-openvino" && this.sidecar.running && this.pendingProfiles.length) {
          await this.syncPendingProfiles();
        } else if (shouldSyncSemanticChanges && this.settings.embeddingProvider === "dashscope-api" && this.settings.apiAutoSync && this.pendingProfiles.length) {
          const apiKey = await this.getApiKey();
          if (apiKey) await this.syncPendingProfiles();
        }
        this.updateStatus();
        this.renderViews();
        if (shouldGenerateDaily) await this.generateToday(false);
      } while (this.refreshAgain);
    } catch (error) {
      this.serviceDetail = errorMessage(error);
      console.error("Historical Recall refresh failed", error);
      this.notifySemanticFailure("历史回顾刷新失败", error);
    } finally {
      this.refreshRunning = false;
      this.refreshGenerateDaily = false;
      this.refreshSyncSemanticChanges = false;
      const waiters = this.refreshWaiters.splice(0);
      for (const resolve of waiters) resolve();
    }
  }

  async generateToday(force: boolean): Promise<void> {
    if ((!this.initialized || !this.profiles.size) && !this.refreshRunning) await this.refreshAll(false);
    const now = new Date();
    const date = localDateKey(now);
    let snapshot = this.ledgerStore.value.days[date];
    const expectedPath = dailyRelativePath(this.settings.dailyFolder, this.settings.dailyFormat, now);

    if (!snapshot || force) {
      const items = selectRecommendations({
        profiles: [...this.profiles.values()],
        vectors: this.vectors,
        events: this.eventStore.all(),
        date: now,
        count: this.settings.recommendationCount,
        exposureCooldownDays: this.settings.exposureCooldownDays,
        currentDailyPath: expectedPath
      });
      snapshot = {
        date,
        generatedAt: new Date().toISOString(),
        items,
        written: false,
        filePath: expectedPath,
        fileCtime: null,
        awaitingRecreation: false
      };
      this.ledgerStore.value.days[date] = snapshot;
      for (const item of items) {
        this.eventStore.append({
          type: "exposed",
          path: item.path,
          dailyDate: date,
          lane: item.lane,
          importance: item.importance
        });
      }
      this.ledgerStore.save();
    }

    const dailyFile = await this.findOrCreateDailyFile(now, snapshot.filePath);
    if (dailyFile) await this.writeSnapshotToDaily(dailyFile, snapshot, force);
    this.renderViews();
  }

  async startSemanticService(): Promise<void> {
    if (this.settings.embeddingProvider === "dashscope-api") {
      try {
        await this.refreshAll(false, false);
        await this.syncPendingProfiles();
      } catch (error) {
        this.serviceStatus = "错误";
        this.serviceDetail = errorMessage(error);
        this.updateStatus();
        this.renderViews();
        this.notifySemanticFailure("API 语义同步失败", error);
      }
      return;
    }
    if (this.sidecar.running) {
      new Notice("语义服务已经在运行。", 4000);
      return;
    }
    try {
      await this.refreshAll(false, false);
      if (!this.pendingProfiles.length) {
        await this.syncPendingProfiles();
        return;
      }
      const pythonPath = this.resolvePythonPath();
      const modelPath = this.resolveVaultPath(this.settings.modelPath);
      this.assertSemanticRuntimeReady(pythonPath, modelPath);
      this.serviceStatus = "正在加载";
      this.serviceDetail = this.settings.localModelId;
      this.updateStatus();
      this.renderViews();
      await this.sidecar.start({
        pythonPath,
        scriptPath: this.resolveVaultPath(`${PLUGIN_RELATIVE_ROOT}/sidecar/semantic_service.py`),
        modelPath,
        vectorDirectory: this.vectorStore.storeDirectory,
        idleSeconds: this.settings.idleSeconds,
        maxTokens: this.settings.maxTokens,
        batchSize: this.settings.localBatchSize,
        dimension: this.settings.localEmbeddingDimension
      });
      await this.syncPendingProfiles();
    } catch (error) {
      this.serviceStatus = "错误";
      this.serviceDetail = errorMessage(error);
      this.updateStatus();
      this.renderViews();
      new Notice(`语义服务启动失败：${errorMessage(error)}`, 12_000);
    }
  }

  async stopSemanticService(): Promise<void> {
    const run = this.activeSemanticRun;
    if (run) {
      run.stopRequested = true;
      this.serviceStatus = "正在暂停";
      this.serviceDetail = run.provider === "dashscope-api"
        ? "当前 API 批次完成后暂停，已完成批次不会回滚"
        : "当前本地批次完成后停止侧车，已完成批次不会回滚";
      this.updateStatus();
      this.renderViews();
      if (run.provider === "local-openvino" && this.sidecar.running) await this.sidecar.stop();
      return;
    }
    if (this.sidecar.running) {
      await this.sidecar.stop();
      return;
    }
    this.serviceStatus = "未启动";
    this.serviceDetail = "没有正在运行的语义任务";
    this.updateStatus();
    this.renderViews();
  }

  async syncPendingProfiles(): Promise<void> {
    if (this.semanticRunPromise) return this.semanticRunPromise;
    const promise = this.runSemanticSync();
    this.semanticRunPromise = promise;
    try {
      await promise;
    } finally {
      if (this.semanticRunPromise === promise) this.semanticRunPromise = null;
    }
  }

  private async runSemanticSync(): Promise<void> {
    this.ensureVectorStoreActive();
    const providerKind = this.settings.embeddingProvider;
    const local = providerKind === "local-openvino";
    const runStore = this.vectorStore;
    const runFingerprintKey = runStore.key;
    const reconciliation = runStore.reconcile([...this.profiles.values()]);
    this.pendingProfiles = reconciliation.pending;
    if (!this.pendingProfiles.length) {
      this.serviceStatus = local && this.sidecar.running ? "运行中" : "已同步";
      this.serviceDetail = "语义索引已是最新，没有待处理笔记";
      this.updateStatus();
      this.renderViews();
      new Notice("语义索引已是最新：没有新增或需要更新的笔记。", 6000);
      return;
    }
    if (local && !this.sidecar.running) throw new Error("本地语义服务尚未启动。");
    const apiKey = local ? "" : await this.getApiKey();
    const provider = local ? null : new DashScopeEmbeddingProvider({
      baseUrl: this.settings.apiBaseUrl,
      modelId: this.settings.apiModelId,
      dimension: this.settings.apiEmbeddingDimension,
      batchSize: this.settings.apiBatchSize,
      timeoutMs: this.settings.apiRequestTimeoutMs,
      apiKey,
      requester: requestUrl
    });
    if (provider && fingerprintKey(provider.fingerprint) !== runFingerprintKey) {
      throw new Error("API 提供者指纹与当前向量存储不一致，已拒绝启动同步。");
    }
    const run: SemanticRun = {
      provider: providerKind,
      fingerprintKey: runFingerprintKey,
      store: runStore,
      stopRequested: false
    };
    this.activeSemanticRun = run;
    const initial = this.pendingProfiles.length;
    const newCount = reconciliation.newCount;
    const changedCount = reconciliation.changedCount;
    let appliedTotal = 0;
    let progressNotice: Notice | null = null;
    try {
      this.serviceStatus = "正在同步";
      this.serviceDetail = formatSemanticSyncProgress(0, initial, newCount, changedCount);
      this.updateStatus();
      this.renderViews();
      progressNotice = new Notice(this.serviceDetail, 0);
      while (this.pendingProfiles.length) {
        if (local && !this.sidecar.running) throw new Error("本地语义服务在队列完成前停止。");
        const size = local ? this.settings.localBatchSize : provider!.batchSize;
        const batch = this.pendingProfiles.slice(0, size);
        const items: SidecarEncodeItem[] = batch.map((profile) => ({
          path: profile.path,
          semanticHash: profile.semanticHash,
          text: profile.semanticText
        }));
        const applied = local
          ? run.store.applyResults(await this.sidecar.encode(items), items, this.profiles, run.fingerprintKey)
          : run.store.applyVectors(await provider!.encode(items), items, this.profiles, run.fingerprintKey);
        if (applied !== batch.length) {
          throw new Error(`本批计划写入 ${batch.length} 篇，实际写入 ${applied} 篇。`);
        }
        appliedTotal += applied;
        if (this.activeVectorFingerprint !== run.fingerprintKey) {
          throw new Error("同步期间活动模型指纹发生变化，已拒绝继续写入。");
        }
        this.vectors = run.store.loadVectors([...this.profiles.values()]);
        this.pendingProfiles = run.store.reconcile([...this.profiles.values()]).pending;
        this.serviceDetail = formatSemanticSyncProgress(appliedTotal, initial, newCount, changedCount);
        progressNotice.setMessage(this.serviceDetail);
        this.appendSemanticLog(`semantic_batch provider=${run.provider} applied=${applied} total=${appliedTotal} pending=${this.pendingProfiles.length} new=${newCount} changed=${changedCount}\n`);
        this.updateStatus();
        this.renderViews();
        if (run.stopRequested) break;
      }
      if (this.pendingProfiles.length) {
        this.settings.lastSemanticStatus = "paused";
        await this.saveSettings();
        this.serviceStatus = "已暂停";
        this.serviceDetail = `已完成 ${appliedTotal}/${initial}，剩余 ${this.pendingProfiles.length} 篇`;
        progressNotice.hide();
        progressNotice = null;
        new Notice(`语义索引同步已暂停：已完成 ${appliedTotal}/${initial}，剩余 ${this.pendingProfiles.length} 篇。`, 8000);
        return;
      }
      this.settings.lastSemanticSyncAt = new Date().toISOString();
      this.settings.lastSemanticStatus = "ok";
      await this.saveSettings();
      this.serviceStatus = local ? "运行中" : "已同步";
      this.serviceDetail = `本次更新 ${appliedTotal} 篇，剩余 ${this.pendingProfiles.length} 篇`;
      this.appendSemanticLog(`semantic_sync provider=${run.provider} applied=${appliedTotal} pending=${this.pendingProfiles.length} new=${newCount} changed=${changedCount}\n`);
      progressNotice.hide();
      progressNotice = null;
      new Notice(`语义索引同步完成：新增 ${newCount} 篇，更新 ${changedCount} 篇，共写入 ${appliedTotal} 篇。`, 8000);
    } catch (error) {
      this.settings.lastSemanticStatus = "error";
      await this.saveSettings();
      this.serviceStatus = "错误";
      this.serviceDetail = errorMessage(error);
      if (error instanceof EmbeddingApiError) {
        this.appendSemanticLog(
          `semantic_error provider=${run.provider} kind=${error.kind} status=${error.status ?? "none"} code=${logToken(error.code)} request_id=${logToken(error.requestId)} pending=${this.pendingProfiles.length}\n`
        );
      }
      throw error;
    } finally {
      progressNotice?.hide();
      if (this.activeSemanticRun === run) this.activeSemanticRun = null;
      this.updateStatus();
      this.renderViews();
    }
  }

  async setupSemanticEnvironment(): Promise<void> {
    if (this.setupRunning) {
      new Notice("语义环境安装正在运行。", 4000);
      return;
    }
    if (this.settings.environmentMode !== "managed") {
      new Notice("当前使用自定义环境；请在设置中填写 Python 路径后运行诊断。", 7000);
      return;
    }
    this.setupRunning = true;
    this.serviceStatus = "正在安装";
    this.serviceDetail = "准备独立 Conda 环境";
    this.updateStatus();
    this.renderViews();
    const envPath = this.resolveVaultPath(this.settings.managedEnvironmentPath);
    const pythonPath = managedPythonPath(envPath);
    const pluginRoot = this.resolveVaultPath(PLUGIN_RELATIVE_ROOT);
    try {
      if (!fs.existsSync(pythonPath)) {
        await this.runSetupStep(this.settings.condaCommand, ["create", "--yes", "--prefix", envPath, "python=3.11", "pip"], pluginRoot);
      }
      await this.runSetupStep(
        pythonPath,
        ["-m", "pip", "install", "--upgrade", "-r", this.resolveVaultPath(`${PLUGIN_RELATIVE_ROOT}/sidecar/requirements.txt`)],
        pluginRoot
      );
      const modelPath = this.resolveVaultPath(this.settings.modelPath);
      await this.runSetupStep(
        pythonPath,
        [
          this.resolveVaultPath(`${PLUGIN_RELATIVE_ROOT}/sidecar/semantic_service.py`),
          "prepare-model",
          "--model-id",
          this.settings.localModelId,
          "--output",
          modelPath,
          "--cache-dir",
          this.resolveVaultPath(`${RUNTIME_RELATIVE_ROOT}/huggingface-cache`)
        ],
        pluginRoot
      );
      if (this.settings.embeddingProvider === "local-openvino") {
        this.ensureVectorStoreActive();
        await this.refreshAll(false);
      }
      this.serviceStatus = "未启动";
      this.serviceDetail = "语义环境和 INT8 模型已准备";
      new Notice("语义环境和 Qwen3-Embedding-4B INT8 模型已准备。", 7000);
    } catch (error) {
      this.serviceStatus = "安装失败";
      this.serviceDetail = errorMessage(error);
      new Notice(`语义环境安装失败：${errorMessage(error)}`, 15_000);
    } finally {
      this.setupRunning = false;
      this.updateStatus();
      this.renderViews();
    }
  }

  async diagnoseSemanticEnvironment(): Promise<void> {
    try {
      const pythonPath = this.resolvePythonPath();
      const result = await runProcess(
        pythonPath,
        [
          this.resolveVaultPath(`${PLUGIN_RELATIVE_ROOT}/sidecar/semantic_service.py`),
          "doctor",
          "--model-path",
          this.resolveVaultPath(this.settings.modelPath)
        ],
        this.resolveVaultPath(PLUGIN_RELATIVE_ROOT),
        (text) => this.appendSemanticLog(text)
      );
      new DiagnosticModal(this.app, "语义环境诊断", `${result.stdout}\n${result.stderr}`.trim(), result.code === 0).open();
    } catch (error) {
      new Notice(`语义环境诊断失败：${errorMessage(error)}`, 10_000);
    }
  }

  confirmRebuildVectors(): void {
    new ConfirmActionModal(
      this.app,
      "重建语义索引",
      "现有向量目录会移动到带时间戳的备份目录，所有有效笔记将重新进入待处理队列。模型只会在之后手动启动语义服务时加载。",
      "确认重建",
      async () => {
        await this.pauseSemanticWork("正在重建当前语义索引");
        this.ensureVectorStoreActive();
        const backup = this.vectorStore.resetExplicitly();
        await this.refreshAll(false);
        new Notice(backup ? `现有向量已备份到 ${backup}` : "语义索引已重置。", 9000);
      }
    ).open();
  }

  confirmRepairSemanticEnvironment(): void {
    new ConfirmActionModal(
      this.app,
      "修复语义环境和模型",
      "现有模型目录会移动到带时间戳的备份目录，然后重新检查独立 Conda 环境、依赖并导出 Qwen3-Embedding-4B INT8 模型。",
      "确认修复",
      async () => {
        await this.pauseSemanticWork("正在修复本地语义模型");
        const modelPath = this.resolveVaultPath(this.settings.modelPath);
        if (fs.existsSync(modelPath)) {
          const backup = `${modelPath}.backup-${new Date().toISOString().replace(/[:.]/g, "-")}`;
          fs.renameSync(modelPath, backup);
          this.appendSemanticLog(`model_backup: ${backup}\n`);
        }
        await this.setupSemanticEnvironment();
      }
    ).open();
  }

  async recordFeedback(item: Recommendation, feedback: FeedbackValue): Promise<void> {
    this.eventStore.append({ type: "feedback", path: item.path, lane: item.lane, feedback });
    this.renderViews();
  }

  async recordCustomSnooze(item: Recommendation): Promise<void> {
    new CustomSnoozeModal(this.app, async (days) => {
      this.eventStore.append({ type: "feedback", path: item.path, lane: item.lane, feedback: "snooze-custom", value: days });
      this.renderViews();
    }).open();
  }

  restoreOutdated(notePath: string): void {
    this.eventStore.append({ type: "feedback", path: notePath, feedback: "restore" });
    this.renderViews();
  }

  getTodaySnapshot(): DailySnapshot | null {
    return this.ledgerStore.value.days[localDateKey(new Date())] ?? null;
  }

  getRecentSnapshots(): DailySnapshot[] {
    return Object.values(this.ledgerStore.value.days).sort((a, b) => b.date.localeCompare(a.date)).slice(0, 14);
  }

  getOutdatedItems(): Array<{ path: string; title: string }> {
    const state = new Map<string, boolean>();
    for (const event of this.eventStore.all()) {
      if (event.type !== "feedback") continue;
      if (event.feedback === "outdated") state.set(event.path, true);
      if (event.feedback === "restore") state.set(event.path, false);
    }
    return [...state.entries()].filter(([, outdated]) => outdated).map(([notePath]) => ({
      path: notePath,
      title: this.profiles.get(notePath)?.title ?? notePath.replace(/\.md$/i, "").split("/").pop() ?? notePath
    }));
  }

  async openNote(notePath: string): Promise<void> {
    await this.app.workspace.openLinkText(notePath, "", false);
  }

  toggleCodexSelection(notePath: string, selected: boolean): void {
    if (selected) this.selectedPaths.add(notePath);
    else this.selectedPaths.delete(notePath);
    this.renderViews();
  }

  selectTodayForCodex(): void {
    for (const item of this.getTodaySnapshot()?.items ?? []) this.selectedPaths.add(item.path);
    this.renderViews();
  }

  clearCodexSelection(): void {
    this.selectedPaths.clear();
    this.renderViews();
  }

  getCodexSearchResults(): NoteProfile[] {
    const query = this.codexSearchQuery.trim().toLocaleLowerCase();
    if (!query) return [];
    const terms = query.split(/\s+/).filter(Boolean);
    return [...this.profiles.values()]
      .filter((profile) => {
        const haystack = [profile.title, profile.path, profile.summary, profile.tags.join(" ")].join("\n").toLocaleLowerCase();
        return terms.every((term) => haystack.includes(term));
      })
      .sort((a, b) => Number(b.title.toLocaleLowerCase().includes(query)) - Number(a.title.toLocaleLowerCase().includes(query)) || a.title.localeCompare(b.title))
      .slice(0, 30);
  }

  openCodexExportModal(): void {
    const profiles = [...this.selectedPaths]
      .map((notePath) => this.profiles.get(notePath))
      .filter((profile): profile is NoteProfile => Boolean(profile));
    if (!profiles.length) {
      new Notice("请先在历史回顾卡片中选择至少一篇笔记。", 6000);
      return;
    }
    new CodexExportModal(this.app, profiles, async (templateId, objective) => {
      await this.exportCodexTaskPackage(profiles, templateId, objective);
    }).open();
  }

  async copyLastCodexPrompt(full: boolean): Promise<void> {
    if (!this.lastCodexExport) throw new Error("本次会话还没有生成 Codex 任务包。");
    await navigator.clipboard.writeText(full ? this.lastCodexExport.fullContext : this.lastCodexExport.concisePrompt);
    new Notice(full ? "完整上下文已复制。" : "Codex 精简提示词已复制。", 5000);
  }

  async saveApiKey(value: string): Promise<void> {
    const storage = this.getSecretStorage();
    await Promise.resolve(storage.setSecret(this.settings.apiSecretId, value.trim()));
  }

  async getApiKey(): Promise<string> {
    const storage = this.getSecretStorage();
    return String(await Promise.resolve(storage.getSecret(this.settings.apiSecretId)) ?? "").trim();
  }

  async testApiConnection(): Promise<void> {
    try {
      const provider = new DashScopeEmbeddingProvider({
        baseUrl: this.settings.apiBaseUrl,
        modelId: this.settings.apiModelId,
        dimension: this.settings.apiEmbeddingDimension,
        batchSize: this.settings.apiBatchSize,
        timeoutMs: this.settings.apiRequestTimeoutMs,
        apiKey: await this.getApiKey(),
        requester: requestUrl
      });
      const result = await provider.encode([{ path: "doctor.md", semanticHash: "doctor", text: "Historical note semantic index connection test." }]);
      if (result[0]?.vector.length !== this.settings.apiEmbeddingDimension) throw new Error("测试向量维度不匹配。");
      new Notice(`API 连接通过：${result[0].vector.length} 维。`, 7000);
    } catch (error) {
      this.notifySemanticFailure("API 连接失败", error, false);
    }
  }

  private async exportCodexTaskPackage(
    profiles: NoteProfile[],
    templateId: CodexTaskTemplateId,
    objective: string
  ): Promise<void> {
    const sources = [];
    for (const profile of profiles) {
      if (isPathExcluded(profile.path, this.settings.excludedFolders)) {
        throw new Error(`选中范围包含排除目录：${profile.path}`);
      }
      const file = this.app.vault.getAbstractFileByPath(profile.path);
      if (!(file instanceof TFile)) throw new Error(`原始笔记不存在：${profile.path}`);
      sources.push({ profile, content: await this.app.vault.cachedRead(file) });
    }
    this.lastCodexExport = createCodexTaskPackage({
      vaultRoot: this.vaultPath,
      exportRoot: this.resolveVaultPath(this.settings.codexExportDirectory),
      templateId,
      objective,
      excludedFolders: [...this.settings.excludedFolders],
      sources
    });
    await navigator.clipboard.writeText(this.lastCodexExport.concisePrompt);
    this.renderViews();
    new DiagnosticModal(
      this.app,
      "Codex 任务包已生成",
      `TASK.md: ${this.lastCodexExport.taskPath}\nCONTEXT.md: ${this.lastCodexExport.contextPath}\nmanifest.json: ${this.lastCodexExport.manifestPath}\n\n精简 Codex 提示词已复制到剪贴板。`,
      true
    ).open();
  }

  private async initializeRuntime(): Promise<void> {
    this.initialized = true;
    await this.refreshAll(true);
    await this.openPanel();
  }

  private getVaultPath(): string {
    const adapter = this.app.vault.adapter as { getBasePath?: () => string };
    if (typeof adapter.getBasePath !== "function") throw new Error("Historical Recall 仅支持 Obsidian 桌面端文件系统仓库。");
    return adapter.getBasePath();
  }

  private resolveVaultPath(value: string): string {
    return path.isAbsolute(value) ? value : path.join(this.vaultPath, ...normalizeVaultPath(value).split("/"));
  }

  private currentVectorFingerprint(): VectorFingerprint {
    if (this.settings.embeddingProvider === "dashscope-api") {
      return {
        provider: "dashscope-api",
        modelId: this.settings.apiModelId.trim(),
        dimension: this.settings.apiEmbeddingDimension,
        endpoint: this.settings.apiBaseUrl.trim().replace(/\/+$/, ""),
        inputSchemaVersion: SEMANTIC_INPUT_SCHEMA_VERSION,
        maxTokens: null,
        modelRevision: "api-managed",
        textType: "document",
        normalization: "l2-v1"
      };
    }
    return {
      provider: "local-openvino",
      modelId: this.settings.localModelId.trim(),
      dimension: this.settings.localEmbeddingDimension,
      endpoint: normalizeVaultPath(this.settings.modelPath),
      inputSchemaVersion: SEMANTIC_INPUT_SCHEMA_VERSION,
      maxTokens: this.settings.maxTokens,
      modelRevision: this.localModelRevision(),
      textType: "document",
      normalization: "l2-v1"
    };
  }

  private localModelRevision(): string {
    const modelPath = this.resolveVaultPath(this.settings.modelPath);
    const metadataPath = path.join(modelPath, "historical-recall-model.json");
    if (fs.existsSync(metadataPath)) {
      const metadata = JSON.parse(fs.readFileSync(metadataPath, "utf8")) as {
        model_id?: string;
        source_revision?: string;
        weight_format?: string;
        task?: string;
      };
      return [metadata.model_id, metadata.source_revision, metadata.weight_format, metadata.task]
        .map((value) => String(value ?? "").trim())
        .join(":");
    }
    const xmlPath = path.join(modelPath, "openvino_model.xml");
    if (!fs.existsSync(xmlPath)) return "model-missing";
    const stat = fs.statSync(xmlPath);
    return `legacy-unpinned:${stat.size}:${Math.trunc(stat.mtimeMs)}`;
  }

  private ensureVectorStoreActive(): void {
    const fingerprint = this.currentVectorFingerprint();
    const key = fingerprintKey(fingerprint);
    if (key === this.activeVectorFingerprint) return;
    this.vectorStore = new VectorStore(this.runtimeDirectory, fingerprint);
    this.vectorStore.load();
    this.activeVectorFingerprint = key;
    this.vectors = new Map();
    this.pendingProfiles = [];
  }

  private getSecretStorage(): {
    getSecret: (key: string) => string | null | Promise<string | null>;
    setSecret: (key: string, value: string) => void | Promise<void>;
  } {
    const storage = (this.app as App & { secretStorage?: unknown }).secretStorage as {
      getSecret?: (key: string) => string | null | Promise<string | null>;
      setSecret?: (key: string, value: string) => void | Promise<void>;
    } | undefined;
    if (!storage?.getSecret || !storage.setSecret) {
      throw new Error("当前 Obsidian 版本不提供 SecretStorage；请升级 Obsidian 后再配置 API 密钥。");
    }
    return storage as {
      getSecret: (key: string) => string | null | Promise<string | null>;
      setSecret: (key: string, value: string) => void | Promise<void>;
    };
  }

  private resolvePythonPath(): string {
    if (this.settings.environmentMode === "custom") {
      if (!this.settings.customPythonPath.trim()) throw new Error("尚未设置自定义 Python 路径。");
      return this.resolveVaultPath(this.settings.customPythonPath.trim());
    }
    return managedPythonPath(this.resolveVaultPath(this.settings.managedEnvironmentPath));
  }

  private assertSemanticRuntimeReady(pythonPath: string, modelPath: string): void {
    if (!fs.existsSync(pythonPath)) throw new Error("独立 Conda 环境尚未安装。请先运行“安装语义环境和模型”。");
    if (!fs.existsSync(path.join(modelPath, "openvino_model.xml"))) {
      throw new Error("Qwen3-Embedding-4B INT8 OpenVINO 模型尚未准备。请先运行安装命令。");
    }
  }

  private async runSetupStep(command: string, args: string[], cwd: string): Promise<void> {
    this.appendSemanticLog(`\n$ ${command} ${args.map(quoteForLog).join(" ")}\n`);
    const result = await runProcess(command, args, cwd, (text) => {
      this.serviceDetail = text.trim().split(/\r?\n/).pop()?.slice(0, 120) ?? "正在安装";
      this.appendSemanticLog(text);
      this.renderViews();
    });
    if (result.code !== 0) throw new Error(`${path.basename(command)} 退出代码 ${result.code}。详情见 semantic-service.log。`);
  }

  private async scanProfiles(): Promise<NoteProfile[]> {
    const contentState = this.readContentIndexState();
    const files = this.app.vault.getMarkdownFiles().filter((file) =>
      file.name !== "内容索引.md" && !isPathExcluded(file.path, this.settings.excludedFolders)
    );
    const profiles: NoteProfile[] = [];
    for (const file of files) {
      const content = await this.app.vault.cachedRead(file);
      const cache = this.app.metadataCache.getFileCache(file);
      const frontmatter = (cache?.frontmatter ?? {}) as Record<string, unknown>;
      const indexEntry = contentState.files?.[normalizeVaultPath(file.path)];
      if (indexEntry?.file_status && indexEntry.file_status !== "present") continue;
      const fullMeaningfulBody = extractCompleteMeaningfulBody(content);
      const temporarySummary = !isUsableIndexSummary(indexEntry?.summary, indexEntry?.summary_status);
      const summary = temporarySummary
        ? (extractMeaningfulBody(content, 1000) || `${indexEntry?.title ?? file.basename}（暂无有效正文摘要）`)
        : String(indexEntry?.summary).trim();
      const tags = collectTags(frontmatter.tags, cache?.tags?.map((tag) => tag.tag));
      const base = {
        path: normalizeVaultPath(file.path),
        title: indexEntry?.title?.trim() || file.basename,
        summary,
        summaryStatus: indexEntry?.summary_status ?? "temporary",
        temporarySummary,
        importance: parseImportance(frontmatter.importance),
        contentRole: stringValue(frontmatter.content_role),
        sourceType: stringValue(frontmatter.source_type),
        tags,
        topLevel: normalizeVaultPath(file.path).split("/")[0] ?? "",
        reliableDate: parseReliableDate(file.path, frontmatter["created time"] ?? frontmatter.created ?? frontmatter.date),
        createdAt: file.stat.ctime,
        modifiedAt: file.stat.mtime,
        meaningful: fullMeaningfulBody.length > 0 || !temporarySummary
      };
      const bodyExcerpt = buildSemanticExcerpt(fullMeaningfulBody, temporarySummary);
      const semanticText = buildSemanticText(base, bodyExcerpt);
      const hashes = buildProfileHashes(semanticText, fullMeaningfulBody);
      profiles.push({ ...base, ...hashes, semanticText });
    }
    return profiles;
  }

  private readContentIndexState(): ContentIndexState {
    const statePath = this.resolveVaultPath(this.settings.contentIndexStatePath);
    if (!fs.existsSync(statePath)) throw new Error(`内容索引状态不存在：${this.settings.contentIndexStatePath}`);
    const parsed = JSON.parse(fs.readFileSync(statePath, "utf8")) as ContentIndexState;
    if (!parsed.files || typeof parsed.files !== "object") throw new Error("内容索引 state.json 缺少 files 对象。");
    const normalized: Record<string, ContentIndexFileState> = {};
    for (const [filePath, value] of Object.entries(parsed.files)) normalized[normalizeVaultPath(filePath)] = value;
    return { ...parsed, files: normalized };
  }

  private watchContentIndexState(): void {
    const statePath = this.resolveVaultPath(this.settings.contentIndexStatePath);
    if (!fs.existsSync(statePath)) return;
    this.contentStateWatcher?.close();
    const stateDirectory = path.dirname(statePath);
    const stateName = path.basename(statePath).toLocaleLowerCase();
    this.contentStateWatcher = fs.watch(stateDirectory, { persistent: false }, (_event, fileName) => {
      if (fileName && fileName.toString().toLocaleLowerCase() === stateName) this.scheduleRefresh(1500, true);
    });
    this.register(() => this.contentStateWatcher?.close());
  }

  private scheduleRefresh(delay: number, generateDaily: boolean): void {
    const schedule = coalesceDailyRefreshSchedule(this.dailyGenerationDueAt, Date.now(), delay, generateDaily);
    this.dailyGenerationDueAt = schedule.dailyGenerationDueAt;
    this.scheduledGenerateDaily ||= generateDaily;
    if (this.refreshTimer !== null) window.clearTimeout(this.refreshTimer);
    this.refreshTimer = window.setTimeout(() => {
      this.refreshTimer = null;
      this.dailyGenerationDueAt = null;
      const shouldGenerateDaily = this.scheduledGenerateDaily;
      this.scheduledGenerateDaily = false;
      void this.refreshAll(shouldGenerateDaily);
    }, Math.max(0, schedule.dueAt - Date.now()));
  }

  private handleVaultCreate(file: TAbstractFile): void {
    if (!(file instanceof TFile) || file.extension !== "md") return;
    this.scheduleRefresh(2500, true);
  }

  private handleVaultModify(file: TAbstractFile): void {
    if (!(file instanceof TFile) || file.extension !== "md") return;
    if (this.suppressModifyPaths.delete(file.path)) return;
    this.scheduleRefresh(this.settings.changeDebounceMs, false);
  }

  private handleVaultDelete(file: TAbstractFile): void {
    if (!(file instanceof TFile) || file.extension !== "md") return;
    const today = localDateKey(new Date());
    const snapshot = this.ledgerStore.value.days[today];
    let restoreDaily = false;
    if (snapshot && normalizeVaultPath(snapshot.filePath) === normalizeVaultPath(file.path)) {
      snapshot.awaitingRecreation = true;
      snapshot.fileCtime = null;
      this.ledgerStore.save();
      restoreDaily = true;
    }
    this.scheduleRefresh(1000, restoreDaily);
  }

  private handleVaultRename(file: TAbstractFile, _oldPath: string): void {
    if (file instanceof TFile && file.extension === "md") this.scheduleRefresh(1000, true);
  }

  private handleFileOpen(file: TFile | null): void {
    this.finishActiveEngagement();
    if (!file) return;
    this.activePath = normalizeVaultPath(file.path);
    this.activeOpenedAt = Date.now();
    const appeared = Object.values(this.ledgerStore.value.days).some((snapshot) => snapshot.items.some((item) => item.path === this.activePath));
    if (appeared) this.eventStore.append({ type: "opened", path: this.activePath });
  }

  private finishActiveEngagement(): void {
    if (!this.activePath || !this.activeOpenedAt) return;
    const seconds = Math.round((Date.now() - this.activeOpenedAt) / 1000);
    if (seconds >= 45) this.eventStore.append({ type: "engaged", path: this.activePath, value: Math.min(seconds, 1800) });
    this.activePath = null;
    this.activeOpenedAt = 0;
  }

  private recordSubstantiveEdits(previous: Map<string, NoteProfile>, next: Map<string, NoteProfile>): void {
    if (!previous.size) return;
    for (const [notePath, profile] of next) {
      const old = previous.get(notePath);
      if (old && old.contentHash !== profile.contentHash && profile.meaningful) {
        this.eventStore.append({ type: "edited", path: notePath });
      }
    }
  }

  private async findOrCreateDailyFile(date: Date, expectedPath: string): Promise<TFile | null> {
    const exact = this.app.vault.getAbstractFileByPath(expectedPath);
    if (exact instanceof TFile) return exact;
    const expectedName = expectedPath.split("/").pop()?.replace(/\.md$/i, "") ?? "";
    const folder = normalizeVaultPath(expectedPath).split("/").slice(0, -1).join("/");
    const alternate = this.app.vault.getMarkdownFiles().find((file) => {
      const parent = normalizeVaultPath(file.path).split("/").slice(0, -1).join("/");
      return parent === folder && (file.basename === expectedName || file.basename.startsWith(`${expectedName} - `));
    });
    if (alternate) return alternate;
    if (!this.settings.createDailyIfMissing) return null;
    await ensureVaultFolder(this.app, folder);
    return this.app.vault.create(expectedPath, `${RECALL_ANCHOR}\n`);
  }

  private async writeSnapshotToDaily(file: TFile, snapshot: DailySnapshot, force: boolean): Promise<void> {
    const content = await this.app.vault.read(file);
    const decision = dailyWriteDecision(snapshot, hasRecallBlock(content), file.stat.ctime, force);
    if (decision === "respect-manual-removal") return;
    if (decision === "already-present") {
      snapshot.written = true;
      snapshot.filePath = file.path;
      snapshot.fileCtime = file.stat.ctime;
      snapshot.awaitingRecreation = false;
      this.ledgerStore.save();
      return;
    }
    const links = new Map<string, string>();
    for (const item of snapshot.items) {
      const target = this.app.vault.getAbstractFileByPath(item.path);
      if (target instanceof TFile) links.set(item.path, this.app.fileManager.generateMarkdownLink(target, file.path));
    }
    const block = renderRecallBlock(snapshot, links);
    const updated = upsertRecallBlock(content, block, force);
    if (updated !== content) {
      this.suppressModifyPaths.add(file.path);
      await this.app.vault.modify(file, updated);
    }
    const refreshed = this.app.vault.getAbstractFileByPath(file.path);
    snapshot.written = true;
    snapshot.filePath = file.path;
    snapshot.fileCtime = refreshed instanceof TFile ? refreshed.stat.ctime : file.stat.ctime;
    snapshot.awaitingRecreation = false;
    this.ledgerStore.save();
  }

  private appendSemanticLog(text: string): void {
    const logPath = path.join(this.runtimeDirectory, "semantic-service.log");
    fs.mkdirSync(path.dirname(logPath), { recursive: true });
    fs.appendFileSync(logPath, text, "utf8");
  }

  private notifySemanticFailure(title: string, error: unknown, includeQueueState = true): void {
    const queueState = error instanceof EmbeddingApiError && includeQueueState && this.pendingProfiles.length
      ? ` 当前仍有 ${this.pendingProfiles.length} 篇待处理；已完成批次已经保存，修复后重新同步会继续。`
      : "";
    const duration = error instanceof EmbeddingApiError && error.kind === "quota-exhausted" ? 0 : 15_000;
    new Notice(`${title}：${errorMessage(error)}${queueState}`, duration);
  }

  private updateStatus(): void {
    if (!this.statusBar) return;
    this.statusBar.setText(`历史回顾：${this.serviceStatus}｜待处理 ${this.pendingProfiles.length}`);
    this.statusBar.setAttribute("aria-label", this.serviceDetail);
  }

  private renderViews(): void {
    for (const leaf of this.app.workspace.getLeavesOfType(VIEW_TYPE)) {
      const view = leaf.view;
      if (view instanceof HistoricalRecallView) view.render();
    }
  }
}

class HistoricalRecallView extends ItemView {
  constructor(leaf: WorkspaceLeaf, private readonly plugin: HistoricalRecallPlugin) {
    super(leaf);
  }

  getViewType(): string { return VIEW_TYPE; }
  getDisplayText(): string { return "历史回顾"; }
  getIcon(): string { return "history"; }

  async onOpen(): Promise<void> { this.render(); }

  render(): void {
    const container = this.containerEl.children[1] as HTMLElement;
    container.empty();
    container.addClass("historical-recall-view");
    container.createEl("h2", { text: "历史回顾" });

    const status = container.createDiv({ cls: "historical-recall-status" });
    status.createEl("strong", { text: this.plugin.serviceStatus });
    status.createSpan({ text: ` · 待处理 ${this.plugin.pendingProfiles.length} · 有效向量 ${this.plugin.vectors.size}` });
    if (this.plugin.serviceDetail) status.createEl("div", { text: this.plugin.serviceDetail, cls: "historical-recall-muted" });
    const actions = container.createDiv({ cls: "historical-recall-actions" });
    const start = actions.createEl("button", {
      text: this.plugin.settings.embeddingProvider === "dashscope-api" ? "同步 API 语义索引" : "启动本地语义服务"
    });
    start.disabled = this.plugin.serviceStatus === "正在加载" || this.plugin.serviceStatus === "正在同步" || this.plugin.serviceStatus === "正在安装";
    start.onclick = () => void this.plugin.startSemanticService();
    actions.createEl("button", { text: "停止" }).onclick = () => void this.plugin.stopSemanticService();
    actions.createEl("button", { text: "刷新" }).onclick = () => void this.plugin.refreshAll(true);

    const snapshot = this.plugin.getTodaySnapshot();
    const titleRow = container.createDiv({ cls: "historical-recall-heading-row" });
    titleRow.createEl("h3", { text: "今日 4 篇" });
    titleRow.createEl("button", { text: "重新生成" }).onclick = () => void this.plugin.generateToday(true);
    if (!snapshot) {
      container.createEl("p", { text: "今日回顾尚未生成。", cls: "historical-recall-muted" });
    } else if (!snapshot.items.length) {
      container.createEl("p", { text: "没有满足条件的候选笔记。", cls: "historical-recall-muted" });
    } else {
      snapshot.items.forEach((item) => this.renderCard(container, item));
    }

    const codex = container.createEl("section", { cls: "historical-recall-codex" });
    const codexHeading = codex.createDiv({ cls: "historical-recall-heading-row" });
    codexHeading.createEl("h3", { text: `Codex 任务包（已选 ${this.plugin.selectedPaths.size}）` });
    const codexActions = codex.createDiv({ cls: "historical-recall-actions" });
    codexActions.createEl("button", { text: "选择今日 4 篇" }).onclick = () => this.plugin.selectTodayForCodex();
    codexActions.createEl("button", { text: "清空选择" }).onclick = () => this.plugin.clearCodexSelection();
    const exportButton = codexActions.createEl("button", { text: "预览并导出", cls: "mod-cta" });
    exportButton.disabled = this.plugin.selectedPaths.size === 0;
    exportButton.onclick = () => this.plugin.openCodexExportModal();
    const search = codex.createEl("input", { type: "search", cls: "historical-recall-codex-search" });
    search.placeholder = "按标题、路径、摘要或标签筛选笔记";
    search.value = this.plugin.codexSearchQuery;
    const searchResults = codex.createDiv({ cls: "historical-recall-search-results" });
    const renderSearchResults = () => {
      searchResults.empty();
      const matches = this.plugin.getCodexSearchResults();
      if (this.plugin.codexSearchQuery.trim() && !matches.length) {
        searchResults.createDiv({ text: "没有匹配笔记。", cls: "historical-recall-muted" });
      }
      for (const profile of matches) {
        const row = searchResults.createEl("label", { cls: "historical-recall-search-row" });
        const checkbox = row.createEl("input", { type: "checkbox" });
        checkbox.checked = this.plugin.selectedPaths.has(profile.path);
        checkbox.onchange = () => this.plugin.toggleCodexSelection(profile.path, checkbox.checked);
        const text = row.createDiv();
        text.createDiv({ text: profile.title });
        text.createDiv({ text: profile.path, cls: "historical-recall-muted" });
      }
    };
    search.oninput = () => {
      this.plugin.codexSearchQuery = search.value;
      renderSearchResults();
    };
    renderSearchResults();
    if (this.plugin.lastCodexExport) {
      codex.createDiv({ text: this.plugin.lastCodexExport.directory, cls: "historical-recall-muted" });
      const copyActions = codex.createDiv({ cls: "historical-recall-actions" });
      copyActions.createEl("button", { text: "复制 Codex 提示词" }).onclick = () => void this.plugin.copyLastCodexPrompt(false);
      copyActions.createEl("button", { text: "复制完整上下文" }).onclick = () => void this.plugin.copyLastCodexPrompt(true);
    }

    const history = container.createEl("details", { cls: "historical-recall-history" });
    history.createEl("summary", { text: "近期回顾历史" });
    for (const day of this.plugin.getRecentSnapshots()) {
      const group = history.createDiv({ cls: "historical-recall-history-day" });
      group.createEl("strong", { text: day.date });
      for (const item of day.items) {
        const link = group.createEl("button", { text: item.title, cls: "historical-recall-link-button" });
        link.onclick = () => void this.plugin.openNote(item.path);
      }
    }

    const outdated = this.plugin.getOutdatedItems();
    if (outdated.length) {
      const suppressed = container.createEl("details", { cls: "historical-recall-history" });
      suppressed.createEl("summary", { text: `已标记过时（${outdated.length}）` });
      outdated.forEach((item) => {
        const row = suppressed.createDiv({ cls: "historical-recall-suppressed-row" });
        row.createSpan({ text: item.title });
        row.createEl("button", { text: "恢复" }).onclick = () => {
          this.plugin.restoreOutdated(item.path);
        };
      });
    }
  }

  private renderCard(container: HTMLElement, item: Recommendation): void {
    const card = container.createDiv({ cls: "historical-recall-card" });
    const titleRow = card.createDiv({ cls: "historical-recall-card-title-row" });
    const selector = titleRow.createEl("input", { type: "checkbox" });
    selector.checked = this.plugin.selectedPaths.has(item.path);
    selector.setAttribute("aria-label", `选择 ${item.title} 用于 Codex 任务包`);
    selector.onchange = () => this.plugin.toggleCodexSelection(item.path, selector.checked);
    const title = titleRow.createEl("button", { text: item.title, cls: "historical-recall-title" });
    title.onclick = () => void this.plugin.openNote(item.path);
    card.createDiv({ text: item.summary, cls: "historical-recall-summary" });
    card.createDiv({ text: item.reason, cls: "historical-recall-reason" });
    const feedback = card.createDiv({ cls: "historical-recall-feedback" });
    feedback.createEl("button", { text: "有启发" }).onclick = () => void this.plugin.recordFeedback(item, "inspiring");
    feedback.createEl("button", { text: "不相关" }).onclick = () => void this.plugin.recordFeedback(item, "irrelevant");
    feedback.createEl("button", { text: "已过时" }).onclick = () => void this.plugin.recordFeedback(item, "outdated");
    feedback.createEl("button", { text: "3 天" }).onclick = () => void this.plugin.recordFeedback(item, "snooze-3");
    feedback.createEl("button", { text: "7 天" }).onclick = () => void this.plugin.recordFeedback(item, "snooze-7");
    feedback.createEl("button", { text: "30 天" }).onclick = () => void this.plugin.recordFeedback(item, "snooze-30");
    feedback.createEl("button", { text: "自定" }).onclick = () => void this.plugin.recordCustomSnooze(item);
    feedback.createEl("button", { text: "跳过" }).onclick = () => void this.plugin.recordFeedback(item, "skip");
  }
}

class HistoricalRecallSettingTab extends PluginSettingTab {
  constructor(app: App, private readonly plugin: HistoricalRecallPlugin) { super(app, plugin); }

  display(): void {
    const { containerEl } = this;
    containerEl.empty();
    containerEl.createEl("h2", { text: "Historical Recall" });

    new Setting(containerEl)
      .setName("内容索引状态文件")
      .setDesc("持续读取其中的人工摘要。")
      .addText((text) => text.setValue(this.plugin.settings.contentIndexStatePath).onChange(async (value) => {
        this.plugin.settings.contentIndexStatePath = normalizeVaultPath(value.trim());
        await this.plugin.saveSettings();
      }));
    new Setting(containerEl)
      .setName("每日笔记目录")
      .addText((text) => text.setValue(this.plugin.settings.dailyFolder).onChange(async (value) => {
        this.plugin.settings.dailyFolder = normalizeVaultPath(value.trim());
        await this.plugin.saveSettings();
      }));
    new Setting(containerEl)
      .setName("每日笔记格式")
      .setDesc("支持 YYYY、YY、MM、DD。")
      .addText((text) => text.setValue(this.plugin.settings.dailyFormat).onChange(async (value) => {
        this.plugin.settings.dailyFormat = value.trim() || DEFAULT_SETTINGS.dailyFormat;
        await this.plugin.saveSettings();
      }));
    new Setting(containerEl)
      .setName("缺失时创建每日笔记")
      .setDesc("默认关闭；仓库现有自动日记流程可继续负责创建。")
      .addToggle((toggle) => toggle.setValue(this.plugin.settings.createDailyIfMissing).onChange(async (value) => {
        this.plugin.settings.createDailyIfMissing = value;
        await this.plugin.saveSettings();
      }));

    containerEl.createEl("h3", { text: "排除目录" });
    const excluded = containerEl.createDiv({ cls: "historical-recall-excluded-list" });
    if (!this.plugin.settings.excludedFolders.length) excluded.createDiv({ text: "未排除任何目录。", cls: "historical-recall-muted" });
    for (const folder of this.plugin.settings.excludedFolders) {
      const row = excluded.createDiv({ cls: "historical-recall-excluded-row" });
      row.createEl("code", { text: folder });
      row.createEl("button", { text: "移除" }).onclick = async () => {
        this.plugin.settings.excludedFolders = this.plugin.settings.excludedFolders.filter((value) => value !== folder);
        await this.plugin.saveSettings();
        await this.plugin.refreshAll(false);
        this.display();
      };
    }
    new Setting(containerEl)
      .setName("添加排除目录")
      .setDesc("目录及全部后代不会被读取、建模或推荐；仓库根目录不能排除。")
      .addButton((button) => button.setButtonText("选择目录").onClick(() => {
        new FolderPickerModal(this.app, async (folder) => {
          const normalized = normalizeVaultPath(folder.path);
          if (!normalized) {
            new Notice("不能排除仓库根目录。", 5000);
            return;
          }
          this.plugin.settings.excludedFolders = [...new Set([...this.plugin.settings.excludedFolders, normalized])];
          await this.plugin.saveSettings();
          await this.plugin.refreshAll(false);
          this.display();
        }).open();
      }));

    containerEl.createEl("h3", { text: "语义向量提供者" });
    new Setting(containerEl)
      .setName("当前提供者")
      .setDesc("切换提供者或模型会进入独立向量空间；旧索引保留，不混用向量。")
      .addDropdown((dropdown) => dropdown
        .addOption("dashscope-api", "阿里云百炼 API")
        .addOption("local-openvino", "本地 OpenVINO")
        .setValue(this.plugin.settings.embeddingProvider)
        .onChange(async (value) => {
          try {
            await this.plugin.switchEmbeddingProvider(value as EmbeddingProviderKind);
          } catch (error) {
            new Notice(`切换语义提供者失败：${errorMessage(error)}`, 10_000);
          } finally {
            this.display();
          }
        }));

    if (this.plugin.settings.embeddingProvider === "dashscope-api") {
      let pendingApiBaseUrl = this.plugin.settings.apiBaseUrl;
      let pendingApiModelId = this.plugin.settings.apiModelId;
      let pendingApiDimension = String(this.plugin.settings.apiEmbeddingDimension);
      let pendingApiBatchSize = String(this.plugin.settings.apiBatchSize);
      new Setting(containerEl)
        .setName("OpenAI 兼容基础 URL")
        .setDesc("填写百炼业务空间的 compatible-mode/v1 URL；模型指纹包含此 URL。")
        .addText((text) => text
          .setPlaceholder("https://{WorkspaceId}.{region}.maas.aliyuncs.com/compatible-mode/v1")
          .setValue(this.plugin.settings.apiBaseUrl)
          .onChange((value) => { pendingApiBaseUrl = value; }));
      new Setting(containerEl)
        .setName("API 模型")
        .addText((text) => text.setValue(this.plugin.settings.apiModelId).onChange((value) => {
          pendingApiModelId = value;
        }));
      new Setting(containerEl)
        .setName("向量维度")
        .setDesc("qwen3.7-text-embedding 使用 2560 维；修改后会创建新的独立索引。")
        .addText((text) => text.setValue(String(this.plugin.settings.apiEmbeddingDimension)).onChange((value) => {
          pendingApiDimension = value;
        }));
      new Setting(containerEl)
        .setName("每批笔记数")
        .setDesc("qwen3.7-text-embedding 单次最多 20 条；每批成功后立即持久化，可中断后续传。")
        .addText((text) => text.setValue(String(this.plugin.settings.apiBatchSize)).onChange((value) => {
          pendingApiBatchSize = value;
        }));
      new Setting(containerEl)
        .setName("应用 API 配置")
        .setDesc("一次性校验并应用 URL、模型、维度和批量大小；输入过程不会创建临时向量空间。")
        .addButton((button) => button.setButtonText("应用配置").setCta().onClick(async () => {
          try {
            await this.plugin.applyApiConfiguration({
              baseUrl: pendingApiBaseUrl,
              modelId: pendingApiModelId,
              dimension: Number(pendingApiDimension),
              batchSize: Number(pendingApiBatchSize)
            });
            new Notice("API 模型配置已应用。", 5000);
          } catch (error) {
            new Notice(`应用 API 配置失败：${errorMessage(error)}`, 10_000);
          } finally {
            this.display();
          }
        }));
      let pendingApiKey = "";
      new Setting(containerEl)
        .setName("API 密钥")
        .setDesc("只保存到 Obsidian SecretStorage，不写入插件数据和日志。")
        .addText((text) => {
          text.setPlaceholder("输入新密钥后点击保存").onChange((value) => { pendingApiKey = value; });
          text.inputEl.type = "password";
        })
        .addButton((button) => button.setButtonText("保存密钥").onClick(async () => {
          if (!pendingApiKey.trim()) {
            new Notice("请输入 API 密钥。", 5000);
            return;
          }
          await this.plugin.saveApiKey(pendingApiKey);
          pendingApiKey = "";
          new Notice("API 密钥已保存到 Obsidian SecretStorage。", 5000);
          this.display();
        }));
      new Setting(containerEl)
        .setName("自动同步日常变化")
        .setDesc("初次配置后也会自动处理当前待办队列；API 失败会保留队列并显示错误。")
        .addToggle((toggle) => toggle.setValue(this.plugin.settings.apiAutoSync).onChange(async (value) => {
          this.plugin.settings.apiAutoSync = value;
          await this.plugin.saveSettings();
        }));
      new Setting(containerEl)
        .setName("连接测试")
        .setDesc("发送一条不含仓库内容的测试文本并验证返回维度。")
        .addButton((button) => button.setButtonText("测试 API").onClick(() => void this.plugin.testApiConnection()));
      new Setting(containerEl)
        .setName("同步 API 语义索引")
        .setDesc("按 API 批量大小处理队列；已完成批次立即写入当前模型指纹对应的索引。")
        .addButton((button) => button.setButtonText("开始同步").setCta().onClick(() => void this.plugin.startSemanticService()));
    }

    containerEl.createEl("h3", { text: "保留的本地语义服务" });
    new Setting(containerEl)
      .setName("环境模式")
      .addDropdown((dropdown) => dropdown
        .addOption("managed", "插件管理的 Conda 环境")
        .addOption("custom", "自定义 Python 环境")
        .setValue(this.plugin.settings.environmentMode)
        .onChange(async (value) => {
          this.plugin.settings.environmentMode = value as "managed" | "custom";
          await this.plugin.saveSettings();
          this.display();
        }));
    if (this.plugin.settings.environmentMode === "managed") {
      new Setting(containerEl)
        .setName("Conda 命令")
        .addText((text) => text.setValue(this.plugin.settings.condaCommand).onChange(async (value) => {
          this.plugin.settings.condaCommand = value.trim() || "conda";
          await this.plugin.saveSettings();
        }));
      new Setting(containerEl)
        .setName("独立环境目录")
        .addText((text) => text.setValue(this.plugin.settings.managedEnvironmentPath).onChange(async (value) => {
          this.plugin.settings.managedEnvironmentPath = value.trim();
          await this.plugin.saveSettings();
        }));
    } else {
      new Setting(containerEl)
        .setName("Python 可执行文件")
        .addText((text) => text.setValue(this.plugin.settings.customPythonPath).onChange(async (value) => {
          this.plugin.settings.customPythonPath = value.trim();
          await this.plugin.saveSettings();
        }));
    }
    new Setting(containerEl).setName("模型").setDesc(`${this.plugin.settings.localModelId}，INT8 OpenVINO，${this.plugin.settings.localEmbeddingDimension} 维。`);
    new Setting(containerEl)
      .setName("安装语义环境和模型")
      .setDesc("显式创建独立 Conda 环境、安装依赖并下载/导出 INT8 模型；不会修改 base 环境。")
      .addButton((button) => button.setButtonText("安装").setCta().onClick(() => void this.plugin.setupSemanticEnvironment()));
    new Setting(containerEl)
      .setName("修复语义环境和模型")
      .setDesc("模型目录先备份再重新准备；独立 Conda 环境会重新检查依赖。")
      .addButton((button) => button.setButtonText("备份并修复").onClick(() => this.plugin.confirmRepairSemanticEnvironment()));
    new Setting(containerEl)
      .setName("诊断环境")
      .addButton((button) => button.setButtonText("运行诊断").onClick(() => void this.plugin.diagnoseSemanticEnvironment()));
    new Setting(containerEl)
      .setName("重建语义索引")
      .setDesc("只重建当前提供者指纹对应的索引；其他模型索引保留，不删除笔记和反馈。")
      .addButton((button) => button.setButtonText("重建").setWarning().onClick(() => this.plugin.confirmRebuildVectors()));

    containerEl.createEl("h3", { text: "语义索引存储" });
    const indexes = this.plugin.getVectorIndexSummaries();
    if (!indexes.length) containerEl.createDiv({ text: "尚未创建语义索引。", cls: "historical-recall-muted" });
    for (const index of indexes) {
      const label = index.active ? "当前索引" : index.backup ? "重建备份" : "非当前索引";
      const setting = new Setting(containerEl)
        .setName(`${label} · ${index.fingerprint.provider} · ${index.fingerprint.modelId}`)
        .setDesc(
          `${index.directoryName} · ${index.entries} 条清单 · ${index.vectorFiles} 个文件` +
          ` · ${index.orphanFiles} 个孤儿 · ${formatBytes(index.bytes)}`
        );
      if (index.orphanFiles > 0) setting.addButton((button) => button.setButtonText("清理孤儿").onClick(() => {
        new ConfirmActionModal(
          this.app,
          "清理孤儿向量文件",
          `将永久删除 ${index.directoryName} 中未被 manifest 引用的 ${index.orphanFiles} 个 .f32 文件。`,
          "确认清理",
          async () => {
            const removed = await this.plugin.pruneVectorIndexStorage(index.directoryName);
            new Notice(`已清理 ${removed} 个孤儿向量文件。`, 6000);
            this.display();
          }
        ).open();
      }));
      if (!index.active) setting.addButton((button) => button.setButtonText("删除索引").setWarning().onClick(() => {
        new ConfirmActionModal(
          this.app,
          "删除非当前语义索引",
          `将永久删除 ${index.directoryName}。向量可以重新生成，反馈事件和每日账本不会被删除。`,
          "确认删除",
          async () => {
            await this.plugin.deleteVectorIndexStorage(index.directoryName);
            new Notice(`已删除语义索引 ${index.directoryName}。`, 6000);
            this.display();
          }
        ).open();
      }));
    }

    containerEl.createEl("h3", { text: "Codex 任务包" });
    new Setting(containerEl)
      .setName("导出目录")
      .setDesc("任务包包含 TASK.md、CONTEXT.md 和 manifest.json；目录位于插件运行区，不参与笔记索引。")
      .addText((text) => text.setValue(this.plugin.settings.codexExportDirectory).onChange(async (value) => {
        this.plugin.settings.codexExportDirectory = normalizeVaultPath(value.trim()) || DEFAULT_SETTINGS.codexExportDirectory;
        await this.plugin.saveSettings();
      }));
  }
}

class CodexExportModal extends Modal {
  private templateId: CodexTaskTemplateId = "viewpoint-change";
  private objective = "";

  constructor(
    app: App,
    private readonly profiles: NoteProfile[],
    private readonly onExport: (templateId: CodexTaskTemplateId, objective: string) => Promise<void>
  ) { super(app); }

  onOpen(): void {
    this.contentEl.createEl("h2", { text: "预览 Codex 任务包范围" });
    this.contentEl.createEl("p", {
      text: `将导出 ${this.profiles.length} 篇笔记的摘要、章节位置和原始路径。原始正文不会复制进本地任务包，Codex 可按 manifest 定向读取。`
    });
    const scope = this.contentEl.createEl("ul", { cls: "historical-recall-export-scope" });
    for (const profile of this.profiles) {
      scope.createEl("li", { text: `${profile.title} — ${profile.path}` });
    }
    new Setting(this.contentEl)
      .setName("任务模板")
      .addDropdown((dropdown) => {
        for (const [id, template] of Object.entries(CODEX_TASK_TEMPLATES)) dropdown.addOption(id, template.label);
        dropdown.setValue(this.templateId).onChange((value) => {
          this.templateId = value as CodexTaskTemplateId;
        });
      });
    new Setting(this.contentEl)
      .setName("本次目标")
      .setDesc("留空时使用模板目标。")
      .addTextArea((text) => text.setPlaceholder("说明要比较、归纳或验证的具体问题").onChange((value) => {
        this.objective = value;
      }));
    const actions = this.contentEl.createDiv({ cls: "historical-recall-actions" });
    actions.createEl("button", { text: "取消" }).onclick = () => this.close();
    const exportButton = actions.createEl("button", { text: "生成并复制提示词", cls: "mod-cta" });
    exportButton.onclick = async () => {
      exportButton.disabled = true;
      try {
        await this.onExport(this.templateId, this.objective);
        this.close();
      } catch (error) {
        exportButton.disabled = false;
        new Notice(`Codex 任务包生成失败：${errorMessage(error)}`, 10_000);
      }
    };
  }
}

class FolderPickerModal extends FuzzySuggestModal<TFolder> {
  constructor(app: App, private readonly onChoose: (folder: TFolder) => Promise<void>) { super(app); }
  getItems(): TFolder[] { return this.app.vault.getAllLoadedFiles().filter((file): file is TFolder => file instanceof TFolder && Boolean(file.path)); }
  getItemText(folder: TFolder): string { return folder.path; }
  onChooseItem(folder: TFolder): void { void this.onChoose(folder); }
}

class ConfirmActionModal extends Modal {
  constructor(
    app: App,
    private readonly title: string,
    private readonly message: string,
    private readonly confirmText: string,
    private readonly onConfirm: () => Promise<void>
  ) { super(app); }
  onOpen(): void {
    this.contentEl.createEl("h2", { text: this.title });
    this.contentEl.createEl("p", { text: this.message });
    const actions = this.contentEl.createDiv({ cls: "historical-recall-actions" });
    actions.createEl("button", { text: "取消" }).onclick = () => this.close();
    const confirm = actions.createEl("button", { text: this.confirmText, cls: "mod-warning" });
    confirm.onclick = async () => {
      confirm.disabled = true;
      try {
        await this.onConfirm();
        this.close();
      } catch (error) {
        confirm.disabled = false;
        console.error(`Historical Recall action failed: ${this.title}`, error);
        new Notice(`${this.title}失败：${errorMessage(error)}`, 10_000);
      }
    };
  }
}

class DiagnosticModal extends Modal {
  constructor(app: App, private readonly title: string, private readonly text: string, private readonly ok: boolean) { super(app); }
  onOpen(): void {
    this.contentEl.createEl("h2", { text: this.title });
    this.contentEl.createEl("div", { text: this.ok ? "通过" : "未通过", cls: this.ok ? "historical-recall-ok" : "historical-recall-error" });
    this.contentEl.createEl("pre", { text: this.text, cls: "historical-recall-diagnostic" });
  }
}

class CustomSnoozeModal extends Modal {
  private days = 14;
  constructor(app: App, private readonly onConfirm: (days: number) => Promise<void>) { super(app); }
  onOpen(): void {
    this.contentEl.createEl("h2", { text: "近期再看" });
    new Setting(this.contentEl).setName("天数").addText((text) => text.setValue("14").onChange((value) => { this.days = Number(value); }));
    const actions = this.contentEl.createDiv({ cls: "historical-recall-actions" });
    actions.createEl("button", { text: "取消" }).onclick = () => this.close();
    actions.createEl("button", { text: "确认", cls: "mod-cta" }).onclick = () => {
      if (!Number.isInteger(this.days) || this.days < 1 || this.days > 3650) {
        new Notice("请输入 1–3650 之间的整数天数。", 5000);
        return;
      }
      this.close();
      void this.onConfirm(this.days);
    };
  }
}

async function ensureVaultFolder(app: App, folderPath: string): Promise<void> {
  let current = "";
  for (const part of normalizeVaultPath(folderPath).split("/")) {
    current = current ? `${current}/${part}` : part;
    if (!app.vault.getAbstractFileByPath(current)) await app.vault.createFolder(current);
  }
}

function collectTags(frontmatterTags: unknown, cachedTags: string[] | undefined): string[] {
  const values: string[] = [];
  if (Array.isArray(frontmatterTags)) values.push(...frontmatterTags.map(String));
  else if (typeof frontmatterTags === "string") values.push(...frontmatterTags.split(/[\s,]+/));
  if (cachedTags) values.push(...cachedTags);
  return [...new Set(values.map((tag) => tag.replace(/^#/, "").trim()).filter(Boolean))];
}

function stringValue(value: unknown): string {
  return typeof value === "string" ? value.trim() : value == null ? "" : String(value);
}

function managedPythonPath(environmentPath: string): string {
  return process.platform === "win32" ? path.join(environmentPath, "python.exe") : path.join(environmentPath, "bin", "python");
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function logToken(value: string | null): string {
  return value ? value.replace(/[^a-zA-Z0-9_.:-]/g, "_").slice(0, 160) : "none";
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
}

function quoteForLog(value: string): string {
  return /\s/.test(value) ? JSON.stringify(value) : value;
}
