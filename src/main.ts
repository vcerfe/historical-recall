import {
  App,
  FuzzySuggestModal,
  ItemView,
  Modal,
  Notice,
  Plugin,
  PluginSettingTab,
  Setting,
  TAbstractFile,
  TFile,
  TFolder,
  WorkspaceLeaf
} from "obsidian";
import fs, { type FSWatcher } from "node:fs";
import path from "node:path";
import {
  buildSemanticText,
  clipText,
  dailyWriteDecision,
  dailyRelativePath,
  extractMeaningfulBody,
  hasRecallBlock,
  isPathExcluded,
  isUsableIndexSummary,
  localDateKey,
  normalizeVaultPath,
  parseImportance,
  parseReliableDate,
  renderRecallBlock,
  RECALL_ANCHOR,
  selectRecommendations,
  semanticHash,
  stripFrontmatter,
  stripRecallManagedBlock,
  upsertRecallBlock
} from "./core";
import { SemanticSidecar, runProcess } from "./sidecar";
import { DailyLedgerStore, EventStore, VectorStore } from "./storage";
import type {
  ContentIndexFileState,
  ContentIndexState,
  DailySnapshot,
  FeedbackValue,
  HistoricalRecallSettings,
  NoteProfile,
  RecallEvent,
  Recommendation,
  SidecarEncodeItem
} from "./types";

const VIEW_TYPE = "historical-recall-view";
const PLUGIN_RELATIVE_ROOT = ".obsidian/plugins/historical-recall";
const RUNTIME_RELATIVE_ROOT = `${PLUGIN_RELATIVE_ROOT}/.runtime`;

const DEFAULT_SETTINGS: HistoricalRecallSettings = {
  contentIndexStatePath: ".obsidian/plugins/content-index-sync/runtime/state.json",
  dailyFolder: "Diary",
  dailyFormat: "YYYY/MM/YY-MM-DD",
  dailyTemplatePath: "",
  createDailyIfMissing: false,
  excludedFolders: [],
  recommendationCount: 4,
  exposureCooldownDays: 14,
  modelId: "Qwen/Qwen3-Embedding-4B",
  embeddingDimension: 2560,
  maxTokens: 2048,
  batchSize: 2,
  idleSeconds: 600,
  condaCommand: "conda",
  environmentMode: "managed",
  managedEnvironmentPath: `${RUNTIME_RELATIVE_ROOT}/conda-env`,
  customPythonPath: "",
  modelPath: `${RUNTIME_RELATIVE_ROOT}/model/qwen3-embedding-4b-int8`,
  startupDelayMs: 3000,
  changeDebounceMs: 90_000,
  lastSemanticSyncAt: "",
  lastSemanticStatus: "not_initialized"
};

export default class HistoricalRecallPlugin extends Plugin {
  declare settings: HistoricalRecallSettings;
  profiles = new Map<string, NoteProfile>();
  vectors = new Map<string, Float32Array>();
  pendingProfiles: NoteProfile[] = [];
  serviceStatus = "未启动";
  serviceDetail = "";

  private vaultPath = "";
  private runtimeDirectory = "";
  private vectorStore!: VectorStore;
  private eventStore!: EventStore;
  private ledgerStore!: DailyLedgerStore;
  private sidecar = new SemanticSidecar();
  private contentStateWatcher: FSWatcher | null = null;
  private refreshTimer: number | null = null;
  private refreshRunning = false;
  private refreshAgain = false;
  private semanticSyncRunning = false;
  private setupRunning = false;
  private initialized = false;
  private suppressModifyPaths = new Set<string>();
  private activePath: string | null = null;
  private activeOpenedAt = 0;
  private statusBar!: HTMLElement;

  async onload(): Promise<void> {
    await this.loadSettings();
    this.vaultPath = this.getVaultPath();
    this.runtimeDirectory = this.resolveVaultPath(RUNTIME_RELATIVE_ROOT);
    this.vectorStore = new VectorStore(this.runtimeDirectory, this.settings.modelId, this.settings.embeddingDimension);
    this.eventStore = new EventStore(this.runtimeDirectory);
    this.ledgerStore = new DailyLedgerStore(this.runtimeDirectory);
    this.vectorStore.load();
    this.eventStore.load();
    this.ledgerStore.load();

    this.statusBar = this.addStatusBarItem();
    this.updateStatus();
    this.registerView(VIEW_TYPE, (leaf) => new HistoricalRecallView(leaf, this));
    this.addRibbonIcon("history", "打开历史回顾", () => void this.openPanel());
    this.addRibbonIcon("brain-circuit", "启动语义服务", () => void this.startSemanticService());

    this.addCommand({ id: "open-recall-panel", name: "打开历史回顾面板", callback: () => void this.openPanel() });
    this.addCommand({ id: "start-semantic-service", name: "启动语义服务", callback: () => void this.startSemanticService() });
    this.addCommand({ id: "stop-semantic-service", name: "停止语义服务", callback: () => void this.stopSemanticService() });
    this.addCommand({ id: "refresh-recall-data", name: "刷新回顾数据", callback: () => void this.refreshAll(true) });
    this.addCommand({ id: "regenerate-today", name: "重新生成今日回顾", callback: () => void this.generateToday(true) });
    this.addCommand({ id: "setup-semantic-environment", name: "安装语义环境和模型", callback: () => void this.setupSemanticEnvironment() });
    this.addCommand({ id: "diagnose-semantic-environment", name: "诊断语义环境", callback: () => void this.diagnoseSemanticEnvironment() });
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

  async openPanel(): Promise<void> {
    let leaf = this.app.workspace.getLeavesOfType(VIEW_TYPE)[0];
    if (!leaf) {
      leaf = this.app.workspace.getRightLeaf(false) ?? this.app.workspace.getLeaf(true);
      await leaf.setViewState({ type: VIEW_TYPE, active: true });
    }
    this.app.workspace.revealLeaf(leaf);
  }

  async refreshAll(generateDaily: boolean): Promise<void> {
    if (this.refreshRunning) {
      this.refreshAgain = true;
      return;
    }
    this.refreshRunning = true;
    try {
      do {
        this.refreshAgain = false;
        const previous = this.profiles;
        const next = await this.scanProfiles();
        this.profiles = new Map(next.map((profile) => [profile.path, profile]));
        const reconciliation = this.vectorStore.reconcile(next);
        this.pendingProfiles = reconciliation.pending;
        this.vectors = this.vectorStore.loadVectors(next);
        this.recordSubstantiveEdits(previous, this.profiles);
        if (this.sidecar.running && this.pendingProfiles.length) await this.syncPendingProfiles();
        this.updateStatus();
        this.renderViews();
        if (generateDaily) await this.generateToday(false);
      } while (this.refreshAgain);
    } catch (error) {
      this.serviceDetail = errorMessage(error);
      console.error("Historical Recall refresh failed", error);
      new Notice(`历史回顾刷新失败：${errorMessage(error)}`, 10_000);
    } finally {
      this.refreshRunning = false;
    }
  }

  async generateToday(force: boolean): Promise<void> {
    if (!this.initialized || !this.profiles.size) await this.refreshAll(false);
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
    if (this.sidecar.running) {
      new Notice("语义服务已经在运行。", 4000);
      return;
    }
    try {
      await this.refreshAll(false);
      const pythonPath = this.resolvePythonPath();
      const modelPath = this.resolveVaultPath(this.settings.modelPath);
      this.assertSemanticRuntimeReady(pythonPath, modelPath);
      this.serviceStatus = "正在加载";
      this.serviceDetail = this.settings.modelId;
      this.updateStatus();
      this.renderViews();
      await this.sidecar.start({
        pythonPath,
        scriptPath: this.resolveVaultPath(`${PLUGIN_RELATIVE_ROOT}/sidecar/semantic_service.py`),
        modelPath,
        vectorDirectory: this.vectorStore.storeDirectory,
        idleSeconds: this.settings.idleSeconds,
        maxTokens: this.settings.maxTokens,
        batchSize: this.settings.batchSize,
        dimension: this.settings.embeddingDimension
      });
      await this.syncPendingProfiles();
      new Notice(`语义服务已启动，待处理 ${this.pendingProfiles.length} 篇。`, 5000);
    } catch (error) {
      this.serviceStatus = "错误";
      this.serviceDetail = errorMessage(error);
      this.updateStatus();
      this.renderViews();
      new Notice(`语义服务启动失败：${errorMessage(error)}`, 12_000);
    }
  }

  async stopSemanticService(): Promise<void> {
    await this.sidecar.stop();
  }

  async syncPendingProfiles(): Promise<void> {
    if (!this.sidecar.running || this.semanticSyncRunning) return;
    const reconciliation = this.vectorStore.reconcile([...this.profiles.values()]);
    this.pendingProfiles = reconciliation.pending;
    if (!this.pendingProfiles.length) {
      this.serviceStatus = "运行中";
      this.serviceDetail = "语义索引已同步";
      this.updateStatus();
      this.renderViews();
      return;
    }
    this.semanticSyncRunning = true;
    const batch = [...this.pendingProfiles];
    try {
      this.serviceStatus = "正在同步";
      this.serviceDetail = `${batch.length} 篇待编码`;
      this.updateStatus();
      this.renderViews();
      const items: SidecarEncodeItem[] = batch.map((profile) => ({
        path: profile.path,
        semanticHash: profile.semanticHash,
        text: profile.semanticText
      }));
      const results = await this.sidecar.encode(items);
      const applied = this.vectorStore.applyResults(results, this.profiles);
      this.vectors = this.vectorStore.loadVectors([...this.profiles.values()]);
      this.pendingProfiles = this.vectorStore.reconcile([...this.profiles.values()]).pending;
      this.settings.lastSemanticSyncAt = new Date().toISOString();
      this.settings.lastSemanticStatus = "ok";
      await this.saveSettings();
      this.serviceStatus = "运行中";
      this.serviceDetail = `本次更新 ${applied} 篇，剩余 ${this.pendingProfiles.length} 篇`;
      this.appendSemanticLog(`semantic_sync applied=${applied} pending=${this.pendingProfiles.length}\n`);
    } catch (error) {
      this.settings.lastSemanticStatus = "error";
      await this.saveSettings();
      this.serviceStatus = "错误";
      this.serviceDetail = errorMessage(error);
      throw error;
    } finally {
      this.semanticSyncRunning = false;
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
          this.settings.modelId,
          "--output",
          modelPath,
          "--cache-dir",
          this.resolveVaultPath(`${RUNTIME_RELATIVE_ROOT}/huggingface-cache`)
        ],
        pluginRoot
      );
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
      const fullMeaningfulBody = extractMeaningfulBody(content, 1_000_000);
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
      const bodyExcerpt = fullMeaningfulBody.length <= 1200
        ? fullMeaningfulBody
        : `${clipText(fullMeaningfulBody.slice(0, 800), 800)}\n${clipText(fullMeaningfulBody.slice(-400), 400)}`;
      const semanticText = `${buildSemanticText(base)}${bodyExcerpt ? `\nExcerpt: ${bodyExcerpt}` : ""}`;
      const digestMaterial = [semanticText, semanticHash(fullMeaningfulBody)].join("\n");
      profiles.push({ ...base, semanticText, semanticHash: semanticHash(digestMaterial) });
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
    if (this.refreshTimer !== null) window.clearTimeout(this.refreshTimer);
    this.refreshTimer = window.setTimeout(() => {
      this.refreshTimer = null;
      void this.refreshAll(generateDaily);
    }, delay);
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
    if (snapshot && normalizeVaultPath(snapshot.filePath) === normalizeVaultPath(file.path)) {
      snapshot.awaitingRecreation = true;
      snapshot.fileCtime = null;
      this.ledgerStore.save();
    }
    this.vectorStore.invalidate(normalizeVaultPath(file.path));
    this.scheduleRefresh(1000, false);
  }

  private handleVaultRename(file: TAbstractFile, oldPath: string): void {
    this.vectorStore.invalidate(normalizeVaultPath(oldPath));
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
      if (old && old.semanticHash !== profile.semanticHash && profile.meaningful) {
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
    const start = actions.createEl("button", { text: "启动语义服务" });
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
    const title = card.createEl("button", { text: item.title, cls: "historical-recall-title" });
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

    containerEl.createEl("h3", { text: "本地语义模型" });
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
    new Setting(containerEl).setName("模型").setDesc(`${this.plugin.settings.modelId}，INT8 OpenVINO，${this.plugin.settings.embeddingDimension} 维。`);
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
      .setDesc("现有向量先移动到备份目录，不删除笔记和反馈。")
      .addButton((button) => button.setButtonText("重建").setWarning().onClick(() => this.plugin.confirmRebuildVectors()));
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
    confirm.onclick = () => { this.close(); void this.onConfirm(); };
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

function quoteForLog(value: string): string {
  return /\s/.test(value) ? JSON.stringify(value) : value;
}
