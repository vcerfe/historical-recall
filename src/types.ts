export type Importance = "S" | "A" | "B" | "C" | "D";

export type RecommendationLane =
  | "time-resonance"
  | "current-relevance"
  | "important-overdue"
  | "exploration";

export type FeedbackValue =
  | "inspiring"
  | "irrelevant"
  | "outdated"
  | "restore"
  | "snooze-3"
  | "snooze-7"
  | "snooze-30"
  | "snooze-custom"
  | "skip";

export interface NoteProfile {
  path: string;
  title: string;
  summary: string;
  summaryStatus: string;
  temporarySummary: boolean;
  importance: Importance;
  contentRole: string;
  sourceType: string;
  tags: string[];
  topLevel: string;
  reliableDate: string | null;
  createdAt: number;
  modifiedAt: number;
  semanticHash: string;
  semanticText: string;
  meaningful: boolean;
}

export interface VectorEntry {
  path: string;
  semanticHash: string;
  file: string;
  dimension: number;
  updatedAt: string;
}

export interface VectorManifest {
  version: 1;
  modelId: string;
  dimension: number;
  entries: Record<string, VectorEntry>;
  updatedAt: string;
}

export type RecallEventType = "exposed" | "opened" | "engaged" | "edited" | "feedback";

export interface RecallEvent {
  id: string;
  type: RecallEventType;
  at: string;
  path: string;
  dailyDate?: string;
  lane?: RecommendationLane;
  feedback?: FeedbackValue;
  value?: number | string;
  importance?: Importance;
}

export interface Recommendation {
  path: string;
  title: string;
  summary: string;
  temporarySummary: boolean;
  lane: RecommendationLane;
  reason: string;
  importance: Importance;
  score: number;
}

export interface DailySnapshot {
  date: string;
  generatedAt: string;
  items: Recommendation[];
  written: boolean;
  filePath: string;
  fileCtime: number | null;
  awaitingRecreation: boolean;
}

export interface DailyLedger {
  version: 1;
  days: Record<string, DailySnapshot>;
}

export interface ContentIndexFileState {
  file_status?: string;
  first_seen_at?: string;
  hash?: string;
  rel?: string;
  summary?: string;
  summary_status?: string;
  title?: string;
}

export interface ContentIndexState {
  files?: Record<string, ContentIndexFileState>;
}

export interface HistoricalRecallSettings {
  contentIndexStatePath: string;
  dailyFolder: string;
  dailyFormat: string;
  dailyTemplatePath: string;
  createDailyIfMissing: boolean;
  excludedFolders: string[];
  recommendationCount: number;
  exposureCooldownDays: number;
  modelId: string;
  embeddingDimension: number;
  maxTokens: number;
  batchSize: number;
  idleSeconds: number;
  condaCommand: string;
  environmentMode: "managed" | "custom";
  managedEnvironmentPath: string;
  customPythonPath: string;
  modelPath: string;
  startupDelayMs: number;
  changeDebounceMs: number;
  lastSemanticSyncAt: string;
  lastSemanticStatus: string;
}

export interface ScoringInput {
  profiles: NoteProfile[];
  vectors: Map<string, Float32Array>;
  events: RecallEvent[];
  date: Date;
  count: number;
  exposureCooldownDays: number;
  currentDailyPath: string;
}

export interface SidecarEncodeItem {
  path: string;
  semanticHash: string;
  text: string;
}

export interface SidecarVectorResult {
  path: string;
  semanticHash: string;
  file: string;
  dimension: number;
}
