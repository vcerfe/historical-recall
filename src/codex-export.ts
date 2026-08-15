import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type {
  CodexExportResult,
  CodexManifestSection,
  CodexTaskManifest,
  CodexTaskTemplateId,
  NoteProfile
} from "./types";

export const CODEX_TASK_TEMPLATES: Record<CodexTaskTemplateId, { label: string; goal: string; output: string[] }> = {
  "viewpoint-change": {
    label: "观点变化比较",
    goal: "比较这些笔记中的观点、判断依据和行动倾向如何随时间变化，并解释变化原因。",
    output: ["结论摘要", "观点演变时间线", "保持不变的判断", "发生变化的判断及证据", "信息缺口"]
  },
  "topic-synthesis": {
    label: "专题归纳",
    goal: "将这些笔记围绕一个主题归纳为结构化知识，消除重复并保留分歧。",
    output: ["主题概览", "核心概念与关系", "一致观点", "分歧与未决问题", "可继续行动的方向"]
  },
  "historical-evidence": {
    label: "历史证据整理",
    goal: "围绕用户目标整理可追溯的历史事实、判断和证据链，不把推断写成事实。",
    output: ["问题界定", "证据清单", "证据之间的关系", "可支持的结论", "反证与信息缺口"]
  },
  "search-synthesis": {
    label: "搜索结果综合",
    goal: "综合用户选中的笔记集合，识别共同模式、差异和最有价值的连接。",
    output: ["综合结论", "共同模式", "关键差异", "跨笔记连接", "待验证问题"]
  }
};

export interface CodexExportSource {
  profile: NoteProfile;
  content: string;
}

export interface CreateCodexExportOptions {
  vaultRoot: string;
  exportRoot: string;
  templateId: CodexTaskTemplateId;
  objective: string;
  excludedFolders: string[];
  sources: CodexExportSource[];
  now?: Date;
}

export function createCodexTaskPackage(options: CreateCodexExportOptions): CodexExportResult {
  if (!options.sources.length) throw new Error("任务包至少需要一篇笔记。");
  const template = CODEX_TASK_TEMPLATES[options.templateId];
  const now = options.now ?? new Date();
  const directory = createUniqueExportDirectory(options.exportRoot, now, options.templateId);

  const manifest: CodexTaskManifest = {
    version: 1,
    createdAt: now.toISOString(),
    vaultRoot: options.vaultRoot,
    taskTemplate: options.templateId,
    excludedFolders: options.excludedFolders,
    notes: options.sources.map(({ profile, content }) => ({
      path: profile.path,
      title: profile.title,
      semanticHash: profile.semanticHash,
      selectionReason: "用户从 Historical Recall 面板选择",
      summarySource: profile.temporarySummary ? "temporary" : "content-index",
      sections: collectSections(content)
    }))
  };
  const context = renderContext(options.sources);
  const task = renderTask(options, template, directory);
  const taskPath = path.join(directory, "TASK.md");
  const contextPath = path.join(directory, "CONTEXT.md");
  const manifestPath = path.join(directory, "manifest.json");
  fs.writeFileSync(taskPath, task, "utf8");
  fs.writeFileSync(contextPath, context, "utf8");
  fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");

  const concisePrompt = [
    "请读取以下 Historical Recall 任务包并完成任务：",
    taskPath,
    "",
    "先读取 TASK.md、CONTEXT.md 和 manifest.json；必要时只读取 manifest 列出的原始笔记。",
    "严格遵守 TASK.md 的只读边界、来源标注和输出要求，并报告结果文件路径与验证结果。"
  ].join("\n");
  return {
    directory,
    taskPath,
    contextPath,
    manifestPath,
    concisePrompt,
    fullContext: `${task}\n\n---\n\n${context}\n\n--- manifest.json ---\n${JSON.stringify(manifest, null, 2)}\n\n--- 原始笔记正文 ---\n\n${renderOriginalContents(options.sources)}`
  };
}

function renderOriginalContents(sources: CodexExportSource[]): string {
  return sources.map(({ profile, content }) => `## FILE: ${profile.path}\n\n${content.trim()}\n`).join("\n---\n\n");
}

export function collectSections(content: string): CodexManifestSection[] {
  const lines = content.split(/\r?\n/);
  const headings: Array<{ heading: string; startLine: number }> = [];
  lines.forEach((line, index) => {
    const match = /^(#{1,6})\s+(.+?)\s*$/.exec(line);
    if (match) headings.push({ heading: match[2]!, startLine: index + 1 });
  });
  return headings.map((heading, index) => ({
    ...heading,
    endLine: (headings[index + 1]?.startLine ?? lines.length + 1) - 1
  }));
}

function renderTask(
  options: CreateCodexExportOptions,
  template: { label: string; goal: string; output: string[] },
  directory: string
): string {
  const objective = options.objective.trim() || template.goal;
  return `# Codex 任务：${template.label}

## 用户目标

${objective}

## 数据边界

- 先读取同目录的 \`CONTEXT.md\` 和 \`manifest.json\`。
- 必要时只读取 \`manifest.json\` 中列出的原始笔记；不要扫描整个仓库。
- 不得读取这些排除目录：${options.excludedFolders.length ? options.excludedFolders.map((value) => `\`${value}\``).join("、") : "无"}。
- 区分原始笔记事实、内容索引摘要和你的推断。每项重要结论标注对应的仓库相对路径。
- 当前任务只进行分析，不修改、移动或删除原始笔记。

## 输出结构

${template.output.map((item, index) => `${index + 1}. ${item}`).join("\n")}

## 产物与检查

- 将最终结果写入 \`${path.join(directory, "RESULT.md")}\`。
- 在结果末尾列出实际读取的原始笔记、未读取的候选笔记和信息缺口。
- 检查所有关键判断是否有路径依据，检查事实与推断是否明确区分。
- 完成后报告 RESULT.md 的绝对路径、读取范围和检查结果。
`;
}

function renderContext(sources: CodexExportSource[]): string {
  const blocks = sources.map(({ profile, content }) => {
    const sections = collectSections(content);
    const headings = sections.length
      ? sections.map((section) => `- ${section.heading}（第 ${section.startLine}–${section.endLine} 行）`).join("\n")
      : "- 无 Markdown 标题";
    return `## ${profile.title}

- 原始路径：\`${profile.path}\`
- 重要度：${profile.importance}
- 内容角色：${profile.contentRole || "未设置"}
- 来源类型：${profile.sourceType || "未设置"}
- 标签：${profile.tags.length ? profile.tags.join("、") : "无"}
- 摘要来源：${profile.temporarySummary ? "正文临时摘要" : "content-index-sync 摘要"}

### 摘要

${profile.summary}

### 章节位置

${headings}
`;
  });
  return `# Historical Recall 上下文

以下内容只包含用户选中笔记的元数据、内容索引摘要和章节位置。原始正文仍以 manifest 中的路径为准。

${blocks.join("\n---\n\n")}`;
}

function createUniqueExportDirectory(root: string, now: Date, templateId: string): string {
  const stamp = now.toISOString().replace(/[:.]/g, "-");
  const digest = createHash("sha256").update(`${stamp}:${templateId}`).digest("hex").slice(0, 6);
  const baseName = `${stamp}-${templateId}-${digest}`;
  fs.mkdirSync(root, { recursive: true });
  for (let suffix = 1; ; suffix += 1) {
    const directory = path.join(root, suffix === 1 ? baseName : `${baseName}-${suffix}`);
    try {
      fs.mkdirSync(directory);
      return directory;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    }
  }
}
