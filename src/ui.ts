import { App, getLanguage, Notice, Plugin, TFile, TFolder } from 'obsidian';

export const t = (cn: string, en: string) => (getLanguage().startsWith('zh') ? cn : en);
export const list = (v: string) => [
  ...new Set(
    v
      .split(/[,，\n]/)
      .map((x) => x.trim())
      .filter(Boolean),
  ),
];
export function checkPath(p: string) {
  if (
    p !== '/' &&
    (!p || p.split('/').some((x) => !x || x.startsWith('.') || /[\\:*?"<>|\x00-\x1f]/.test(x)))
  )
    throw Error(t('无效路径 ', 'Invalid path ') + p);
  return p;
}
export const within = (p: string, d: string) => d === '/' || p === d || p.startsWith(d + '/');
export const allowed = (p: string, roots: string[], excluded: string[]) =>
  roots.some((d) => within(p, d)) && !excluded.some((x) => within(p, x));
export const join = (d: string, f: string) => (d === '/' ? f : d + '/' + f);
export function files(app: App, roots: string[], excluded: string[]) {
  const result = new Set<TFile>();
  function visit(f: TFolder) {
    for (const child of f.children) {
      if (excluded.some((x) => within(child.path, x))) continue;
      if (child instanceof TFolder) visit(child);
      else if (child instanceof TFile && child.extension.toLowerCase() === 'md') result.add(child);
    }
  }
  for (const root of roots) {
    checkPath(root);
    const folder = root === '/' ? app.vault.getRoot() : app.vault.getFolderByPath(root);
    if (!folder) throw Error(t('找不到目录 ', 'Missing folder ') + root);
    if (!excluded.some((x) => within(root, x))) visit(folder);
  }
  return [...result].sort((a, b) => (a.path < b.path ? -1 : a.path === b.path ? 0 : 1));
}
export function button(el: HTMLElement, label: string, fn: () => unknown, primary = false) {
  const b = el.createEl('button', { text: label, cls: primary ? 'mod-cta' : '' });
  b.onclick = async () => {
    b.disabled = true;
    try {
      await fn();
    } catch (err) {
      report(err);
    } finally {
      b.disabled = false;
    }
  };
  return b;
}
export function field(
  el: HTMLElement,
  label: string,
  value: string,
  change: (s: string) => void,
  choices?: Record<string, string>,
) {
  const row = el.createEl('label', { cls: 'sp-field' });
  row.createSpan({ text: label });
  const input = choices ? row.createEl('select') : row.createEl('input', { type: 'text' });
  if (choices) for (const [k, v] of Object.entries(choices)) input.createEl('option', { value: k, text: v });
  input.value = value;
  input.oninput = () => change(input.value.trim());
  return input;
}
export function toggle(el: HTMLElement, label: string, value: boolean, change: (v: boolean) => void) {
  const row = el.createEl('label', { cls: 'sp-field' });
  row.createSpan({ text: label });
  const input = row.createEl('input', { type: 'checkbox' });
  input.checked = value;
  input.onchange = () => change(input.checked);
}
export function report(err: unknown) {
  console.error(err);
  new Notice(String(err), 12000);
}
export class Store<T> {
  private version = 0;
  private directory: string;
  private queue = Promise.resolve();
  constructor(private plugin: Plugin) {
    if (!plugin.manifest.dir) throw Error('Missing plugin directory');
    this.directory = plugin.manifest.dir + '/.state';
  }
  private get io() {
    return this.plugin.app.vault.adapter;
  }
  private slot(i: number) {
    return this.directory + '/' + (i % 2) + '.json';
  }
  async load(): Promise<T | undefined> {
    if (!(await this.io.exists(this.directory))) await this.io.mkdir(this.directory);
    let state: T | undefined;
    for (let i = 0; i < 2; i++) {
      const path = this.slot(i);
      if (!(await this.io.exists(path))) continue;
      const { revision, data } = JSON.parse(await this.io.read(path));
      if (!Number.isSafeInteger(revision) || revision < 1 || revision % 2 !== i || !data)
        throw Error('Invalid state ' + path);
      if (revision > this.version) {
        this.version = revision;
        state = data;
      }
    }
    return state;
  }
  save(data: T) {
    const raw = JSON.stringify(data);
    const result = this.queue.then(async () => {
      const revision = this.version + 1;
      const path = this.slot(revision);
      const tmp = path + '.tmp';
      await this.io.write(tmp, '{"revision":' + revision + ',"data":' + raw + '}');
      if (await this.io.exists(path)) await this.io.remove(path);
      await this.io.rename(tmp, path);
      this.version = revision;
    });
    this.queue = result.then(() => {}, report);
    return result;
  }
  async size() {
    let size = 0;
    for (let i = 0; i < 2; i++) size += (await this.io.stat(this.slot(i)))?.size ?? 0;
    return Math.round(size / 1024);
  }
}
