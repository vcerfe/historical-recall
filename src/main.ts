import {
  ItemView,
  Modal,
  Notice,
  Plugin,
  PluginSettingTab,
  TFile,
  WorkspaceLeaf,
  getAllTags,
  moment,
} from 'obsidian';
import { t, files, Store, report, checkPath, allowed, button, field, toggle, list, join, within } from './ui';
import {
  Config,
  Data,
  Note,
  Card,
  Event,
  Day,
  initial,
  clean,
  words,
  dateOf,
  dayKey,
  select,
  insert,
  dailyBlock,
  needsDailyWrite,
  replaceCard,
} from './recall';
const view = 'local-recall-panel';
const today = () => dayKey(new Date());
function label(l: Card['lane']) {
  return {
    time: t('那年今日', 'On this day'),
    related: t('近期关联', 'Connected'),
    return: t('值得重温', 'Revisit'),
    explore: t('意外发现', 'Explore'),
  }[l];
}
export default class Recall extends Plugin {
  data = initial();
  store!: Store<Data>;
  notes = new Map<string, Note>();
  dirty = new Set<string>();
  loaded = false;
  alive = true;
  timer = 0;
  current = '';
  reading?: { path: string; start: number };
  clicked = '';
  work = Promise.resolve();
  get cfg() {
    return this.data.config;
  }
  async onload() {
    this.store = new Store(this);
    this.data = (await this.store.load()) ?? initial();
    this.registerView(view, (l) => new Panel(l, this));
    this.addRibbonIcon('history', t('每日回顾', 'Daily recall'), () => void this.open());
    this.addCommand({
      id: 'today',
      name: t('打开今日回顾', 'Open daily recall'),
      callback: () => void this.open(),
    });
    this.addCommand({
      id: 'refresh',
      name: t('刷新本地回顾', 'Refresh local recall'),
      callback: () => void this.refresh(true).catch(report),
    });
    this.addSettingTab(new Settings(this));
    this.app.workspace.onLayoutReady(() => {
      if (!this.alive) return;
      const v = this.app.vault;
      for (const type of ['modify', 'create', 'delete'] as const) {
        const handle = (f: { path: string }) => this.changed(f.path, type);
        this.registerEvent(
          type === 'modify'
            ? v.on('modify', handle)
            : type === 'create'
              ? v.on('create', handle)
              : v.on('delete', handle),
        );
      }
      this.registerEvent(v.on('rename', (f, old) => this.rename(old, f.path)));
      this.registerEvent(this.app.workspace.on('file-open', (f) => this.startRead(f)));
      this.registerDomEvent(window, 'blur', () => this.endRead());
      this.registerDomEvent(window, 'focus', () => {
        this.startRead(this.app.workspace.getActiveFile(), true);
        this.rollover();
        this.render();
      });
      this.registerInterval(window.setInterval(() => this.rollover(), 60000));
      void this.refresh(true).catch(report);
    });
  }
  onunload() {
    this.alive = false;
    window.clearTimeout(this.timer);
    this.endRead();
  }
  rollover() {
    if (this.current !== today() && this.cfg.roots.length) void this.refresh(false).catch(report);
  }
  permitted(p: string, c = this.cfg) {
    return p.endsWith('.md') && allowed(p, c.roots, c.excluded) && !c.ignored.includes(p.split('/').pop()!);
  }
  valid(f: TFile, c = this.cfg) {
    if (!this.permitted(f.path, c)) return false;
    const cache = this.app.metadataCache.getFileCache(f);
    const tags = cache ? (getAllTags(cache) || []).map((k) => k.replace(/^#/, '')) : [];
    return !(c.excludeKey && cache?.frontmatter?.[c.excludeKey]) && !tags.some((tag) => c.tags.includes(tag));
  }
  async open() {
    const w = this.app.workspace;
    const l = w.getLeavesOfType(view)[0] || w.getRightLeaf(false);
    if (l) {
      await l.setViewState({ type: view, active: true });
      await w.revealLeaf(l);
      this.render();
    }
  }
  render() {
    for (const l of this.app.workspace.getLeavesOfType(view)) if (l.view instanceof Panel) l.view.render();
  }
  record(key: string, kind: Event['kind'], until?: number, lane?: Card['lane']) {
    if (!this.notes.has(key) || !this.permitted(key)) return;
    if (!this.cfg.track && ['shown', 'open', 'visit', 'engaged', 'edit'].includes(kind)) return;
    this.data.events.push({ path: key, at: Date.now(), kind, until, lane });
    return this.store.save(this.data);
  }
  endRead() {
    if (this.reading && Date.now() - this.reading.start >= 45000)
      void this.record(this.reading.path, 'engaged');
    this.reading = undefined;
  }
  startRead(f: TFile | null, focus = false) {
    this.endRead();
    if (!this.cfg.track || !f || !this.valid(f) || !this.notes.has(f.path)) return;
    if (!focus) void this.record(f.path, this.clicked === f.path ? 'open' : 'visit');
    if (document.hasFocus() && !document.hidden) this.reading = { path: f.path, start: Date.now() };
  }
  changed(p: string, type: 'modify' | 'create' | 'delete') {
    const isDaily = this.cfg.diary && p === this.dailyPath();
    if (isDaily && type === 'delete') {
      const d = this.data.days[today()];
      if (d?.written === p) {
        d.awaitingRecreation = true;
        void this.store.save(this.data);
      }
    }
    if (!isDaily && !this.permitted(p)) return;
    if (type === 'modify') this.dirty.add(p);
    // A template can populate the anchor after the file is created.
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => void this.refresh(false).catch(report), 1200);
  }
  rename(old: string, next: string) {
    if (
      !this.cfg.roots.length ||
      (!allowed(old, this.cfg.roots, this.cfg.excluded) && !allowed(next, this.cfg.roots, this.cfg.excluded))
    )
      return;
    const moved = (p: string) => (within(p, old) ? next + p.slice(old.length) : p);
    const remap = (p: string) => (this.permitted(moved(p)) ? moved(p) : p);
    for (const e of this.data.events) e.path = remap(e.path);
    for (const d of Object.values(this.data.days)) {
      for (const c of d.items) c.path = remap(c.path);
      d.replaced = d.replaced.map(remap);
    }
    void this.store.save(this.data);
    void this.refresh(true).catch(report);
  }
  refresh(full: boolean) {
    const result = this.work.then(() => this.scan(full));
    this.work = result.then(() => {}, report);
    return result;
  }
  async scan(full: boolean) {
    const cfg = this.cfg;
    if (!this.alive || !cfg.roots.length) {
      this.notes.clear();
      this.render();
      return;
    }
    const { vault, metadataCache: mc } = this.app;
    const entries = files(this.app, cfg.roots, cfg.excluded).filter((f) => this.valid(f));
    const paths = new Set(entries.map((x) => x.path));
    const next = new Map<string, Note>();
    const edited: string[] = [];
    const dirty = new Set(this.dirty);
    this.dirty.clear();
    for (const f of entries) {
      if (!this.alive || cfg !== this.cfg) return;
      const old = this.notes.get(f.path);
      const links = Object.keys(mc.resolvedLinks[f.path] || {}).filter((l) => paths.has(l));
      if (!full && old && old.modified === f.stat.mtime && !dirty.has(f.path)) {
        next.set(f.path, { ...old, links });
        continue;
      }
      const cache = mc.getFileCache(f),
        fm = cache?.frontmatter || {};
      const text = await vault.cachedRead(f);
      const paragraphs = clean(text);
      const summary = String(fm[cfg.summaryKey] || '').trim();
      if (!paragraphs.length && !summary) continue;
      const title = String(fm.title || f.basename);
      const note: Note = {
        path: f.path,
        title,
        summary,
        paragraphs,
        words: words([title, summary, ...paragraphs].join(' ')),
        tags: cache ? (getAllTags(cache) || []).map((x) => x.slice(1)) : [],
        links,
        star: !!(cfg.starKey && fm[cfg.starKey]),
        date: dateOf(String(fm[cfg.dateKey] || '')) || dateOf(f.basename),
        created: f.stat.ctime,
        modified: f.stat.mtime,
        folder: f.path.split('/').length > 1 ? f.path.split('/')[0] : '/',
      };
      if (old && dirty.has(f.path) && old.paragraphs.join('\n') !== paragraphs.join('\n'))
        edited.push(f.path);
      next.set(f.path, note);
    }
    if (!this.alive || cfg !== this.cfg) return;
    this.notes = next;
    this.loaded = true;
    if (cfg.track) for (const path of edited) this.data.events.push({ path, at: Date.now(), kind: 'edit' });
    const key = today();
    this.current = key;
    let d = this.data.days[key];
    if (!d || (!d.items.length && !d.replaced.length)) {
      const items = select(
        [...next.values()],
        this.data,
        new Date(),
        t('中', 'en') === '中',
        [],
        cfg.diary ? [this.dailyPath()] : [],
      );
      d = { items, generated: new Date().toISOString(), replaced: [] };
      this.data.days[key] = d;
      await this.store.save(this.data);
    } else if (edited.length && cfg.track) await this.store.save(this.data);
    this.render();
    if (cfg.diary && d.items.length) await this.write(d, false);
  }
  dailyPath(c = this.cfg) {
    return join(c.folder, moment().format(c.format) + '.md');
  }
  dailyLinks(items: Card[], path: string, cfg = this.cfg) {
    return items.map(({ path: source }) => {
      const target = this.app.vault.getFileByPath(source);
      if (!target || !this.valid(target, cfg) || !this.notes.has(source))
        throw Error(t('推荐已移出范围', 'Recommendation outside scope'));
      return this.app.fileManager.generateMarkdownLink(target, path);
    });
  }
  async write(d: Day, replace: boolean) {
    const c = this.cfg;
    if (!c.diary || this.data.days[today()] !== d) return;
    const path = checkPath(this.dailyPath());
    if (c.excluded.some((x) => within(path, x))) throw Error(t('日记已排除', 'Excluded diary'));
    const f = this.app.vault.getFileByPath(path);
    if (!f) {
      if (replace) throw Error(t('今日日记不存在', 'No daily note'));
      return;
    }
    if (!replace && !needsDailyWrite(d, path, f.stat.ctime)) return;
    if (!this.valid(f, { ...c, roots: ['/'] })) throw Error(t('日记已排除', 'Excluded diary'));
    const snapshot = structuredClone(d);
    const links = this.dailyLinks(snapshot.items, path);
    const checkTarget = () => {
      if (
        this.cfg !== c ||
        !this.alive ||
        !c.diary ||
        this.data.days[today()] !== d ||
        this.app.vault.getFileByPath(path) !== f
      )
        throw Error(t('日记目标已变化', 'Daily note changed'));
    };
    await this.app.vault.process(f, (text) => {
      checkTarget();
      return insert(text, snapshot, c, links, replace);
    });
    checkTarget();
    d.written = path;
    d.writtenCtime = f.stat.ctime;
    delete d.awaitingRecreation;
    await this.store.save(this.data);
  }
  async swap(d: Day, c: Card, kind: 'swap' | 'never' | 'later' | 'unrelated' = 'swap', days = 0) {
    if (d !== this.data.days[today()] || !this.notes.has(c.path)) throw Error('Stale card');
    const success = replaceCard(
      d,
      c,
      [...this.notes.values()],
      this.data,
      new Date(),
      t('中', 'en') === '中',
      this.dailyPath(),
      kind !== 'swap',
    );
    if (!success) new Notice(t('没有其他合适的笔记', 'No other eligible notes'));
    if (success || kind !== 'swap')
      await this.record(c.path, kind, days ? Date.now() + days * 86400000 : undefined, c.lane);
    this.render();
  }
  async configure(cfg: Config) {
    for (const path of [...cfg.roots, ...cfg.excluded]) checkPath(path);
    if (!cfg.roots.length || cfg.roots.some((x) => !this.app.vault.getFolderByPath(x) && x !== '/'))
      throw Error(t('请选择有效目录', 'Choose valid folders'));
    if (![cfg.count, cfg.cooldown, cfg.age].every((x) => Number.isSafeInteger(x) && x >= 0) || cfg.count < 1)
      throw Error('Invalid numbers');
    if (cfg.diary) {
      checkPath(cfg.folder);
      checkPath(this.dailyPath(cfg));
      if (
        !cfg.heading ||
        !cfg.format ||
        cfg.excluded.some((d) => within(this.dailyPath(cfg), d)) ||
        cfg.heading.includes('<!--')
      )
        throw Error(t('请检查日记设置和范围', 'Check daily note settings and scope'));
    }
    this.data.config = cfg;
    this.notes.clear();
    this.loaded = false;
    this.reading = undefined;
    await this.store.save(this.data);
    await this.refresh(true);
  }
}
class Panel extends ItemView {
  key = '';
  observer?: IntersectionObserver;
  constructor(
    l: WorkspaceLeaf,
    public p: Recall,
  ) {
    super(l);
  }
  getViewType() {
    return view;
  }
  getDisplayText() {
    return t('每日回顾', 'Daily recall');
  }
  getIcon() {
    return 'history';
  }
  async onOpen() {
    this.render();
  }
  async onClose() {
    this.observer?.disconnect();
  }
  render() {
    const el = this.contentEl,
      p = this.p;
    this.observer?.disconnect();
    el.empty();
    el.addClass('standalone-pane');
    const key = this.key || today(),
      hist = key !== today();
    el.createEl('h3', { text: hist ? key : t('今日回顾', 'Daily recall') });
    const a = el.createDiv({ cls: 'sp-actions' });
    button(a, t('偏好设置', 'Preferences'), () => new Preferences(p).open());
    if (!p.cfg.roots.length) {
      el.createEl('p', {
        text: t('选择一个或多个目录，开始离线回顾。', 'Choose folders to start offline recall.'),
      });
      return;
    }
    if (!p.loaded) {
      el.createEl('p', { text: t('正在读取本地笔记', 'Reading local notes') });
      return;
    }
    const dates: Record<string, string> = { '': t('今天', 'Today') };
    for (const k of Object.keys(p.data.days).sort().reverse()) if (k !== today()) dates[k] = k;
    field(
      el,
      t('历史', 'History'),
      this.key,
      (v) => {
        this.key = v;
        this.render();
      },
      dates,
    );
    const d = p.data.days[key];
    const cards = d?.items.filter((c) => p.notes.has(c.path) && p.permitted(c.path)) || [];
    el.createDiv({ cls: 'sp-meta', text: key + ' · ' + cards.length + t(' 篇推荐', ' notes') });
    if (!cards.length)
      el.createEl('p', {
        text: t(
          '暂无符合条件的历史笔记，请检查范围、日期和冷却期。',
          'No eligible notes. Check scope, dates and cooldown.',
        ),
      });
    this.observer = new IntersectionObserver(
      (entries) => {
        if (document.hidden || !document.hasFocus() || hist || key !== today()) return;
        for (const e of entries)
          if (e.isIntersecting) {
            const path = (e.target as HTMLElement).dataset.path!;
            if (
              !p.data.events.some(
                (x) => x.kind === 'shown' && x.path === path && dayKey(new Date(x.at)) === key,
              )
            )
              void p.record(path, 'shown');
          }
      },
      { threshold: 0.3 },
    );
    for (const c of cards) {
      const card = el.createDiv({ cls: 'sp-card' });
      card.dataset.path = c.path;
      const n = p.notes.get(c.path)!;
      card.createSpan({ cls: 'sp-tag', text: label(c.lane) });
      card.createEl('h4', { text: c.title });
      card.createDiv({ cls: 'sp-meta', text: [n.date, n.path].filter(Boolean).join(' · ') });
      card.createEl('p', { text: c.summary });
      card.createDiv({ cls: 'sp-meta', text: c.reason });
      const actions = card.createDiv({ cls: 'sp-actions' });
      button(
        actions,
        t('打开', 'Open'),
        async () => {
          const f = this.app.vault.getFileByPath(c.path);
          if (!f || !p.valid(f)) throw Error('Unavailable');
          p.clicked = c.path;
          try {
            await this.app.workspace.getLeaf('tab').openFile(f);
          } finally {
            p.clicked = '';
          }
        },
        true,
      );
      if (!hist) {
        const liked = p.data.events.some((x) => x.path === c.path && x.kind === 'like');
        button(actions, liked ? '✓ ' + t('有启发', 'Liked') : t('有启发', 'Inspiring'), async () => {
          await p.record(c.path, 'like');
          this.render();
        }).disabled = liked;
        button(actions, t('换一篇', 'Swap'), () => p.swap(d, c));
        const more = card.createEl('details');
        more.createEl('summary', { text: t('更多', 'More') });
        const line = more.createDiv({ cls: 'sp-actions' });
        button(line, t('不相关', 'Not relevant'), () => p.swap(d, c, 'unrelated'));
        for (const days of [3, 7, 30])
          button(line, days + t(' 天后', ' days'), () => p.swap(d, c, 'later', days));
        button(line, t('不再推荐', 'Hide'), () => p.swap(d, c, 'never'));
        this.observer.observe(card);
      }
    }
    if (!hist && p.cfg.diary && cards.length)
      button(el, t('预览并更新日记', 'Preview diary update'), () => {
        const m = new Modal(this.app);
        m.titleEl.setText(p.dailyPath());
        m.contentEl.createEl('pre', {
          text: dailyBlock(p.cfg.heading, d.items, p.dailyLinks(d.items, p.dailyPath())),
        });
        button(m.contentEl, t('替换今日回顾区块', 'Replace daily block'), async () => {
          await p.write(d, true);
          m.close();
        });
        m.open();
      });
    const hidden = new Set<string>();
    for (const x of p.data.events)
      if (x.kind === 'never' || (x.kind === 'later' && (x.until || 0) > Date.now())) hidden.add(x.path);
      else if (x.kind === 'restore') hidden.delete(x.path);
    if (hidden.size) {
      const more = el.createEl('details');
      more.createEl('summary', { text: t('恢复推荐', 'Restore hidden notes') });
      for (const path of hidden)
        if (p.notes.has(path))
          button(more, path, async () => {
            await p.record(path, 'restore');
            this.render();
          });
    }
  }
}
class Preferences extends Modal {
  constructor(public p: Recall) {
    super(p.app);
  }
  onOpen() {
    const el = this.contentEl,
      p = this.p,
      c = structuredClone(p.cfg);
    el.addClass('sp-dialog');
    this.titleEl.setText(t('回顾偏好', 'Recall preferences'));
    el.createEl('p', {
      text: t(
        '目录用逗号分隔，/ 表示仓库根目录。今日推荐保持不变，范围之外的卡片立即隐藏。',
        'Use comma-separated paths or / for the vault. Today stays fixed. Out-of-scope cards are hidden immediately.',
      ),
    });
    field(el, t('回顾目录', 'Folders'), c.roots.join(', '), (v) => (c.roots = list(v)));
    const picker = field(el, t('添加目录', 'Add folder'), '', () => {}, {
      '': '…',
      '/': '/',
      ...Object.fromEntries(
        this.app.vault
          .getAllFolders()
          .filter((f) => !c.excluded.some((x) => within(f.path, x)))
          .map((f) => [f.path, f.path]),
      ),
    });
    picker.oninput = () => {
      if (!picker.value) return;
      c.roots = [...new Set([...c.roots, picker.value])];
      el.querySelector('input')!.value = c.roots.join(', ');
      picker.value = '';
    };
    field(el, t('排除目录', 'Excluded folders'), c.excluded.join(', '), (v) => (c.excluded = list(v)));
    field(
      el,
      t('排除文件名（含 .md）', 'Ignore filenames (.md)'),
      c.ignored.join(', '),
      (v) => (c.ignored = list(v)),
    );
    field(
      el,
      t('排除标签', 'Ignore tags'),
      c.tags.join(', '),
      (v) => (c.tags = list(v).map((x) => x.replace(/^#/, ''))),
    );
    field(el, t('排除标志属性', 'Exclude flag property'), c.excludeKey, (v) => (c.excludeKey = v));
    field(el, t('每日篇数', 'Notes per day'), String(c.count), (v) => (c.count = Number(v)));
    field(el, t('至少多少天前', 'Minimum age in days'), String(c.age), (v) => (c.age = Number(v)));
    field(el, t('冷却天数', 'Cooldown days'), String(c.cooldown), (v) => (c.cooldown = Number(v)));
    field(el, t('日期属性', 'Date property'), c.dateKey, (v) => (c.dateKey = v));
    field(el, t('摘要属性', 'Summary property'), c.summaryKey, (v) => (c.summaryKey = v));
    field(el, t('重要标志属性', 'Highlight property'), c.starKey, (v) => (c.starKey = v));
    toggle(
      el,
      t('在本机记录展示、打开和阅读', 'Record local impressions and reading'),
      c.track,
      (v) => (c.track = v),
    );
    const diary = el.createEl('details');
    diary.open = c.diary;
    diary.createEl('summary', { text: t('写入已有日记', 'Write to existing daily notes') });
    toggle(diary, t('自动写入', 'Automatic insertion'), c.diary, (v) => (c.diary = v));
    field(diary, t('日记目录', 'Folder'), c.folder, (v) => (c.folder = v));
    field(diary, t('日期格式', 'Date format'), c.format, (v) => (c.format = v));
    if (!c.heading) c.heading = t('今日回顾', 'Daily recall');
    field(diary, t('回顾标题', 'Heading'), c.heading, (v) => (c.heading = v));
    field(diary, t('插入锚点（留空追加）', 'Anchor (blank appends)'), c.anchor, (v) => (c.anchor = v));
    const example = diary.createEl('pre');
    button(diary, t('预览日记', 'Preview diary'), () => {
      const d = p.data.days[today()];
      const path = checkPath(p.dailyPath(c));
      const cards = d?.items.filter((x) => p.notes.has(x.path)) ?? [];
      example.setText(path + '\n' + dailyBlock(c.heading, cards, p.dailyLinks(cards, path, c)));
    });
    const a = el.createDiv({ cls: 'sp-actions' });
    button(
      a,
      t('保存并刷新', 'Save and refresh'),
      async () => {
        await p.configure(c);
        this.close();
        await p.open();
      },
      true,
    );
    button(a, t('清除本地历史', 'Clear local history'), () => {
      const m = new Modal(this.app);
      m.titleEl.setText(
        t('清除回顾快照、反馈和行为记录？', 'Clear snapshots, feedback and reading history?'),
      );
      button(m.contentEl, t('确认清除', 'Confirm clear'), async () => {
        await p.work;
        p.data = { config: p.cfg, days: {}, events: [] };
        await p.store.save(p.data);
        await p.store.save(p.data);
        p.render();
        m.close();
        this.close();
      });
      m.open();
    });
    const size = el.createEl('p');
    void p.store
      .size()
      .then((n) => size.setText(n + ' KiB'))
      .catch(report);
  }
}
class Settings extends PluginSettingTab {
  constructor(public p: Recall) {
    super(p.app, p);
  }
  display() {
    this.containerEl.empty();
    button(this.containerEl, t('回顾偏好', 'Recall preferences'), () => new Preferences(this.p).open(), true);
  }
}
