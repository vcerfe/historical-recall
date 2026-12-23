export interface Config {
  roots: string[];
  excluded: string[];
  ignored: string[];
  tags: string[];
  excludeKey: string;
  count: number;
  cooldown: number;
  age: number;
  dateKey: string;
  summaryKey: string;
  starKey: string;
  track: boolean;
  diary: boolean;
  folder: string;
  format: string;
  heading: string;
  anchor: string;
}
export const defaults = (): Config => ({
  roots: [],
  excluded: [],
  ignored: [],
  tags: [],
  excludeKey: '',
  count: 4,
  cooldown: 14,
  age: 14,
  dateKey: 'date',
  summaryKey: 'summary',
  starKey: '',
  track: true,
  diary: false,
  folder: '/',
  format: 'YYYY-MM-DD',
  heading: '',
  anchor: '',
});
export type Lane = 'time' | 'related' | 'return' | 'explore';
export interface Card {
  path: string;
  title: string;
  summary: string;
  reason: string;
  lane: Lane;
}
export interface Day {
  items: Card[];
  replaced: string[];
  written?: string;
  writtenCtime?: number;
  awaitingRecreation?: boolean;
  generated: string;
}
export interface Event {
  path: string;
  at: number;
  lane?: Lane;
  kind:
    | 'unrelated'
    | 'shown'
    | 'open'
    | 'visit'
    | 'engaged'
    | 'edit'
    | 'like'
    | 'never'
    | 'restore'
    | 'later'
    | 'swap';
  until?: number;
}
export interface Data {
  config: Config;
  days: Record<string, Day>;
  events: Event[];
}
export const initial = (): Data => ({ config: defaults(), days: {}, events: [] });
export interface Note {
  path: string;
  title: string;
  date: string;
  created: number;
  modified: number;
  folder: string;
  tags: string[];
  links: string[];
  star: boolean;
  words: string[];
  paragraphs: string[];
  summary: string;
}
export const begin = '<!-- RECALL:BEGIN daily -->',
  end = '<!-- RECALL:END daily -->';
export function clean(s: string) {
  return s
    .replace(/\r\n/g, '\n')
    .replace(/^---\n[\s\S]*?\n---(?:\n|$)/, '')
    .replace(/<!-- RECALL:BEGIN daily -->[\s\S]*?<!-- RECALL:END daily -->/g, '')
    .replace(/<!--[\s\S]*?-->|<%[\s\S]*?%>|\x60\x60\x60[\s\S]*?\x60\x60\x60/g, '')
    .replace(/!\[\[.*?\]\]|!\[.*?\]\(.*?\)/g, '')
    .replace(/\[([^\]]*)\]\([^)]+\)/g, '$1')
    .replace(/\[\[(?:[^|\]]*\|)?([^\]]+)\]\]/g, '$1')
    .replace(/^\s*[-*] \[[ xX]\]\s*$/gm, '')
    .split('\n')
    .map((x) => x.replace(/^\s*#{1,6}\s+/, '').trim())
    .filter(Boolean);
}
export function words(text: string) {
  const tokens = new Set<string>();
  for (const m of text.toLowerCase().matchAll(/\p{Script=Han}{2,}|[\p{L}\p{N}]{2,}/gu)) {
    const term = m[0];
    if (/\p{Script=Han}/u.test(term)) {
      for (let i = 0; i + 1 < term.length; i++) tokens.add(term.slice(i, i + 2));
    } else if (!/^\d+$/.test(term)) tokens.add(term);
  }
  return [...tokens];
}
export const dayKey = (d: Date) =>
  [d.getFullYear(), String(d.getMonth() + 1).padStart(2, '0'), String(d.getDate()).padStart(2, '0')].join(
    '-',
  );
export function dateOf(value: string) {
  const m = value.match(/(?:^|\D)(\d{4}|\d{2})[-./年](\d{1,2})[-./月](\d{1,2})(?!\d)/);
  if (!m) return '';
  const y = Number(m[1]) + (m[1].length === 2 ? 2000 : 0),
    d = new Date(y, +m[2] - 1, +m[3]);
  return d.getFullYear() === y && d.getMonth() === +m[2] - 1 && d.getDate() === +m[3] ? dayKey(d) : '';
}
const ordinal = (k: string) => Date.parse(k + 'T00:00:00Z') / 86400000;
const atDay = (time: number) => ordinal(dayKey(new Date(time)));
function random(seed: string) {
  let n = 2166136261;
  for (let i = 0; i < seed.length; i++) n = Math.imul(n ^ seed.charCodeAt(i), 16777619);
  n = Math.imul(n ^ (n >>> 16), 2246822507);
  return (n >>> 0) / 4294967296;
}
export function select(
  notes: Note[],
  data: Data,
  now: Date,
  zh: boolean,
  keep: Card[] = [],
  omit: string[] = [],
  preferred?: Lane,
): Card[] {
  const today = dayKey(now),
    d = ordinal(today),
    cfg = data.config;
  const byPath = new Map(notes.map((n) => [n.path, n]));
  const seen = new Map<string, number>(),
    read = new Map<string, number>(),
    muted = new Set<string>();
  const focus = new Map<string, Note>(),
    liked = new Set<string>(),
    counts = new Map<string, number>();
  const omitSet = new Set(omit);
  const penalties = new Map<string, number>();
  for (const e of data.events) {
    const n = byPath.get(e.path);
    if (!n) continue;
    const day = atDay(e.at);
    if (e.kind === 'unrelated' && e.lane)
      penalties.set(e.path + '|' + e.lane, 0.65 * Math.pow(0.5, Math.max(0, d - day) / 30));
    if (e.kind === 'never' || (e.kind === 'later' && (e.until || 0) > now.getTime())) muted.add(e.path);
    if (e.kind === 'restore') muted.delete(e.path);
    if (e.kind === 'shown' || e.kind === 'open' || e.kind === 'swap' || e.kind === 'unrelated') {
      seen.set(e.path, day);
      if (e.kind === 'shown') counts.set(e.path, (counts.get(e.path) || 0) + 1);
    }
    if (['visit', 'engaged', 'open'].includes(e.kind)) read.set(e.path, day);
    if (e.kind === 'like') liked.add(e.path);
    if (['engaged', 'edit', 'like'].includes(e.kind) && d - day <= 30) {
      focus.delete(n.path);
      focus.set(n.path, n);
    }
  }
  const recent = notes
    .filter((x) => d - atDay(x.modified) <= 30)
    .sort((a, b) => b.modified - a.modified)
    .slice(0, 6);
  const contexts = [...new Set([...focus.values()].reverse().slice(0, 8).concat(recent))].filter(
    (n) => !muted.has(n.path),
  );
  const inbound = new Map<string, number>();
  const frequencies = new Map<string, number>();
  for (const n of notes) {
    for (const l of n.links) inbound.set(l, (inbound.get(l) || 0) + 1);
    for (const word of n.words) frequencies.set(word, (frequencies.get(word) || 0) + 1);
  }
  const signals = contexts.map((n) => ({ n, words: new Set(n.words), links: new Set(n.links) }));
  const eligible = notes.flatMap((n) => {
    if (omitSet.has(n.path) || muted.has(n.path) || d - (seen.get(n.path) ?? -Infinity) < cfg.cooldown)
      return [];
    const created = n.date ? ordinal(n.date) : atDay(n.created);
    if (!Number.isFinite(created) || d - created < cfg.age) return [];
    const age = Math.max(0, d - Math.max(created, read.get(n.path) ?? 0, seen.get(n.path) ?? 0));
    const novelty = 1 / (1 + (counts.get(n.path) || 0));
    const value =
      Math.log1p(age) / 8 +
      Math.min(0.5, (inbound.get(n.path) || 0) * 0.08) +
      (n.star ? 0.4 : 0) +
      (liked.has(n.path) ? 0.2 : 0) +
      0.3 * novelty;
    let distance = Infinity;
    if (n.date && n.date.slice(0, 4) < today.slice(0, 4)) {
      const a = ordinal('2000' + n.date.slice(4)),
        b = ordinal('2000' + today.slice(4));
      distance = Math.min(Math.abs(a - b), 366 - Math.abs(a - b));
    }
    let related = 0,
      reason = '',
      needle = '';
    for (const s of signals) {
      if (s.n === n) continue;
      const direct = s.links.has(n.path) || n.links.includes(s.n.path);
      const shared = n.links.find((x) => s.links.has(x));
      const tag = n.tags.find((x) => s.n.tags.includes(x));
      const common = n.words.filter(
        (x) => s.words.has(x) && frequencies.get(x)! <= Math.max(2, notes.length * 0.25),
      );
      const score =
        ((direct ? 1 : 0) + (shared ? 0.6 : 0) + (tag ? 0.55 : 0) + Math.min(0.5, common.length * 0.14)) *
        (liked.has(s.n.path) ? 1.3 : 1);
      if (score > related) {
        related = score;
        needle = common[0] || '';
        reason =
          (direct
            ? zh
              ? '链接关联 · '
              : 'Linked to '
            : shared
              ? zh
                ? '共同引用 · '
                : 'Shared reference with '
              : tag
                ? '#' + tag + ' · '
                : needle + ' · ') + s.n.title;
      }
    }
    const dice = random(today + n.path);
    return [
      {
        n,
        age,
        reason,
        needle,
        scores: {
          time: distance <= 14 ? 1 - distance / 20 : 0,
          related,
          return: value,
          explore: novelty * 0.5 + dice * 0.4 + Math.min(age / 1000, 0.3),
        },
      },
    ];
  });
  const selected = keep.slice(),
    used = new Set(keep.map((x) => x.path));
  const lanes: Lane[] = preferred ? [preferred] : ['time', 'related', 'return', 'explore'];
  const ordered: Lane[] = [];
  const pick = (lane: Lane, strict: boolean) => {
    let best: (typeof eligible)[number] | undefined,
      max = -Infinity;
    for (const item of eligible) {
      if (used.has(item.n.path) || item.scores[lane] <= 0) continue;
      const same = selected.filter((x) => byPath.get(x.path)?.folder === item.n.folder).length;
      if (strict && same >= Math.ceil(cfg.count / 2)) continue;
      const similar = selected.some(
        (x) =>
          x.title === item.n.title ||
          (x.summary && x.summary === (item.n.summary || item.n.paragraphs[0]).slice(0, 180)),
      );
      const score =
        item.scores[lane] -
        (penalties.get(item.n.path + '|' + lane) || 0) -
        same * 0.18 -
        (similar ? 0.55 : 0) +
        random(today + '|' + lane + '|' + item.n.path) * 0.01;
      if (score > max) {
        best = item;
        max = score;
      }
    }
    if (!best) return false;
    const { n, age, reason, needle } = best;
    const why = {
      time: (zh ? '历史同期 · ' : 'Around this date · ') + n.date,
      related: reason,
      return:
        (n.star ? '★ ' : '') +
        (zh ? '距上次接触或记录 ' : 'Days since last seen or created · ') +
        age +
        (zh ? ' 天' : ''),
      explore: zh ? '探索较少遇见的内容' : 'Explore less familiar notes',
    };
    const paragraph =
      lane === 'related' && needle ? n.paragraphs.find((p) => p.toLowerCase().includes(needle)) : null;
    selected.push({
      path: n.path,
      title: n.title,
      summary: (n.summary || paragraph || n.paragraphs[0] || '').slice(0, 180),
      lane,
      reason: why[lane],
    });
    used.add(n.path);
    return true;
  };
  const target = preferred ? keep.length + 1 : cfg.count;
  for (const lane of lanes) if (selected.length < target && !pick(lane, true)) ordered.push(lane);
  while (selected.length < target && pick('explore', true)) {}
  for (const lane of ordered) if (selected.length < target) pick(lane, false);
  while (selected.length < target && pick('explore', false)) {}
  return selected;
}
export function needsDailyWrite(day: Day, path: string, ctime: number) {
  return (
    day.written !== path ||
    day.awaitingRecreation === true ||
    (day.writtenCtime !== undefined && day.writtenCtime !== ctime)
  );
}

function excerpt(summary: string) {
  const text = summary.replace(/\s+/gu, ' ').trim();
  const chars = Array.from(text);
  const brief = chars.length <= 100 ? text : chars.slice(0, 100).join('').trimEnd() + '…';
  return brief.replace(/([\\\[\]<>*_`~#|$%&])/gu, '\\$1');
}

export function dailyBlock(heading: string, items: Card[], links: string[], nl = '\n') {
  if (links.length !== items.length) throw Error('Daily links and summaries do not match');
  const rows = items.map((card, i) => {
    const preview = excerpt(card.summary);
    return i + 1 + '. ' + links[i] + (preview ? ' — ' + preview : '');
  });
  return [begin, '## ' + heading, '', ...rows, end].join(nl);
}

export function insert(text: string, day: Day, cfg: Config, links: string[], replace = false) {
  const nl = text.includes('\r\n') ? '\r\n' : '\n';
  const i = text.indexOf(begin),
    j = text.indexOf(end);
  if (i !== text.lastIndexOf(begin) || j !== text.lastIndexOf(end) || i < 0 !== j < 0 || i > j)
    throw Error('Damaged or duplicate daily block');
  if (i >= 0 && !replace) return text;
  const block = dailyBlock(cfg.heading, day.items, links, nl);
  if (i >= 0) return text.slice(0, i) + block + text.slice(j + end.length);
  if (cfg.anchor) {
    const pos = text.indexOf(cfg.anchor);
    if (pos < 0 || pos !== text.lastIndexOf(cfg.anchor)) throw Error('Missing or ambiguous anchor');
    const k = pos + cfg.anchor.length;
    return text.slice(0, k) + nl + nl + block + nl + text.slice(k);
  }
  return text + nl + nl + block + nl;
}
export function replaceCard(
  d: Day,
  card: Card,
  notes: Note[],
  data: Data,
  now: Date,
  zh: boolean,
  dayPath: string,
  remove = false,
) {
  const i = d.items.indexOf(card);
  if (i < 0) throw Error('Stale card');
  const keep = d.items.filter((x) => x !== card);
  const next = select(notes, data, now, zh, keep, [...d.replaced, card.path, dayPath], card.lane);
  const replacement = next.length > keep.length ? next.at(-1) : undefined;
  if (replacement || remove) {
    d.replaced.push(card.path);
    if (replacement) d.items[i] = replacement;
    else d.items.splice(i, 1);
  }
  return !!replacement;
}
