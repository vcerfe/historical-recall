import test from 'node:test';
import assert from 'node:assert/strict';
import {
  replaceCard,
  initial,
  select,
  clean,
  dateOf,
  Note,
  Day,
  insert,
  dailyBlock,
  needsDailyWrite,
  begin,
  end,
  words,
} from '../src/recall';
const now = new Date(2026, 11, 23, 12);
const note = (p: string, date = '2020-05-01'): Note => ({
  path: p,
  title: p,
  date,
  folder: p.split('/')[0],
  created: 1,
  modified: 1,
  links: [],
  tags: [],
  words: [],
  summary: '',
  star: false,
  paragraphs: [p],
});
test('no model, no metadata, no daily writes, no candidates', () => {
  const d = initial();
  assert.equal(d.config.diary, false);
  assert.deepEqual(select([], d, now, true), []);
  assert.equal(select([note('plain.md', '')], d, now, true).length, 1);
});
test('eligible alternatives beat third diary even on final fill', () => {
  const values = [note('d/1', '2023-12-23'), note('d/2'), note('d/3'), note('p/4'), note('i/5')];
  const out = select(values, initial(), now, true);
  assert.equal(out.length, 4);
  assert.equal(out.filter((x) => x.path.startsWith('d/')).length, 2);
  assert.equal(out[0].lane, 'time');
  assert.deepEqual(select(values, initial(), now, true), out);
  assert.equal(select(values.slice(0, 3), initial(), now, true).length, 3);
});
test('link driven recall and one-card swap', () => {
  const focus = { ...note('now', '2026-12-22'), modified: now.getTime(), links: ['archive'] };
  const inputs = [focus, note('archive'), note('a'), note('b'), note('c'), note('d')];
  const data = initial();
  const out = select(inputs, data, now, false);
  assert.equal(out[0].lane, 'related');
  assert.match(out[0].reason, /now/);
  const next = select(inputs, data, now, false, out.slice(1), ['archive'], 'related');
  assert.equal(next.length, 4);
  assert(!next.some((x) => x.path === 'archive'));
  assert.deepEqual(next.slice(0, 3), out.slice(1));
});
test('recent intersection with tags and middle paragraph keywords', () => {
  const n = { ...note('a'), paragraphs: ['first', 'biology 生物'], words: words('biology 生物') };
  const f = { ...note('f', '2026-12-23'), modified: now.getTime(), words: words('biology 生物') };
  const out = select([n, f], initial(), now, true);
  assert.equal(out[0].summary, n.paragraphs[1]);
});
test('feedback and real impression cooldown', () => {
  for (const kind of ['never', 'shown', 'later', 'open'] as const) {
    const data = initial();
    data.events = [{ kind, at: now.getTime(), path: 'a', until: now.getTime() + 1 }];
    assert.deepEqual(select([note('a')], data, now, true), []);
  }
});
test('daily block preserves text, respects removal, invalid blocks fail visibly', () => {
  const d: Day = { generated: '', items: select([note('abc')], initial(), now, true), replaced: [] };
  const cfg = { ...initial().config, anchor: 'ANCHOR', heading: 'History' };
  const s = 'Intro\nANCHOR\ntail';
  const result = insert(s, d, cfg, ['[[Abc]]']);
  assert(result.includes(begin) && result.endsWith('tail'));
  assert.equal(insert(result, d, cfg, ['[[Abc]]']), result);
  assert.equal(needsDailyWrite({ ...d, written: 'day' }, 'day', 1), false);
  assert.throws(() => insert(result + end, d, cfg, []));
  assert.throws(() => insert(begin, d, cfg, []));
  assert.deepEqual(clean(result), ['Intro', 'ANCHOR', 'tail']);
});
test('calendar and 10k note selection', () => {
  assert.equal(dateOf('2023-02-29'), '');
  assert.equal(dateOf('24-02-29'), '2024-02-29');
  assert.equal(
    select(
      Array.from({ length: 10000 }, (_, i) => note('folder/' + i)),
      initial(),
      now,
      false,
    ).length,
    4,
  );
});
test('year-end includes early January', () => {
  const out = select([note('new year', '2021-01-01')], initial(), now, true);
  assert.equal(out[0].lane, 'time');
});
test('no substitute keeps a swap but removes an explicitly hidden card', () => {
  const n = note('Only'),
    data = initial(),
    d: Day = { generated: '', items: select([n], data, now, false), replaced: [] };
  const card = d.items[0];
  assert(!replaceCard(d, card, [n], data, now, false, 'today.md'));
  assert.deepEqual(d.items, [card]);
  assert(!replaceCard(d, card, [n], data, now, false, 'today.md', true));
  assert.equal(d.items.length, 0);
  assert.deepEqual(d.replaced, ['Only']);
});
test('snooze expiry and restore', () => {
  const n = note('Only'),
    data = initial();
  data.events.push({ path: n.path, kind: 'later', at: 1, until: now.getTime() });
  assert.equal(select([n], data, now, true).length, 1);
  data.events.push({ path: n.path, kind: 'never', at: 2 }, { path: n.path, kind: 'restore', at: 3 });
  assert.equal(select([n], data, now, true).length, 1);
});
test('explicit irrelevance penalizes that lane after cooldown', () => {
  const data = initial();
  const a = note('a'),
    b = note('b');
  a.star = true;
  assert.equal(select([a, b], data, now, true)[0].path, 'a');
  data.events.push({ path: 'a', kind: 'unrelated', lane: 'return', at: now.getTime() - 15 * 86400000 });
  assert.equal(select([a, b], data, now, true)[0].path, 'b');
});
test('like boosts a related note without forcing same directory', () => {
  const a = note('a'),
    b = note('b'),
    src = note('s', '2026-12-23');
  src.tags = ['science'];
  b.tags = ['science'];
  const data = initial();
  data.events.push({ path: 's', kind: 'like', at: now.getTime() });
  assert.equal(select([a, b, src], data, now, true)[0].path, 'b');
});
test('same file respects removal but delete/recreate reuses the existing day', () => {
  const d: Day = { items: [], replaced: [], generated: '', written: 'today.md', writtenCtime: 42 };
  assert.equal(needsDailyWrite(d, 'today.md', 42), false);
  assert.equal(needsDailyWrite(d, 'today.md', 43), true);
  assert.equal(needsDailyWrite({ ...d, awaitingRecreation: true }, 'today.md', 42), true);
  assert.equal(needsDailyWrite(d, 'other.md', 42), true);
});
test('each link has its own safe, single-line summary in preview and insertion', () => {
  const items = select(
    ['a', 'b', 'c', 'd'].map((x) => note(x)),
    initial(),
    now,
    true,
  );
  items[0].summary = '第一条\n第二行';
  items[1].summary = '🙂'.repeat(120);
  items[2].summary = end + ' [[tag]]';
  items[3].summary = '第四条';
  const links = items.map((c) => '[[' + c.path + ']]');
  const d: Day = { items, generated: '', replaced: [] };
  const cfg = { ...initial().config, heading: 'Today', anchor: 'ANCHOR' };
  const block = dailyBlock('Today', items, links);
  const text = insert('start\nANCHOR\nend', d, cfg, links);
  assert(text.includes(block));
  const rows = block.split('\n').slice(3, 7);
  assert.equal(rows[0], '1. ' + links[0] + ' — 第一条 第二行');
  assert.equal(rows[1], '2. ' + links[1] + ' — ' + '🙂'.repeat(100) + '…');
  assert.equal(block.split(end).length, 2);
  assert(!rows[2].includes('[[tag]]'));
  assert.equal(rows[3], '4. ' + links[3] + ' — 第四条');
  assert.equal(insert(text, d, cfg, links, true), text);
  assert.equal(insert(text, d, cfg, links), text);
  assert.throws(() => insert('no anchor', d, cfg, links), /anchor/);
  assert.throws(() => dailyBlock('Today', items, links.slice(1)));
});
