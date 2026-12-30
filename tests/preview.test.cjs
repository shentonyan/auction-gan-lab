// Run with node --test tests/preview.test.cjs (Node 18+, no packages).
const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const app = fs.readFileSync(path.join(__dirname, '../app.js'), 'utf8');

// Exercise the browser event handlers and intercept the actual CSV Blob.
async function preview(tf) {
  const nodes = new Map();
  const timers = new Map();
  let csv;
  function get(id) {
    if (!nodes.has(id)) nodes.set(id, {
      style: {}, classList: { add() {}, remove() {}, toggle() {} },
      getBoundingClientRect() { return { width: 0, height: 0 }; },
      addEventListener(type, fn) { this[type] = fn; }
    });
    return nodes.get(id);
  }
  Object.assign(get('bidders'), { min: 2, max: 20, value: '8' });
  Object.assign(get('noise'), { min: 0, max: 40, value: '0' });
  get('market').value = 'uniform';
  const document = {
    body: Object.assign(get('body'), { appendChild() {} }),
    getElementById: get, querySelectorAll: () => [],
    createElement: () => ({ click() {}, remove() {} })
  };
  vm.runInNewContext(app, {
    document, window: { tf, addEventListener() {} }, Blob,
    URL: { createObjectURL(blob) { csv = blob.text(); return 'blob:test'; } },
    setTimeout(fn, ms) { timers.set(ms, fn); return ms; },
    clearTimeout(ms) { timers.delete(ms); },
  });
  await new Promise(resolve => setImmediate(resolve));
  return {
    get,
    settle: () => timers.get(180)(),
    exportCsv() { get('exportCsv').click(); return csv; }
  };
}

for (const [cause, tf] of [
  ['missing script', undefined],
  ['backend rejected', { ready: async () => { throw Error('unavailable'); } }],
  ['model setup failed', { ready: async () => {}, input() { throw Error('unsupported'); } }]
]) {
  test(`market-only export after ${cause} and reset`, async () => {
    const { get, settle, exportCsv } = await preview(tf);
    for (const n of [8, 4]) {
      if (n === 4) {
        get('bidders').value = '4';
        get('bidders').input();
        assert.equal(get('exportCsv').disabled, true);
        settle();
      }
      assert.equal(get('exportCsv').disabled, false);
      for (const id of ['trainButton', 'stepButton', 'stopButton']) assert.equal(get(id).disabled, true);
      assert.equal(get('fakeRevenue').textContent, '—');
      assert.equal(get('fakeEfficiency').textContent, '—');
      const csv = await exportCsv();
      assert.match(csv, /# 样本状态,仅模拟市场/);
      const lines = csv.split('\r\n');
      assert.match(lines[0], /# 生成样本迭代,—$/);
      assert.equal(lines[13], '');
      assert.equal(lines[14], '来源,序号,估值,报价,折扣率');
      assert.match(csv, /# 平均成交价 · 生成,—/);
      assert.doesNotMatch(csv, /^generated,/m);
      const rows = csv.split('\r\n').filter(row => row.startsWith('market,'));
      assert.equal(rows.length, 256);
      for (const row of rows) assert.equal(Number(row.split(',')[4]), (n - 1) / n);
    }
  });
}
