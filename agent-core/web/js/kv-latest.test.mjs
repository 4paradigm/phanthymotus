import assert from 'node:assert/strict';
import test from 'node:test';
import { KvLatestRenderer } from './renderers/kv-latest.js';

function element() {
  return {
    className: '',
    style: {},
    textContent: '',
    children: [],
    classList: { remove() {}, add() {} },
    appendChild(child) { this.children.push(child); },
    remove() {},
    get offsetWidth() { return 1; },
  };
}

function renderer(topic) {
  const root = element();
  const oldDocument = globalThis.document;
  globalThis.document = { createElement: element };
  const instance = Object.assign(Object.create(Object.getPrototypeOf(KvLatestRenderer)), KvLatestRenderer);
  instance.mount(root, 'dashboard', topic);
  instance.restoreDocument = () => { globalThis.document = oldDocument; };
  return instance;
}

test('gas latest view uses fixed English labels and keeps zero values', () => {
  const instance = renderer('/lynx_m20/gas_sensor');
  try {
    instance.onData(new TextEncoder().encode(JSON.stringify({
      co: 0, h2s: 1.25, o2: 20.9, ex: 0, co2: 400, nox: 0.5,
      co_unit: 'PPM', h2s_unit: 'PPM', o2_unit: '%VOL', ex_unit: '%LEL',
      co2_unit: 'PPM', nox_unit: 'PPM', state: 'running', fresh: true,
    })));

    assert.deepEqual(Object.keys(instance._cells), ['co', 'h2s', 'o2', 'ex', 'co2', 'nox', 'state']);
    assert.deepEqual(Object.fromEntries(Object.entries(instance._cells).map(([key, cell]) => [
      key, [cell.el.children[0].textContent, cell.valueEl.textContent],
    ])), {
      co: ['Carbon Monoxide', '0 ppm'],
      h2s: ['Hydrogen Sulfide', '1.25 ppm'],
      o2: ['Oxygen', '20.9 %VOL'],
      ex: ['Combustible Gas', '0 %LEL'],
      co2: ['Carbon Dioxide', '400 ppm'],
      nox: ['Nitrogen Oxides', '0.5 ppm'],
      state: ['Status', 'Live'],
    });
  } finally {
    instance.restoreDocument();
  }
});

test('gas latest view blanks stale values and leaves other topics unchanged', () => {
  const gas = renderer('/lynx_m20/gas_sensor');
  try {
    gas.onData(new TextEncoder().encode(JSON.stringify({ co: 3, state: 'running', fresh: false })));
    assert.equal(gas._cells.co.valueEl.textContent, '—');
    assert.equal(gas._cells.state.valueEl.textContent, 'Waiting for data');

    const other = renderer('/lynx_m20/battery');
    try {
      other.onData(new TextEncoder().encode(JSON.stringify({ co: 0, co_unit: 'PPM' })));
      assert.deepEqual(Object.keys(other._cells), ['co', 'co_unit']);
      assert.equal(other._cells.co.valueEl.textContent, '0');
    } finally {
      other.restoreDocument();
    }
  } finally {
    gas.restoreDocument();
  }
});
