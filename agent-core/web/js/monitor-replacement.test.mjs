import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
const source = readFileSync(new URL('./monitor-dashboard.js', import.meta.url), 'utf8');
test('same-topic replacement disposes old resources before building its successor', () => {
  const calls = [], cards = new Map();
  cards.set('/a', {staleTimer:1,retryTimer:2,ws:{close(){assert.equal(cards.has('/a'),false);calls.push('close');}},renderer:{unmount(){calls.push('unmount');}},el:{remove(){calls.push('remove');}}});
  const body = source.slice(source.indexOf('function _createCard('), source.indexOf('  const el', source.indexOf('function _createCard(')));
  const fn = runInNewContext(body+'};_createCard', {_cards:cards,clearTimeout:id=>calls.push(id)});
  fn('/a'); assert.deepEqual(calls,[1,2,'close','unmount','remove']);
});
