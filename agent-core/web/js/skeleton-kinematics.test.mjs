import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

// Scene-graph math only: exercise the real model builder and live-data path
// without WebGL or network dependencies.
class Vector3 {
  constructor(x = 0, y = 0, z = 0) { this.set(x, y, z); }
  set(x, y, z) { Object.assign(this, { x, y, z }); return this; }
  copy(v) { return this.set(v.x, v.y, v.z); }
  clone() { return new Vector3().copy(this); }
  length() { return Math.hypot(this.x, this.y, this.z); }
  normalize() { return this.multiplyScalar(1 / (this.length() || 1)); }
  multiplyScalar(s) { return this.set(this.x * s, this.y * s, this.z * s); }
  add(v) { return this.set(this.x + v.x, this.y + v.y, this.z + v.z); }
  applyQuaternion(q) {
    const { x, y, z } = this;
    const tx = 2 * (q.y * z - q.z * y), ty = 2 * (q.z * x - q.x * z), tz = 2 * (q.x * y - q.y * x);
    return this.set(x + q.w * tx + q.y * tz - q.z * ty,
      y + q.w * ty + q.z * tx - q.x * tz, z + q.w * tz + q.x * ty - q.y * tx);
  }
}
class Quaternion {
  constructor() { Object.assign(this, { x: 0, y: 0, z: 0, w: 1 }); }
  setFromAxisAngle(axis, q) {
    const s = Math.sin(q / 2);
    Object.assign(this, { x: axis.x * s, y: axis.y * s, z: axis.z * s, w: Math.cos(q / 2) });
  }
  setFromUnitVectors(from, to) { this.direction = to.clone(); }
}
class Euler {
  constructor(x, y, z, order) { Object.assign(this, { x, y, z, order }); }
}
class Group {
  constructor() {
    this.position = new Vector3(); this.scale = new Vector3(1, 1, 1);
    this.quaternion = new Quaternion(); this.children = []; this.userData = {};
    this.rotation = { copy: ({ x, y, z, order }) => {
      this.eulerOrder = order;
      const a = Math.cos(x / 2), b = Math.cos(y / 2), c = Math.cos(z / 2);
      const d = Math.sin(x / 2), e = Math.sin(y / 2), f = Math.sin(z / 2);
      if (order === 'ZYX') Object.assign(this.quaternion,
        { x: d * b * c - a * e * f, y: a * e * c + d * b * f, z: a * b * f - d * e * c, w: a * b * c + d * e * f });
      else Object.assign(this.quaternion,
        { x: d * b * c + a * e * f, y: a * e * c - d * b * f, z: a * b * f + d * e * c, w: a * b * c - d * e * f });
    } };
  }
  add(child) { this.children.push(child); child.parent = this; }
}
class Mesh extends Group {
  constructor(geometry) { super(); this.geometry = geometry; }
}
class Geometry { translate() {} }
const three = { Vector3, Euler, Group, Mesh, CylinderGeometry: Geometry, SphereGeometry: Geometry, MeshPhongMaterial: class {} };
const element = (attributes, children = {}) => ({
  getAttribute: key => attributes[key] ?? null,
  querySelector: key => children[key] ?? null,
});

function build(joints) {
  const links = [...new Set(joints.flatMap(j => [j.parent, j.child]))].map(name => ({
    ...element({ name }), querySelectorAll: () => [],
  }));
  const jointNodes = joints.map(j => element({ name: j.name, type: j.type }, {
    parent: element({ link: j.parent }), child: element({ link: j.child }),
    origin: element({ xyz: j.xyz, rpy: j.rpy }), ...(j.axis ? { axis: element({ xyz: j.axis }) } : {}),
  }));
  const doc = { documentElement: { localName: 'robot' }, querySelector: () => null,
    querySelectorAll: key => key === 'link' ? links : jointNodes };
  const source = readFileSync(new URL('./renderers/skeleton.js', import.meta.url), 'utf8')
    .replace(/^import .*;\r?\n/gm, '').replace('export const SkeletonRenderer', 'const SkeletonRenderer');
  const renderer = new Function('THREE', 'DOMParser', `${source}\nreturn {...SkeletonRenderer};`)(three,
    class { parseFromString() { return doc; } });
  renderer._scene = new Group(); renderer._joints = {}; renderer._links = {};
  renderer._parseAndBuild('<robot/>');
  return renderer;
}
const send = (renderer, joints) => renderer.onData(new TextEncoder().encode(JSON.stringify({ joints })));
function worldPosition(object) {
  const p = object.position.clone();
  for (let parent = object.parent; parent; parent = parent.parent) p.applyQuaternion(parent.quaternion).add(parent.position);
  return [p.x, p.y, p.z];
}
function close(actual, expected) {
  actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < 1e-10, `${actual} != ${expected}`));
}

for (const robot of [
  { name: 'Cruzr Y1', lift: 'prismatic_joint', xyz: '0.0864 0 0.875', initial: .38, next: -.2 },
  { name: 'Panther', lift: 'body_joint', xyz: '0.162990589681692 0 0.498', initial: .62, next: .4 },
]) {
  test(`${robot.name}: lift readings move the whole upper body and keep its bone connected`, () => {
    const renderer = build([
      { name: robot.lift, type: 'prismatic', parent: 'base', child: 'torso', xyz: robot.xyz, axis: '0 0 1' },
      { name: 'shoulder', type: 'revolute', parent: 'torso', child: 'arm', xyz: '0 .2 .1', axis: '0 1 0' },
      { name: 'wrist_mount', type: 'fixed', parent: 'arm', child: 'wrist', xyz: '.4 0 0' },
    ]);
    const origin = robot.xyz.split(' ').map(Number);
    const lift = renderer._joints[robot.lift], bone = lift.userData.bone;
    assert.ok(bone);
    const initialGeometry = bone.geometry;
    for (const q of [robot.initial, robot.next, 0, robot.initial]) {
      send(renderer, [{ name: robot.lift, q }, { name: 'shoulder', q: Math.PI / 2 }]);
      close(worldPosition(renderer._links.base), [0, 0, 0]);
      close(worldPosition(renderer._links.torso), [origin[0], 0, origin[2] + q]);
      close(worldPosition(renderer._links.wrist), [origin[0], .2, origin[2] + q - .3]);
      close([bone.scale.y * bone.quaternion.direction.x, bone.scale.y * bone.quaternion.direction.y,
        bone.scale.y * bone.quaternion.direction.z], [origin[0], 0, origin[2] + q]);
      assert.equal(bone.parent, renderer._links.base);
      assert.equal(bone.geometry, initialGeometry);
    }
    send(renderer, [{ name: robot.lift, q: null }]);
    close(worldPosition(renderer._links.torso), [origin[0], 0, origin[2] + robot.initial]);
  });
}

test('URDF RPY rotates a lift axis before displacement; repeated updates never accumulate', () => {
  const renderer = build([{ name: 'lift', type: 'prismatic', parent: 'base', child: 'body',
    xyz: ' .1\t.2  .3 ', rpy: ' .4  -.3\t.7 ', axis: '0 0 2' }]);
  const [r, p, y] = [.4, -.3, .7];
  const axis = [Math.cos(y) * Math.sin(p) * Math.cos(r) + Math.sin(y) * Math.sin(r),
    Math.sin(y) * Math.sin(p) * Math.cos(r) - Math.cos(y) * Math.sin(r), Math.cos(p) * Math.cos(r)];
  for (const q of [.2, -.1, .2]) {
    send(renderer, [{ name: 'lift', q }]);
    close(worldPosition(renderer._links.body), axis.map((v, i) => [.1, .2, .3][i] + v * q));
  }
});

test('a zero-origin lift grows its bone from zero and uses the URDF default X axis', () => {
  const renderer = build([{ name: 'lift', type: 'prismatic', parent: 'base', child: 'body' }]);
  const bone = renderer._joints.lift.userData.bone;
  assert.equal(bone.visible, false);
  send(renderer, [{ name: 'lift', q: .25 }]);
  assert.equal(bone.visible, true);
  close(worldPosition(renderer._links.body), [.25, 0, 0]);
  send(renderer, [{ name: 'lift', q: 0 }]);
  assert.equal(bone.visible, false);
});

test('continuous joints retain revolute behavior and fixed joints ignore streamed motion', () => {
  const renderer = build([
    { name: 'spin', type: 'continuous', parent: 'base', child: 'arm', axis: '0 0 1' },
    { name: 'mount', type: 'fixed', parent: 'arm', child: 'tip', xyz: '.2 0 0' },
  ]);
  send(renderer, [{ name: 'spin', q: Math.PI / 2 }, { name: 'mount', q: .9 }]);
  close(worldPosition(renderer._links.tip), [0, .2, 0]);
  assert.equal(renderer._joints.mount, undefined);
});
