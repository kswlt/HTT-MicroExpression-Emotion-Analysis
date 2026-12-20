const assert = require('node:assert/strict');
const fs = require('node:fs');
const {test} = require('node:test');
const vm = require('node:vm');

const html = fs.readFileSync('publish/Huang_V33_WarmWhite/compare.html', 'utf8');
const html34 = fs.readFileSync('publish/Huang_V34_WarmWhite/compare.html', 'utf8');
const html35 = fs.readFileSync('publish/Huang_V35_PoseGate/compare.html', 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const script34 = html34.match(/<script>([\s\S]*?)<\/script>/)[1];
const script35 = html35.match(/<script>([\s\S]*?)<\/script>/)[1];

class Element {
  constructor(dataset = {}) {
    this.dataset = dataset;
    this.textContent = '';
    this.currentTime = 0;
    this.readyState = 4;
    this.paused = true;
    this.seeking = false;
    this.muted = false;
    this.playbackRate = 1;
    this.listeners = {};
  }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  fire(type) { for (const fn of this.listeners[type] || []) fn(); }
  pause() { this.paused = true; }
  play() { this.paused = false; return Promise.resolve(); }
}

function fixture(js = script, times = [770, 785, 802.48, 807.76, 849.36, 878]) {
  const now = new Element();
  const old = new Element();
  const status = new Element();
  const pair = new Element();
  const jumps = times.map(t => new Element({source: String(t)}));
  const document = {
    querySelector(selector) { return ({'#now': now, '#old': old, '#status': status, '#pair': pair})[selector]; },
    querySelectorAll(selector) { return selector === '[data-source]' ? jumps : []; },
  };
  vm.runInNewContext(js, {document, Number, Promise});
  return {now, old, status, pair, jumps};
}

test('time buttons seek V2 and V3 to the same source timestamp', () => {
  const {now, old, jumps} = fixture();
  jumps[3].fire('click');
  assert.ok(Math.abs(now.currentTime - 37.76) < 1e-8);
  assert.ok(Math.abs(old.currentTime - 807.76) < 1e-8);
});

test('V2 follows V3 playback time with the 770 second source offset', () => {
  const {now, old, jumps} = fixture();
  jumps[3].fire('click');
  now.currentTime = 38.0;
  now.paused = false;
  now.fire('timeupdate');
  assert.equal(old.currentTime, 808.0);
});

test('V3.4 hair-proximity cue seeks original and focus video at the same source time', () => {
  assert.match(html34, /不能证明对他人接触/);
  assert.match(html34, /data-source="804\.6"/);
  const {now, old, jumps} = fixture(script34, [770, 804.6, 808.4, 810.4, 878]);
  jumps[1].fire('click');
  assert.ok(Math.abs(now.currentTime - 34.6) < 1e-8);
  assert.ok(Math.abs(old.currentTime - 804.6) < 1e-8);
});

test('V3.5 compare page links its own outputs and preserves source-time seeking', () => {
  assert.match(html35, /V2 \/ V3\.5/);
  assert.match(html35, /HUANG_V35_DELIVERY\.md/);
  assert.match(html35, /outputs\/huang_v35e\/stage2\/atomic_events\.jsonl/);
  assert.match(html35, /不能证明对他人接触/);
  const {now, old, jumps} = fixture(script35, [770, 804.6, 808.4, 810.4, 878]);
  jumps[1].fire('click');
  assert.ok(Math.abs(now.currentTime - 34.6) < 1e-8);
  assert.ok(Math.abs(old.currentTime - 804.6) < 1e-8);
});
