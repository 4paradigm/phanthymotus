/**
 * mic-stream.js — 浏览器麦克风采集 + 重采样 16kHz + WebSocket 发送
 *
 * 用法：
 *   import { startMicStream, stopMicStream, isMicActive } from './mic-stream.js';
 *   await startMicStream(wsUrl, onStateChange, async () => ({ deviceId }));
 *   stopMicStream();
 *
 * start 是幂等的，stop 能取消一个还没完成的 start —— 见 startMicStream。
 *
 * 启动成功之后，收音中断会自动重开，直到恢复或被 stop —— 见 checkMic。
 */

import { deviceConstraint } from './browser-source.js';
import { MIC_LIMITS, diagnoseMic, isAllZero } from './mic-watch.js';

let _stream = null;
let _audioCtx = null;
let _ws = null;
let _workletNode = null;
let _active = false;
// 每次 start/stop 加一。一个异步 start 在每个 await 之后核对它，变了就说明中途被
// 停止（或被新的 start 取代），于是释放自己已经拿到的资源并退出。
let _generation = 0;
let _starting = null;

// ── 自动恢复 ──
let _session = null;      // 最近一次 start 的参数，重开时原样再用一遍
let _live = null;         // 正在运行的这一路的观测状态
let _recovery = null;     // 正在进行的重开；成功得 true，被 stop 得 false
let _outage = null;       // 从发现中断到重新听到声音：{ reason, since, seenAt, attempts, … }
let _failures = 0;
let _zeroLimitMs = MIC_LIMITS.zeroMs;
let _timer = null;
let _wake = null;         // 提前结束重试前的等待

/** The `audio` constraint for getUserMedia. Exported for the tests. */
export function micConstraints(deviceId, rawMic = false) {
  return {
    channelCount: 1, sampleRate: 16000,
    echoCancellation: !rawMic,
    noiseSuppression: !rawMic,
    autoGainControl: !rawMic,
    ...deviceConstraint(deviceId),
  };
}

/**
 * 启动麦克风。已在运行或正在启动时，返回同一个 Promise，不会再开第二路。
 *
 * 两个入口（启动项目、刷新后恢复）会在同一时刻进来。以前的 toggle 要等
 * getUserMedia 和 WebSocket 都完成才置 `_active`，于是两边都看到「未启动」，各开
 * 一路：前一路的音轨和 WS 被覆盖、再也关不掉，/remote_control/mic 上是两路音频。
 *
 * `getOptions` 是在**拿到代次之后**才调用的异步函数（读卡片配置）。放在里面而不是
 * 由调用方先读好，是因为读配置本身也要花时间：在它返回前点停止，必须也能取消。
 *
 * 正在自动恢复时再调用，不会另开一路，而是立刻重试并等它的结果。
 *
 * @param {string} wsUrl  e.g. wss://host/ws/mic
 * @param {(active: boolean) => void} onStateChange
 * @param {() => Promise<{deviceId?: string}>} [getOptions]
 * @param {(health: {state: 'ok'|'recovering'|'failing'|'blocked', reason?: string,
 *   error?: Error, downMs?: number}) => void} [onHealth]  启动之后收音状态的变化
 * @returns {Promise<boolean>} true 已在采音；false 启动被 stopMicStream 取消
 */
export function startMicStream(wsUrl, onStateChange, getOptions, onHealth = () => {}) {
  if (_active) return Promise.resolve(true);
  if (_starting) return _starting;
  if (_recovery) { if (_wake) _wake(); return _recovery; }
  _endSession();
  const gen = ++_generation;
  _session = { wsUrl, onStateChange, getOptions, onHealth };
  const run = _start(gen, wsUrl, onStateChange, getOptions);
  _starting = run;
  const clear = () => { if (_starting === run) _starting = null; };
  run.then(clear, clear);
  return run;
}

/** 停止麦克风，包括取消一个还在进行中的 start 或自动恢复。空闲时什么也不做。 */
export function stopMicStream() {
  _generation++;
  _starting = null;
  _endSession();
  _stopMic();
}

function _endSession() {
  _session = null;
  _recovery = null;
  _outage = null;
  _failures = 0;
  _zeroLimitMs = MIC_LIMITS.zeroMs;
  if (_timer !== null) { clearInterval(_timer); _timer = null; }
  if (_wake) _wake();
}

/**
 * 切换麦克风状态。保留给旧调用方；新代码用 start/stop。
 * @param {string} wsUrl  驱动 WebSocket 地址, e.g. ws://localhost:15710/ws/mic
 * @param {(active: boolean) => void} onStateChange  状态回调
 * @param {() => Promise<{deviceId?: string}>} [getOptions]
 */
export async function toggleMicStream(wsUrl, onStateChange, getOptions) {
  if (_active || _starting || _recovery) {
    stopMicStream();
    onStateChange(false);
    return;
  }
  await startMicStream(wsUrl, onStateChange, getOptions);
}

async function _start(gen, wsUrl, onStateChange, getOptions) {
  // 先放在局部变量里，全部就绪才提交到模块状态。中途被取消时，stopMicStream
  // 已经清过模块状态，只有这里的局部资源还需要释放。
  let stream = null, audioCtx = null, ws = null;
  const cancelled = () => gen !== _generation;
  const release = () => {
    if (stream) stream.getTracks().forEach(t => t.stop());
    if (audioCtx) audioCtx.close().catch(() => {});
    if (ws) { try { ws.close(); } catch { /* already closed */ } }
  };

  try {
    const opts = (getOptions ? await getOptions() : null) || {};
    if (cancelled()) return false;
    const deviceId = opts.deviceId || '';

    // The browser's own echo canceller, noise suppressor and AGC, on by
    // default because this microphone is usually an operator's laptop with the
    // agent's audio coming out of the same speakers — exactly what they are for.
    //
    // They also make this path useless as a test rig for the robot's own echo
    // cancellation: the browser plays the TTS itself, so its canceller has a
    // perfect reference and removes the echo before a single sample reaches
    // Agent Core. The perception card downstream then has nothing to cancel,
    // with or without it, which is indistinguishable from the card not working.
    //
    // `localStorage.phanthy_raw_mic = '1'` (or ?rawmic=1) turns all three off
    // and hands over whatever the microphone actually heard. AGC matters as
    // much as the canceller here: it changes the gain over time, which makes
    // the echo path time-varying and is a different thing to debug.
    const rawMic = localStorage.getItem('phanthy_raw_mic') === '1'
      || new URLSearchParams(location.search).get('rawmic') === '1';
    if (rawMic) console.warn('[mic] raw capture: browser AEC/NS/AGC are OFF');
    stream = await navigator.mediaDevices.getUserMedia({
      audio: micConstraints(deviceId, rawMic),
    });
    if (cancelled()) { release(); return false; }
    // 实际打开的是哪一个。「选了 B、听到的是 A」只有这一行能直接看出来。
    const track = stream.getAudioTracks()[0];
    console.info(`[mic] capturing: ${track ? track.label || '(unlabelled)' : '(no track)'}`
      + (deviceId ? ' (selected device)' : ' (browser default)'));

    // 目标采样率 16kHz
    const TARGET_RATE = 16000;
    // 浏览器可能不支持 16kHz AudioContext，用原生采样率 + 重采样
    audioCtx = new AudioContext({ sampleRate: TARGET_RATE });

    // 如果浏览器忽略 sampleRate hint，需要手动重采样
    const actualRate = audioCtx.sampleRate;
    const downsampleRatio = actualRate / TARGET_RATE;

    const source = audioCtx.createMediaStreamSource(stream);

    // 使用 ScriptProcessorNode (广泛兼容)
    // bufferSize 4096 → ~256ms at 16kHz, 足够低延迟
    const bufferSize = 4096;
    const processor = audioCtx.createScriptProcessor(bufferSize, 1, 1);

    // Connect WebSocket
    ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';

    let wsTimer;
    await new Promise((resolve, reject) => {
      ws.onopen = resolve;
      ws.onerror = () => reject(new Error('麦克风 WebSocket 连接失败'));
      wsTimer = setTimeout(() => reject(new Error('麦克风 WebSocket 连接超时')), 5000);
    }).finally(() => clearTimeout(wsTimer));
    if (cancelled()) { release(); return false; }

    // 提交。此后由 _stopMic 负责释放。
    _stream = stream; _audioCtx = audioCtx; _ws = ws;
    stream = audioCtx = ws = null;
    const live = _watch(track, _ws, _audioCtx);
    // 在第一帧声音之前说明上次为什么断，服务端据此留下记录。
    if (_outage) {
      _ws.send(JSON.stringify({ type: 'mic_reopened', reason: _outage.reason,
        attempts: _outage.attempts, down_ms: Date.now() - _outage.since }));
    }

    processor.onaudioprocess = (e) => {
      if (_live !== live || !_ws || _ws.readyState !== WebSocket.OPEN) return;
      const float32 = e.inputBuffer.getChannelData(0);

      let samples;
      if (Math.abs(downsampleRatio - 1) < 0.01) {
        samples = float32;
      } else {
        // 简单线性重采样
        const outLen = Math.floor(float32.length / downsampleRatio);
        samples = new Float32Array(outLen);
        for (let i = 0; i < outLen; i++) {
          samples[i] = float32[Math.floor(i * downsampleRatio)];
        }
      }

      // Float32 → Int16 PCM
      const int16 = new Int16Array(samples.length);
      for (let i = 0; i < samples.length; i++) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        int16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
      }
      _noteFrame(live, float32);

      _ws.send(int16.buffer);
    };

    source.connect(processor);
    // Connect to a silent destination (processor must be connected to stay alive, but we don't want playback)
    const silentGain = _audioCtx.createGain();
    silentGain.gain.value = 0;
    processor.connect(silentGain);
    silentGain.connect(_audioCtx.destination);

    _workletNode = processor;
    _active = true;
    _resumeWhenAllowed(_audioCtx);
    onStateChange(true);
    return true;
  } catch (err) {
    release();
    // 被取消的 start 失败了也不算失败：停止的人已经得到了想要的结果，而且这时
    // 的 _stopMic 会误伤一个更新的 start。
    if (cancelled()) return false;
    console.error('[mic-stream] Failed to start:', err);
    _stopMic();
    onStateChange(false);
    throw err;
  }
}

/** 开始观测刚启动的这一路。断开和拔出有事件，立刻处理；其余的靠定时检查。 */
function _watch(track, ws, ctx) {
  const now = Date.now();
  const live = {
    track, ws, ctx, everRan: ctx.state === 'running', lastFrameAt: now,
    mutedAt: track && track.muted ? now : null, zeroAt: null, soundAt: null, blocked: false,
  };
  _live = live;
  const check = () => { if (_live === live) checkMic(); };
  ws.onclose = check;
  if (track && track.addEventListener) {
    track.addEventListener('ended', check);
    track.addEventListener('mute', () => { live.mutedAt = Date.now(); });
    track.addEventListener('unmute', () => { live.mutedAt = null; });
  }
  if (_timer === null) {
    _timer = setInterval(() => checkMic(), MIC_LIMITS.checkMs);
    if (_timer && _timer.unref) _timer.unref();     // node 测试里不拖住进程
  }
  return live;
}

/** 用转换前的采样判断：极轻的声音转成 Int16 会变成 0，但麦克风并没有断。 */
function _noteFrame(live, samples) {
  const now = Date.now();
  live.everRan = true;
  live.lastFrameAt = now;
  if (isAllZero(samples)) {
    if (live.zeroAt === null) live.zeroAt = now;
    return;
  }
  live.zeroAt = null;
  if (live.soundAt === null) live.soundAt = now;
  _zeroLimitMs = MIC_LIMITS.zeroMs;
  // 重新打开不等于恢复，真的有声音了才算。
  if (_outage || live.blocked) {
    const outage = _outage;
    _outage = null;
    live.blocked = false;
    _notify(outage
      ? { state: 'ok', reason: outage.reason, downMs: now - outage.since } : { state: 'ok' });
  }
}

function _notify(health) {
  if (!_session) return;
  try { _session.onHealth(health); } catch (err) { console.error('[mic-stream] onHealth:', err); }
}

/** 检查正在运行的收音，发现中断就重开。定时调用；`now` 只供测试传入。 */
export function checkMic(now = Date.now()) {
  if (!_session) return;
  if (_live && !_recovery) {
    const live = _live;
    // 中途被挂起的先尝试唤醒；唤醒不了，几秒后按中断处理。
    if (live.everRan && live.ctx.state !== 'running') live.ctx.resume().catch(() => {});
    // 刚被点击解锁：之前没有声音是在等点击，从现在起才计时。
    if (!live.everRan && live.ctx.state === 'running') {
      live.everRan = true;
      live.lastFrameAt = now;
    }
    const reason = diagnoseMic({
      now,
      socketOpen: live.ws.readyState === WebSocket.OPEN,
      trackEnded: !!live.track && live.track.readyState === 'ended',
      mutedAt: live.mutedAt,
      contextState: live.ctx.state,
      everRan: live.everRan,
      lastFrameAt: live.lastFrameAt,
      zeroAt: live.zeroAt,
      zeroLimitMs: _zeroLimitMs,
    });
    if (reason === 'blocked') {
      if (!live.blocked) { live.blocked = true; _notify({ state: 'blocked' }); }
    } else if (reason) {
      _recover(reason, live, now);
    }
  }
  // 在等点击时，「请点一下」比「正在重试」有用，不要盖掉它。
  if (_outage && !_outage.announced && !(_live && _live.blocked) && now - _outage.seenAt >= MIC_LIMITS.announceMs) {
    _outage.announced = true;
    _notify({ state: 'failing', reason: _outage.reason, error: _outage.error });
  }
}

function _recover(reason, live, now) {
  if (live.soundAt !== null && now - live.soundAt >= MIC_LIMITS.stableMs) _failures = 0;
  // 重开也没用的完全静音（比如硬件静音键），越往后隔得越久，不要每分钟断一次。
  if (reason === 'digital_silence') {
    _zeroLimitMs = Math.min(_zeroLimitMs * 2, MIC_LIMITS.zeroMaxMs);
  }
  if (!_outage) {
    const since = reason === 'digital_silence' ? live.zeroAt
      : reason === 'device_muted' ? live.mutedAt : live.lastFrameAt;
    _outage = { reason, since, seenAt: now, attempts: 0, error: null, announced: false };
    console.warn(`[mic] capture lost (${reason}), reopening`);
    _notify({ state: 'recovering', reason });
  }
  _stopMic();
  _session.onStateChange(false);
  const run = _reopen(_generation, _session, _outage);
  _recovery = run;
  run.then(() => { if (_recovery === run) _recovery = null; });
}

/** 一直重试到成功或被 stop。选定的麦克风不在时也只等它回来，不改用别的麦克风。 */
async function _reopen(gen, session, outage) {
  for (;;) {
    const delay = MIC_LIMITS.retryMs[Math.min(_failures, MIC_LIMITS.retryMs.length - 1)];
    _failures++;
    outage.attempts++;
    if (delay) {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, delay);
        _wake = () => { clearTimeout(timer); resolve(); };
      });
      _wake = null;
    }
    if (gen !== _generation) return false;
    try {
      const ok = await _start(gen, session.wsUrl, session.onStateChange, session.getOptions);
      outage.error = null;             // 已经打开；还没声音的话，原因不再是这个错误
      return ok;
    } catch (err) {
      if (gen !== _generation) return false;
      outage.error = err;
    }
  }
}

function _stopMic() {
  _live = null;
  if (_stream) {
    _stream.getTracks().forEach(t => t.stop());
    _stream = null;
  }
  if (_workletNode) {
    _workletNode.disconnect();
    _workletNode = null;
  }
  if (_audioCtx) {
    _audioCtx.close().catch(() => {});
    _audioCtx = null;
  }
  if (_ws) {
    _ws.close();
    _ws = null;
  }
  _active = false;
}

export function isMicActive() {
  return _active;
}

/**
 * Running, but the browser has not let the audio graph start yet.
 *
 * An AudioContext created without a user gesture — which is exactly the
 * post-refresh re-arm, nobody has clicked anything — starts `suspended`, and a
 * suspended graph never calls `onaudioprocess`. The socket is open, the card
 * says recording, the log said "已恢复", and not one frame is sent. Measured
 * on Orin 5: 58 frames in the first 0.3 s after a click-started start, 0 in
 * 30 s after a refresh.
 */
export function isMicSuspended() {
  return _active && !!_audioCtx && _audioCtx.state === 'suspended';
}

function _resumeWhenAllowed(ctx) {
  if (ctx.state !== 'suspended') return;
  ctx.resume().catch(() => {});      // allowed already on some browsers
  // Otherwise the first gesture anywhere on the page unlocks it. Capture phase,
  // so a handler that stops propagation cannot swallow it.
  if (typeof document === 'undefined') return;
  const kick = () => {
    if (_audioCtx === ctx && ctx.state === 'suspended') ctx.resume().catch(() => {});
  };
  for (const type of ['pointerdown', 'keydown']) {
    document.addEventListener(type, kick, { once: true, capture: true });
  }
}
