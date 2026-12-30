/**
 * mic-watch.js — is the browser microphone really delivering sound?
 *
 * A running capture can go quiet in several ways that raise no error: the
 * device is unplugged or muted by the system, the browser suspends the audio
 * graph, the WebSocket drops, or the track keeps producing frames that are all
 * zero. mic-stream.js looked at none of them, so the card kept saying it was
 * recording while the robot heard nothing until somebody restarted the canvas.
 *
 * Pure, so the rules are testable in node; mic-stream.js supplies the state.
 */

export const MIC_LIMITS = {
  checkMs: 2000,        // how often a running capture is checked
  stallMs: 5000,        // no frame for this long (a frame is ~85–256 ms)
  muteMs: 5000,         // the system may mute briefly while switching devices
  zeroMs: 60000,        // every sample exactly 0 for this long
  zeroMaxMs: 600000,    // cap for the back-off when reopening did not help
  announceMs: 15000,    // tell the operator once an outage has lasted this long
  stableMs: 30000,      // sound for this long means the last reopen worked
  retryMs: [0, 1000, 2000, 5000, 10000, 30000],   // the last one repeats
};

/** Reason codes. The server logs them too: agent-core/src/browser_mic.py. */
export const MIC_REASONS = {
  socket_closed: '与机器人的连接断开',
  device_lost: '麦克风被断开',
  device_muted: '麦克风被系统静音',
  audio_suspended: '浏览器暂停了收音',
  capture_stalled: '麦克风停止送出声音',
  digital_silence: '麦克风送出的一直是完全静音',
};

/**
 * What is wrong with a running capture, or null.
 *
 * `blocked` is not a fault to retry: the browser is waiting for a first click
 * on the page, and a reopened capture would be held back in the same way.
 *
 * Quiet is not silence. A real microphone in an empty room still produces
 * noise; only samples that are all exactly 0 count towards `digital_silence`.
 */
export function diagnoseMic(s, limits = MIC_LIMITS) {
  if (!s.socketOpen) return 'socket_closed';
  if (s.trackEnded) return 'device_lost';
  if (s.mutedAt !== null && s.now - s.mutedAt >= limits.muteMs) return 'device_muted';
  if (s.contextState !== 'running' && !s.everRan) return 'blocked';
  if (s.now - s.lastFrameAt >= limits.stallMs) {
    return s.contextState === 'running' ? 'capture_stalled' : 'audio_suspended';
  }
  if (s.zeroAt !== null && s.now - s.zeroAt >= s.zeroLimitMs) return 'digital_silence';
  return null;
}

export function isAllZero(samples) {
  for (let i = 0; i < samples.length; i++) if (samples[i] !== 0) return false;
  return true;
}
