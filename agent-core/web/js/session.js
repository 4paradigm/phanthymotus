/**
 * session.js — Per-tab canvas credential and its public id.
 *
 * sessionStorage (not localStorage) so each tab/window gets its own id — otherwise
 * all tabs of one browser would look like the same editor and could edit
 * concurrently, silently clobbering each other's autosave. Surviving F5 in the
 * same tab is intentional: a reload re-claims its own lock instead of locking
 * itself out.
 *
 * Lives in its own module because both canvas.js and motus-stream.js need the id
 * and neither can depend on the other's init order.
 */

const KEY = 'canvas_session_credential';

export function sessionCredential() {
  let credential = sessionStorage.getItem(KEY);
  if (!credential) {
    const bytes = crypto.getRandomValues(new Uint8Array(48));
    const hex = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
    credential = `${hex.slice(0, 32)}.${hex.slice(32)}`;
    sessionStorage.setItem(KEY, credential);
  }
  return credential;
}

export function sessionId() {
  return sessionCredential().split('.')[0];
}
