/**
 * Which dialog owns a configSchema property, decided by its `scope`.
 *
 *   "instance"  the card's dialog — one value per card.
 *   "tool"      the sidebar's tool settings, and nowhere else — one value for
 *               the whole tool. For a choice that changes what every card *is*
 *               (vop's `model`): shown in each card's dialog it reads as a
 *               per-card setting, and switching it from one card silently
 *               switches all the others.
 *   otherwise   ("shared", or unset) the tool-level row: in the sidebar until
 *               the tool has a card, then in the card's dialog as the labelled
 *               tool-level group (see sidebar.js, sidebarOwnsConfig).
 *
 * The backend needs no change for "tool": agent-core/src/tool_config.py treats
 * anything that is not "instance" as shared, which is what it is.
 */

export const isToolScope = def => !!def && def.scope === 'tool';

/** Tool-level keys a card's dialog shows: shared ones, never "tool" ones. */
export function cardSharedKeys(props) {
  return Object.keys(props).filter(k => props[k].scope !== 'instance' && !isToolScope(props[k]));
}

/**
 * Keys the sidebar's tool dialog shows. Every tool-level key, until a card on
 * the canvas can take the shared ones over; then only the "tool" keys.
 *
 * A card can take over only if it has a dialog at all, and it has one only when
 * the tool has instance-scope fields (canvas.js `hasInstanceFields`; the same
 * rule as sidebar.js `sidebarOwnsConfig`). asr and loco_servo have none: their
 * cards have no gear, so their settings stay here with a card placed —
 * otherwise this dialog opens empty and nothing can reach them.
 * A tool with no tool-level keys at all shows its instance keys as defaults.
 */
export function sidebarKeys(props, hasCards) {
  const keys = Object.keys(props);
  const toolLevel = keys.filter(k => props[k].scope !== 'instance');
  if (!toolLevel.length) return keys;
  const cardTakesOver = hasCards && keys.some(k => props[k].scope === 'instance');
  return cardTakesOver ? toolLevel.filter(k => isToolScope(props[k])) : toolLevel;
}

/**
 * The tool-level row after a dialog that showed only `shown` of its keys
 * saved `written`. The save is a whole-row PUT, so the keys the dialog did not
 * show have to be carried over, or saving a card would erase the sidebar's
 * `model` (and the sidebar would erase the card's shared settings).
 */
export function mergeSharedRow(saved, written, shown) {
  const kept = Object.fromEntries(Object.entries(saved || {}).filter(([k]) => !shown.includes(k)));
  return { ...kept, ...written };
}
