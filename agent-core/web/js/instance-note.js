/**
 * The line of text at the top of a card's instance-config dialog.
 *
 * It is the tool's own description, shown so a card whose capability is fixed
 * at build time (vop's frozen class list) does not read as having lost its
 * settings. That only works while the description is about the *tool*.
 *
 * A dialog whose setting is a browser device picker is about the *device*: the
 * line sits directly above the picker and reads as a caption for whatever is
 * selected. remote_mic said 「通过 WebSocket 采集本地麦克风」 over a selected
 * 「iPhone Microphone」, and nothing about it changed when the selection did.
 * The picker already names the device, so there the note is dropped rather
 * than kept as a caption that is wrong half the time.
 */
const DEVICE_FORMATS = new Set(['audio-input-device', 'video-input-device']);

export function instanceDialogNote(description, configSchema) {
  if (!description) return null;
  const props = (configSchema && configSchema.properties) || {};
  const picksDevice = Object.values(props).some(def =>
    def && def.scope === 'instance' && DEVICE_FORMATS.has(def.format));
  return picksDevice ? null : description;
}
