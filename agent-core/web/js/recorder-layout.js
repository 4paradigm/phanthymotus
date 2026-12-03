// Old Recorder layouts had a JPEG input and a joint-state input. Both now share
// one wildcard socket. Migrate only wires that actually identify an old socket.
export function migrateRecorderInputs(card, mcps, connections) {
  const old = card.topicIn;
  if (card.toolName !== 'recorder' || old?.length !== 2
      || old[0]?.format !== 'image/jpeg' || old[1]?.format !== 'sensor/skeleton') return false;
  const mcp = mcps.find(m => m.id === card.mcpId);
  const live = mcp?.tools?.find(tool => tool?.name === 'recorder')?.topic_in;
  if (live?.length !== 1 || live[0]?.format !== '*') return false;

  for (const edge of connections || []) {
    const index = edge.toPortIdx;
    if (edge.toCardId === card.id && [0, '0', 1, '1'].includes(index) && edge.format === old[index].format) {
      edge.toPortIdx = '0';
    }
  }
  card.topicIn = live;
  return true;
}
