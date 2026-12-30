export function removeOfflineCard(layout, configs, cardId) {
  const card = layout.cards?.find(item => item.id === cardId);
  if (!card) return;
  layout.cards = layout.cards.filter(item => item.id !== cardId);
  for (const field of ['connections', 'execConnections']) {
    if (layout[field]) layout[field] = layout[field].filter(link => link.fromCardId !== cardId && link.toCardId !== cardId);
  }
  if ([card.mcpId, card.toolName, cardId].every(part => typeof part === 'string' && part && !part.includes(':'))) {
    const key = `${card.mcpId}:${card.toolName}:${cardId}`;
    if (!layout.cards.some(other => `${other.mcpId}:${other.toolName}` === key)) delete configs[key];
  }
}

export async function editOfflineCanvas({id, name, current, session, claim, refresh, toast}) {
  const dialog = document.querySelector('#offline-canvas');
  if (dialog.open) return;
  const field = key => dialog.querySelector(`[data-${key}]`);
  const url = `/api/canvas/library/${encodeURIComponent(id)}/offline`;
  const result = async (options) => {
    const response = await fetch(url, options);
    const data = await response.json();
    if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : '格式不正确，请检查布局和工具配置');
    return data;
  };
  try {
    const saved = await result();
    if (dialog.open) return;
    const format = value => JSON.stringify(value, null, 2);
    field('context').textContent = `正在编辑：${name} ｜ 机器人当前画布：${current}。保存不会应用到机器人。`;
    field('error').textContent = '';
    field('layout').value = format(saved.layout);
    field('configs').value = format(saved.configs);
    dialog.querySelector('details').open = false;
    const render = () => {
      const layout = JSON.parse(field('layout').value);
      field('cards').replaceChildren(...(layout.cards || []).map(card => {
        const row = document.createElement('div');
        row.textContent = [card.mcpId, card.toolName || card.id].filter(Boolean).join(' / ');
        const button = document.createElement('button');
        button.textContent = '移除卡片'; button.disabled = !card.id;
        button.onclick = () => {
          try {
            const draft = JSON.parse(field('layout').value), configs = JSON.parse(field('configs').value);
            removeOfflineCard(draft, configs, card.id);
            field('layout').value = format(draft); field('configs').value = format(configs); render();
          } catch (error) { field('error').textContent = error.message; }
        };
        row.append(button); return row;
      }));
      field('error').textContent = '';
    };
    render();
    field('layout').onchange = () => { try { render(); } catch (error) { field('error').textContent = error.message; } };
    const mutate = async method => {
      if (method === 'DELETE' && !confirm(`永久删除「${name}」及其已保存配置？无法撤销。`)) return;
      dialog.inert = true;
      try {
        if (!await claim()) return;
        const body = {session_id: session, generation: saved.generation, revision: saved.revision};
        if (method === 'PUT') Object.assign(body, {layout: JSON.parse(field('layout').value), configs: JSON.parse(field('configs').value)});
        const data = await result({method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
        refresh(data.library); dialog.close(); toast(method === 'PUT' ? '离线修改已保存，机器人画布未切换' : '画布已删除');
      } catch (error) { field('error').textContent = error.message; }
      finally { dialog.inert = false; }
    };
    field('close').onclick = () => dialog.close();
    field('save').onclick = () => mutate('PUT'); field('delete').onclick = () => mutate('DELETE');
    dialog.showModal();
  } catch (error) { toast(error.message); }
}
