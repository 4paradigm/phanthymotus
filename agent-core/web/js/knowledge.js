/** Documents are persisted immediately. The instance dialog owns the enabled setting. */
export function knowledgePanel(cardId, ensureEdit) {
  const base = '/api/knowledge/' + encodeURIComponent(cardId);
  const panel = document.createElement('fieldset');
  panel.className = 'knowledge-panel';
  panel.innerHTML = `
    <button type="button" class="tool-config-options-btn">上传资料</button>
    <input type="file" accept=".pdf,.docx,.txt,.md" hidden>
    <p class="tool-config-help">PDF、Word (.docx) 每份最多 10 MiB，UTF-8 文本 (.txt、.md) 每份最多 256 KiB。上传和删除立即生效。</p>
    <div class="knowledge-documents"></div>
    <p class="tool-config-help" role="status"></p>
    <section hidden>
      <div class="tool-config-options-row">
        <button type="button" class="tool-config-options-btn">下载原件</button>
        <button type="button" class="tool-config-options-btn">收起正文</button>
      </div>
      <pre></pre>
    </section>
  `;
  const [upload, download, close] = panel.querySelectorAll('button');
  const picker = panel.querySelector('input');
  const list = panel.querySelector('.knowledge-documents');
  const status = panel.querySelector('[role=status]');
  const preview = panel.querySelector('section');
  let documents = [];

  async function request(path = '', options = {}) {
    const response = await fetch(base + path, options);
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || '知识库操作失败');
    }
    return response;
  }

  async function run(action) {
    if (panel.disabled) return;
    panel.disabled = true;
    status.textContent = '处理中…';
    try {
      await action();
      status.textContent = documents.length ? '' : '暂无资料';
    } catch (error) {
      status.textContent = error.message;
    } finally {
      panel.disabled = false;
    }
  }

  async function refresh() {
    preview.hidden = true;
    documents = await (await request()).json();
    list.replaceChildren();
    for (const { id, name } of documents) {
      const row = document.createElement('div');
      row.className = 'tool-config-options-row';
      const open = document.createElement('button');
      open.type = 'button';
      open.className = 'tool-config-options-btn knowledge-name';
      open.textContent = name;
      open.onclick = () => run(async () => {
        const data = await (await request('/' + id)).json();
        preview.querySelector('pre').textContent = data.text;
        preview.hidden = false;
        download.onclick = () => run(async () => {
          const file = await request('/' + id + '/original');
          const link = document.createElement('a');
          link.href = URL.createObjectURL(await file.blob());
          link.download = name;
          link.click();
          setTimeout(() => URL.revokeObjectURL(link.href), 1000);
        });
      });
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'tool-config-options-btn';
      remove.textContent = '删除';
      remove.onclick = () => {
        if (confirm('删除「' + name + '」及索引？')) change('/' + id, { method: 'DELETE' });
      };
      row.append(open, remove);
      list.appendChild(row);
    }
  }

  function change(path, options) {
    run(async () => {
      if (!await ensureEdit()) throw new Error('请先取得画布编辑权限');
      await request(path, options);
      await refresh();
    });
  }

  close.onclick = () => { preview.hidden = true; };
  upload.onclick = () => picker.click();
  picker.onchange = () => {
    const [file] = picker.files;
    picker.value = '';
    if (!file) return;
    if (documents.some(doc => doc.name === file.name) && !confirm('替换同名资料？')) return;
    change('?name=' + encodeURIComponent(file.name), { method: 'POST', body: file });
  };
  run(refresh);
  return panel;
}
