import { documentPreview } from './knowledge-preview.js';

const ENDPOINT = '/api/knowledge';
const TEXT_LIMIT = 256 * 1024;
const DOCUMENT_LIMIT = 10 * 1024 * 1024;

async function request(path = '', options, asBlob = false) {
  const response = await fetch(ENDPOINT + path, options);
  if (response.ok) return asBlob ? response.blob() : response.json();
  const data = await response.json().catch(() => ({}));
  const error = new Error(typeof data.detail === 'string' ? data.detail : `操作失败（HTTP ${response.status}）`);
  error.status = response.status;
  throw error;
}

export function knowledgePanel(ensureEdit, cardId) {
  const panel = document.createElement('section');
  panel.className = 'tool-config-shared-group knowledge-panel';
  panel.innerHTML = `
    <h3>知识库</h3>
    <div class="knowledge-actions">
      <label><input type="checkbox" class="knowledge-enabled"> 启用知识库</label>
      <button type="button" class="tool-config-options-btn knowledge-upload">上传资料</button>
      <input type="file" hidden accept=".txt,.md,.pdf,.docx">
    </div>
    <p class="tool-config-help">支持 PDF、Word（.docx）和 UTF-8 文本（.txt、.md）。PDF 和 Word 每份最多 10 MiB，文本每份最多 256 KiB。</p>
    <ul class="knowledge-documents"></ul>
    <div class="knowledge-actions knowledge-archives" hidden>
      <select aria-label="选择旧知识库"></select>
      <button type="button" class="tool-config-options-btn knowledge-restore">恢复旧资料</button>
    </div>
    <p class="tool-config-help knowledge-status" role="status"></p>
  `;

  const enabled = panel.querySelector('.knowledge-enabled');
  const upload = panel.querySelector('.knowledge-upload');
  const picker = panel.querySelector('input[type=file]');
  const list = panel.querySelector('.knowledge-documents');
  const status = panel.querySelector('.knowledge-status');
  const archives = panel.querySelector('.knowledge-archives');
  const archivePicker = archives.querySelector('select');
  const restore = archives.querySelector('.knowledge-restore');

  const preview = documentPreview(request);
  panel.appendChild(preview.dialog);

  const query = new URLSearchParams({ scope: cardId });
  let library = { scope: null, enabled: false, documents: [] };
  let busy = false;

  function render() {
    enabled.checked = library.enabled;
    enabled.disabled = upload.disabled = busy || !library.scope;
    list.replaceChildren();
    const available = library.archives || [];
    archives.hidden = available.length === 0;
    restore.disabled = archivePicker.disabled = busy || !library.scope;
    archivePicker.replaceChildren(...available.map(item => {
      const names = item.documents.slice(0, 2).join('、');
      const rest = item.documents.length > 2 ? `等 ${item.documents.length} 份` : '';
      const time = new Date(item.updated * 1000).toLocaleString();
      return new Option(`${names}${rest} · ${time}`, item.id);
    }));
    for (const documentInfo of library.documents) {
      const item = document.createElement('li');
      const name = document.createElement('button');
      name.type = 'button';
      name.className = 'knowledge-document-name';
      name.textContent = documentInfo.source;
      name.title = `预览 ${documentInfo.source}`;
      name.onclick = () => preview.open(documentInfo, library.scope);
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'tool-config-options-btn';
      remove.textContent = '删除';
      remove.setAttribute('aria-label', `删除 ${documentInfo.source}`);
      remove.disabled = busy;
      remove.onclick = () => {
        if (confirm(`删除「${documentInfo.source}」及其原件和检索索引？`)) {
          operate(scope => request(
            `/documents/${encodeURIComponent(documentInfo.document_id)}?${scope}`,
            { method: 'DELETE' },
          ), '已删除资料');
        }
      };
      item.append(name, remove);
      list.appendChild(item);
    }
  }

  async function operate(action, message) {
    if (busy || (action && !library.scope)) return;
    busy = true;
    render();
    status.textContent = action ? '处理中…' : '正在读取资料…';
    try {
      if (action) {
        if (!(await ensureEdit())) {
          status.textContent = '请取得画布编辑权限后重试';
          return;
        }
        await action(new URLSearchParams(query));
      }
      library = await request(`?${query}`);
      status.textContent = message || (library.documents.length ? '' : '暂无资料');
    } catch (error) {
      status.textContent = error.message;
      if (error.status === 409) library = { scope: null, enabled: false, documents: [] };
    } finally {
      busy = false;
      render();
    }
  }

  enabled.onchange = () => {
    const next = enabled.checked;
    operate(scope => request(`/settings?${scope}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: next }),
    }), next ? '知识库已启用' : '知识库已停用');
  };

  restore.onclick = () => {
    const archive = archivePicker.value;
    if (archive && confirm('将所选旧知识库的资料和启用状态复制到当前决策核心？')) {
      operate(scope => request(`/restore?${scope}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ archive }),
      }), '已恢复旧资料');
    }
  };

  upload.onclick = () => picker.click();
  picker.onchange = () => {
    const file = picker.files[0];
    picker.value = '';
    if (!file) return;
    const isText = /\.(txt|md)$/i.test(file.name);
    if (!isText && !/\.(pdf|docx)$/i.test(file.name)) {
      status.textContent = /\.doc$/i.test(file.name) ? '请将 Word .doc 另存为 .docx 后上传'
        : '请选择 .pdf、.docx、.txt 或 .md 文件';
      return;
    }
    if (file.size > (isText ? TEXT_LIMIT : DOCUMENT_LIMIT)) {
      status.textContent = isText ? '文本资料超过 256 KiB' : 'PDF 或 Word 资料超过 10 MiB';
      return;
    }
    if (library.documents.some(entry => entry.source === file.name)
        && !confirm(`替换已有资料「${file.name}」？`)) return;
    operate(scope => {
      scope.set('name', file.name);
      return request(`/documents?${scope}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: file,
      });
    }, '资料已上传并建立索引');
  };

  operate();
  return panel;
}
