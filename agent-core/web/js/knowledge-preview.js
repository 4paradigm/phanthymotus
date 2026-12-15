function locationLabel(passage) {
  if (passage.page != null) return `第 ${passage.page} 页`;
  const isParagraph = passage.start_paragraph != null;
  const first = isParagraph ? passage.start_paragraph : passage.start_line;
  const last = isParagraph ? passage.end_paragraph : passage.end_line;
  return `第 ${first === last ? first : `${first}–${last}`} ${isParagraph ? '段' : '行'}`;
}

export function documentPreview(request) {
  const dialog = document.createElement('dialog');
  dialog.className = 'knowledge-preview';
  dialog.innerHTML = `
    <header class="knowledge-preview-header">
      <h3></h3>
      <button type="button" class="tool-config-options-btn knowledge-preview-close" autofocus>关闭</button>
    </header>
    <div class="knowledge-preview-tools">
      <button type="button" class="tool-config-options-btn knowledge-view-kind" hidden>查看索引正文</button>
      <button type="button" class="tool-config-options-btn knowledge-download" hidden>下载原件</button>
    </div>
    <p class="knowledge-preview-status" role="status"></p>
    <div class="knowledge-preview-content"></div>
    <footer class="knowledge-preview-pages" hidden>
      <button type="button" class="tool-config-options-btn knowledge-preview-prev">上一组</button>
      <button type="button" class="tool-config-options-btn knowledge-preview-next">下一组</button>
    </footer>
  `;

  const title = dialog.querySelector('h3');
  const status = dialog.querySelector('.knowledge-preview-status');
  const content = dialog.querySelector('.knowledge-preview-content');
  const download = dialog.querySelector('.knowledge-download');
  const viewKind = dialog.querySelector('.knowledge-view-kind');
  const pages = dialog.querySelector('.knowledge-preview-pages');
  const previous = dialog.querySelector('.knowledge-preview-prev');
  const next = dialog.querySelector('.knowledge-preview-next');
  let active;

  const isCurrent = state => active === state && dialog.open && !state.controller.signal.aborted;

  function showPassages(state) {
    viewKind.textContent = '查看原始 PDF';
    content.replaceChildren();
    for (const passage of state.preview.passages) {
      const section = document.createElement('section');
      const label = document.createElement('h4');
      label.textContent = locationLabel(passage);
      const excerpt = document.createElement('pre');
      excerpt.textContent = passage.excerpt;
      section.append(label, excerpt);
      content.appendChild(section);
    }
    previous.disabled = !state.preview.offset;
    next.disabled = !state.preview.has_more;
    pages.hidden = previous.disabled && next.disabled;
    status.textContent = state.preview.has_original ? '索引正文' : '索引正文 · 重新上传可补齐原件';
  }

  function originalUrl(state) {
    if (!state.original) {
      state.original = request(`${state.path}/original?${state.query}`, { signal: state.controller.signal }, true)
        .then(blob => {
          if (!isCurrent(state)) return null;
          state.url = URL.createObjectURL(blob);
          return state.url;
        }).catch(error => {
          state.original = null;
          throw error;
        });
    }
    return state.original;
  }

  function showPdf(state) {
    viewKind.textContent = '查看索引正文';
    const frame = document.createElement('iframe');
    frame.title = state.preview.source;
    frame.src = state.url;
    frame.referrerPolicy = 'no-referrer';
    content.replaceChildren(frame);
    pages.hidden = true;
    status.textContent = '';
  }

  async function loadPassages(state, offset) {
    pages.hidden = true;
    status.textContent = '正在读取资料…';
    try {
      state.preview = await request(`${state.path}?${state.query}&offset=${offset}`, {
        signal: state.controller.signal,
      });
      if (!isCurrent(state)) return;
      download.hidden = !state.preview.has_original;
      showPassages(state);
      if (state.openPdf && state.preview.has_original) {
        state.openPdf = false;
        await originalUrl(state);
        if (!isCurrent(state)) return;
        viewKind.hidden = false;
        showPdf(state);
      }
    } catch (error) {
      if (isCurrent(state)) status.textContent = error.message;
    }
  }

  previous.onclick = () => {
    if (active?.preview) loadPassages(active, active.preview.offset - active.preview.page_size);
  };
  next.onclick = () => {
    if (active?.preview) loadPassages(active, active.preview.offset + active.preview.page_size);
  };
  viewKind.onclick = () => {
    if (!active?.url) return;
    if (content.querySelector('iframe')) showPassages(active);
    else showPdf(active);
  };
  download.onclick = async () => {
    const state = active;
    if (!state) return;
    download.disabled = true;
    try {
      const url = await originalUrl(state);
      if (!url || !isCurrent(state)) return;
      const link = document.createElement('a');
      link.href = url;
      link.download = state.preview.source;
      link.click();
    } catch (error) {
      if (isCurrent(state)) status.textContent = error.message;
    } finally {
      if (isCurrent(state)) download.disabled = false;
    }
  };
  function close() {
    const state = active;
    active = null;
    state?.controller.abort();
    if (state?.url) URL.revokeObjectURL(state.url);
    content.replaceChildren();
    dialog.close();
  }
  dialog.querySelector('.knowledge-preview-close').onclick = close;
  dialog.oncancel = event => {
    event.preventDefault();
    close();
  };

  return {
    dialog,
    open(documentInfo, scope) {
      if (dialog.open || !scope) return;
      const state = {
        path: `/documents/${encodeURIComponent(documentInfo.document_id)}`,
        query: new URLSearchParams({ scope }),
        openPdf: /\.pdf$/i.test(documentInfo.source),
        controller: new AbortController(),
      };
      active = state;
      title.textContent = documentInfo.source;
      dialog.setAttribute('aria-label', `预览 ${documentInfo.source}`);
      content.replaceChildren();
      download.hidden = viewKind.hidden = pages.hidden = true;
      download.disabled = false;
      dialog.showModal();
      loadPassages(state, 0);
    },
  };
}
