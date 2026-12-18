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
  function open(documentInfo, scope) {
    if (dialog.open || !scope) return;
    const path = `/documents/${encodeURIComponent(documentInfo.document_id)}`;
    const query = new URLSearchParams({ scope });
    const controller = new AbortController();
    const { signal } = controller;
    let url;
    let page;

    function close() {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
      content.replaceChildren();
      dialog.close();
    }

    function showPdf() {
      const frame = document.createElement('iframe');
      frame.src = url;
      frame.title = documentInfo.source;
      frame.referrerPolicy = 'no-referrer';
      content.replaceChildren(frame);
      pages.hidden = true;
      viewKind.textContent = '查看索引正文';
      status.textContent = '';
    }

    function showText() {
      content.replaceChildren();
      for (const passage of page.passages) {
        const label = document.createElement('h4');
        label.textContent = locationLabel(passage);
        const excerpt = document.createElement('pre');
        excerpt.textContent = passage.excerpt;
        content.append(label, excerpt);
      }
      previous.disabled = !page.offset;
      next.disabled = !page.has_more;
      pages.hidden = download.disabled || (previous.disabled && next.disabled);
      viewKind.textContent = '查看原始 PDF';
      status.textContent = page.has_original ? '索引正文' : '索引正文 · 重新上传可补齐原件';
    }

    async function run(action) {
      download.disabled = viewKind.disabled = true;
      pages.hidden = true;
      try {
        await action();
      } catch (error) {
        if (!signal.aborted) status.textContent = error.message;
      } finally {
        if (!signal.aborted) {
          download.disabled = viewKind.disabled = false;
          pages.hidden = !page || !!content.querySelector('iframe') || (!page.offset && !page.has_more);
        }
      }
    }

    async function original() {
      if (url) return;
      const blob = await request(`${path}/original?${query}`, { signal }, true);
      if (!signal.aborted) url = URL.createObjectURL(blob);
    }

    async function load(offset, previewPdf = false) {
      status.textContent = '正在读取资料…';
      page = await request(`${path}?${query}&offset=${offset}`, { signal });
      if (signal.aborted) return;
      showText();
      download.hidden = !page.has_original;
      if (previewPdf && page.has_original) {
        await original();
        if (signal.aborted) return;
        viewKind.hidden = false;
        showPdf();
      }
    }

    previous.onclick = () => run(() => load(page.offset - page.page_size));
    next.onclick = () => run(() => load(page.offset + page.page_size));
    viewKind.onclick = () => content.querySelector('iframe') ? showText() : showPdf();
    download.onclick = () => run(async () => {
      await original();
      if (signal.aborted) return;
      const link = document.createElement('a');
      link.href = url;
      link.download = documentInfo.source;
      link.click();
    });
    dialog.querySelector('.knowledge-preview-close').onclick = close;
    dialog.oncancel = event => {
      event.preventDefault();
      close();
    };
    title.textContent = documentInfo.source;
    dialog.setAttribute('aria-label', `预览 ${documentInfo.source}`);
    download.hidden = viewKind.hidden = pages.hidden = true;
    dialog.showModal();
    run(() => load(0, /\.pdf$/i.test(documentInfo.source)));
  }

  return { dialog, open };
}
