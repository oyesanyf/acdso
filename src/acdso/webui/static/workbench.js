/* ACDSO Workbench — Modular Frontend Controller (SSE + Queue + Charts + Compare) */
(function (globalScope) {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const MAX_CLIENT_LOG_LINES = 2000;
  const FLAG_META = Array.isArray(globalScope.__ACDSO_FLAG_META__) ? globalScope.__ACDSO_FLAG_META__ : [];
  const Charts = globalScope.ACDSOCharts || {};

  const state = {
    uploadId: null,
    uploadFileName: null,
    uploadIsLocal: false,
    uploadLocalPath: null,
    folderId: null,
    folderPath: null,
    folderName: null,
    folderDatasetKind: null,
    activeSource: null, // 'file' | 'folder' | null
    autoConfig: null,
    columns: [],
    dtypes: {},
    columnStats: [],
    predictableSet: new Set(),
    goalMode: 'predict', // 'predict' | 'train' | 'physics'
    jobId: null,
    cursor: 0,
    poll: null,
    pollInFlight: false,
    pollFailures: 0,
    sse: null,
    columnsBlocked: false,
    logLines: [],
    inspectorData: null,
    inspectorPath: null,
    inspectorTab: 'overview',
    paretoAxis: 'train_time_s',
    autoInspectedJob: null,
    selectedCompare: new Set(),
    restoringWorkbenchSession: false,
  };

  function persistWorkbenchSession(extra) {
    if (state.restoringWorkbenchSession) return;
    const patch = {
      workbench: Object.assign(
        {
          activeSource: state.activeSource,
          uploadId: state.uploadId,
          folderPath: state.folderPath,
          goalMode: state.goalMode,
          task: $('f_task') ? $('f_task').value : 'auto',
          runMode: $('runMode') ? $('runMode').value : 'autonomous',
          inspectorPath: state.inspectorPath,
          inspectorTab: state.inspectorTab,
          paretoAxis: state.paretoAxis,
          predict: collectColumnValues('f_predict'),
          target: collectColumnValues('f_target'),
          exclude: collectColumnValues('f_exclude'),
          autoresearch: $('f_autoresearch') ? Boolean($('f_autoresearch').checked) : false,
        },
        extra || {}
      ),
    };
    if (globalScope.ACDSOSession && typeof globalScope.ACDSOSession.patch === 'function') {
      globalScope.ACDSOSession.patch(patch);
    } else {
      try {
        const prev = JSON.parse(localStorage.getItem('acdso.ui.session.v1') || '{}');
        localStorage.setItem('acdso.ui.session.v1', JSON.stringify(Object.assign(prev, patch)));
      } catch (_) {}
    }
  }

  function esc(s) {
    return Charts.esc
      ? Charts.esc(s)
      : String(s == null ? '' : s).replace(/[&<>"']/g, (c) => (
          { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
        ));
  }

  function toFiniteNum(v) {
    if (v == null || typeof v === 'boolean' || String(v).trim() === '') return NaN;
    const n = Number(v);
    return Number.isFinite(n) ? n : NaN;
  }

  /* ── Universal Tactile Button Feedback & Top-Layer Viewport Toast Stack ── */
  const ACDSOFeedback = (function () {
    let _toastSeq = 0;

    function announceText(msg) {
      if (!msg) return;
      try {
        if (typeof document !== 'undefined' && typeof document.ariaNotify === 'function') {
          document.ariaNotify(String(msg));
          return;
        }
      } catch (_) {}
      const live = $('acdsoAriaLive');
      if (live) {
        live.textContent = '';
        setTimeout(() => { live.textContent = String(msg); }, 20);
      }
    }

    function openToastRegion(region) {
      if (!region) return;
      try {
        if (typeof region.showPopover === 'function') {
          if (!region.matches || !region.matches(':popover-open')) {
            region.showPopover();
          }
          return;
        }
      } catch (_) {}
      region.classList.add('is-open-fallback');
    }

    function closeToastRegionIfEmpty(region) {
      if (!region || !region.children || region.children.length > 0) return;
      try {
        if (typeof region.hidePopover === 'function') {
          if (!region.matches || region.matches(':popover-open')) {
            region.hidePopover();
          }
          return;
        }
      } catch (_) {}
      region.classList.remove('is-open-fallback');
    }

    function toast(message, kind, opts) {
      const txt = String(message || '').trim();
      if (!txt) return;
      const options = opts || {};
      const k = kind || 'info';
      const durationMs = options.durationMs != null ? Number(options.durationMs) : (k === 'err' ? 6000 : 3800);
      const openModal = typeof document !== 'undefined' && typeof document.querySelector === 'function'
        ? document.querySelector('dialog[open]')
        : null;
      if (openModal && !options.force) {
        announceText(txt);
        return;
      }
      const region = $('acdsoToastRegion');
      if (!region || typeof document === 'undefined' || typeof document.createElement !== 'function') {
        announceText(txt);
        return;
      }
      while (region.children && region.children.length >= 4 && region.firstElementChild) {
        region.removeChild(region.firstElementChild);
      }
      const prevFocus = options.triggerEl || (document.activeElement && document.activeElement !== document.body ? document.activeElement : null);
      const item = document.createElement('div');
      item.className = 'acdso-toast ' + k;
      item.dataset.toastId = String(++_toastSeq);

      const body = document.createElement('div');
      body.className = 'acdso-toast-body';
      body.textContent = txt;

      const closeBtn = document.createElement('button');
      closeBtn.type = 'button';
      closeBtn.className = 'acdso-toast-close';
      closeBtn.setAttribute('aria-label', 'Dismiss notification');
      closeBtn.textContent = '×';

      item.appendChild(body);
      item.appendChild(closeBtn);
      region.appendChild(item);
      openToastRegion(region);
      announceText(txt);

      const reveal = () => item.classList.add('is-visible');
      if (typeof globalScope.requestAnimationFrame === 'function') {
        globalScope.requestAnimationFrame(reveal);
      } else {
        reveal();
      }

      let timer = null;
      let paused = false;

      function dismiss(manual) {
        if (timer) { clearTimeout(timer); timer = null; }
        const wasFocused = item.contains && document.activeElement && item.contains(document.activeElement);
        const nextSibling = item.nextElementSibling || item.previousElementSibling;
        if (item.parentNode === region) {
          region.removeChild(item);
        }
        closeToastRegionIfEmpty(region);
        if (manual && wasFocused) {
          const nextClose = nextSibling && nextSibling.querySelector ? nextSibling.querySelector('.acdso-toast-close') : null;
          try {
            if (nextClose && typeof nextClose.focus === 'function') nextClose.focus();
            else if (prevFocus && typeof prevFocus.focus === 'function') prevFocus.focus();
          } catch (_) {}
        }
      }

      function armTimer() {
        if (durationMs <= 0) return;
        if (timer) clearTimeout(timer);
        timer = setTimeout(() => {
          if (!paused) dismiss(false);
        }, durationMs);
      }

      closeBtn.addEventListener('click', () => dismiss(true));
      item.addEventListener('mouseenter', () => { paused = true; if (timer) clearTimeout(timer); });
      item.addEventListener('mouseleave', () => { paused = false; armTimer(); });
      item.addEventListener('focusin', () => { paused = true; if (timer) clearTimeout(timer); });
      item.addEventListener('focusout', () => { paused = false; armTimer(); });
      armTimer();
    }

    function pulse(btn, kind, tempLabel, restoreMs) {
      if (!btn || !btn.classList) return;
      const cls = kind === 'err' ? 'btn-feedback-err' : 'btn-feedback-ok';
      btn.classList.remove('btn-feedback-ok', 'btn-feedback-err');
      btn.classList.add(cls);
      const origHtml = btn.dataset && btn.dataset.acdsoOrigHtml != null ? btn.dataset.acdsoOrigHtml : btn.innerHTML;
      if (tempLabel && btn.dataset) {
        btn.dataset.acdsoOrigHtml = origHtml;
        btn.textContent = String(tempLabel);
      }
      if (btn._acdsoPulseTimer) clearTimeout(btn._acdsoPulseTimer);
      btn._acdsoPulseTimer = setTimeout(() => {
        btn.classList.remove('btn-feedback-ok', 'btn-feedback-err');
        if (tempLabel && btn.dataset && btn.dataset.acdsoOrigHtml != null && btn.getAttribute('aria-busy') !== 'true') {
          btn.innerHTML = btn.dataset.acdsoOrigHtml;
          delete btn.dataset.acdsoOrigHtml;
        }
      }, restoreMs || 1300);
    }

    async function runAction(btn, asyncFn, opts) {
      const options = opts || {};
      if (btn && btn.getAttribute && btn.getAttribute('aria-busy') === 'true') {
        return null;
      }
      const origHtml = btn ? ((btn.dataset && btn.dataset.acdsoOrigHtml != null) ? btn.dataset.acdsoOrigHtml : btn.innerHTML) : '';
      const wasDisabled = btn ? Boolean(btn.disabled) : false;
      if (btn) {
        if (btn.dataset) btn.dataset.acdsoOrigHtml = origHtml;
        btn.setAttribute('aria-busy', 'true');
        btn.disabled = true;
        if (options.busyLabel) {
          btn.innerHTML = '<progress aria-label="' + esc(options.busyLabel) + '" class="loading-spinner"></progress>' + esc(options.busyLabel);
        }
      }
      let result = null;
      let failed = false;
      let errText = '';
      try {
        result = await asyncFn();
        if (result && typeof result === 'object' && result.ok === false) {
          failed = true;
          errText = String(result.error || result.message || options.errorToast || 'Action failed.');
        }
      } catch (err) {
        failed = true;
        errText = String(err || options.errorToast || 'Action failed.');
      } finally {
        if (btn) {
          btn.setAttribute('aria-busy', 'false');
          btn.disabled = wasDisabled;
          btn.innerHTML = origHtml;
          if (btn.dataset) delete btn.dataset.acdsoOrigHtml;
        }
      }
      if (failed) {
        if (btn) pulse(btn, 'err', options.errLabel || null, 1400);
        if (errText && !options.silentToast) toast(errText, 'err', { triggerEl: btn });
      } else {
        if (btn) pulse(btn, 'ok', options.doneLabel || null, 1200);
        const okMsg = typeof options.okToast === 'function' ? options.okToast(result) : options.okToast;
        if (okMsg && !options.silentToast) toast(okMsg, 'ok', { triggerEl: btn });
      }
      return result;
    }

    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      document.addEventListener('click', (ev) => {
        const tgt = ev && ev.target && typeof ev.target.closest === 'function'
          ? ev.target.closest('button')
          : null;
        if (!tgt || tgt.disabled || tgt.getAttribute('aria-disabled') === 'true') return;
        tgt.classList.add('btn-pressed-ripple');
        setTimeout(() => tgt.classList.remove('btn-pressed-ripple'), 220);
      }, true);
    }

    return { toast, pulse, runAction, announceText };
  })();
  globalScope.ACDSOFeedback = ACDSOFeedback;

  function flash(text, kind, targetId = 'uploadMsg', opts) {
    const el = $(targetId);
    if (el) {
      el.textContent = text || '';
      el.className = text ? 'msg ' + kind : 'msg';
    }
    if (text && !(opts && opts.noToast) && !state.restoringWorkbenchSession) {
      ACDSOFeedback.toast(text, kind || 'info');
    }
  }

  async function safeFetchJson(url, opts) {
    try {
      const res = await fetch(url, opts);
      const raw = await res.text();
      let data = null;
      if (raw) {
        try { data = JSON.parse(raw); } catch (_) { data = null; }
      }
      if (!res.ok) {
        const msg = (data && (data.error || data.message)) || ('HTTP ' + res.status);
        return { ok: false, status: res.status, data, error: msg };
      }
      return { ok: true, status: res.status, data, error: null };
    } catch (err) {
      return { ok: false, status: 0, data: null, error: String(err) };
    }
  }

  function fmtSize(n) {
    if (n == null) return '';
    if (n < 1024) return n + ' B';
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
    return (n / 1048576).toFixed(1) + ' MB';
  }

  function fmtNum(v, digits) {
    if (Charts.fmtNum) return Charts.fmtNum(v, digits);
    if (v == null || typeof v === 'boolean' || String(v).trim() === '') return 'n/a';
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(digits) : 'n/a';
  }

  function fmtValue(n, col) {
    if (Charts.fmtValue) return Charts.fmtValue(n, col);
    if (n == null || Number.isNaN(Number(n))) return '-';
    return Number(n).toFixed(2);
  }

  /* ── uploads & recent uploads ──────────────────────────────────────── */
  const drop = $('drop');
  const fileInput = $('file');

  if (drop && fileInput) {
    drop.addEventListener('click', () => fileInput.click());
    drop.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
    });
    drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('over'));
    drop.addEventListener('drop', (e) => {
      e.preventDefault();
      drop.classList.remove('over');
      if (e.dataTransfer.files.length) sendFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', () => {
      if (fileInput.files.length) sendFile(fileInput.files[0]);
    });
  }

  function quoteArg(val) {
    const s = String(val == null ? '' : val);
    if (!s) return '""';
    if (/[\s&|<>^;"']/.test(s)) return '"' + s.replace(/"/g, '\\"') + '"';
    return s;
  }

  function applyLoadedUpload(data, opts) {
    state.uploadId = data.upload_id;
    state.uploadFileName = data.stored_as || data.filename || null;
    state.uploadIsLocal = Boolean(data.is_local);
    state.uploadLocalPath = data.local_path || null;
    state.activeSource = 'file';
    state.columns = data.columns || [];
    state.dtypes = data.dtypes || {};
    state.columnStats = data.column_stats || [];
    state.predictableSet = new Set(data.predictable_columns || state.columns);
    state.columnsBlocked = false;

    clearTimeout(columnCheckTimer);
    clearTimeout(horizonCheckTimer);
    if ($('targetSearch')) $('targetSearch').value = '';
    if ($('excludeSearch')) $('excludeSearch').value = '';
    if ($('f_dataset_dir')) $('f_dataset_dir').value = '';
    $('colCheck').innerHTML = '';
    $('horizonSuggestion').innerHTML = '';
    $('horizonSuggestion').style.display = 'none';
    $('nlPlanOut').innerHTML = '';
    $('nlPlanStatus').textContent = '';
    $('fcOut').innerHTML = '';
    flash('', 'err', 'runMsg');
    flash('', 'err', 'fcMsg');

    $('fname').textContent = data.filename || data.stored_as;
    $('fmeta').textContent =
      state.columns.length + ' columns' +
      (data.rows != null ? ' · ' + Number(data.rows).toLocaleString() + ' rows' : '') +
      (data.size_bytes ? ' · ' + fmtSize(data.size_bytes) : '');

    renderDatasetSummaryPills(state.columnStats, data.rows);
    renderPreview(state.columns, data.preview || [], state.dtypes);
    $('fileinfo').style.display = 'block';

    fillColumnSelects(state.columns);
    restrictPredictTargetOptions(data.predictable_columns || state.columns, state.columns);
    renderTargetPicker();
    preselectForecastColumns(state.columns, state.dtypes);
    refreshCommand();
    checkColumns();
    loadTargetSuggestion();
    if (opts && opts.autoConfig) {
      applyAutoConfig(opts.autoConfig);
    } else if (!opts || !opts.skipAutoConfig) {
      runAutoConfigure({ silent: true });
    }
    persistWorkbenchSession();
  }

  function applyLoadedFolder(data) {
    state.folderId = data.folder_id;
    state.folderPath = data.path || '';
    state.folderName = data.name || data.path || 'Folder';
    state.folderDatasetKind = data.dataset_kind || 'generic_folder';
    state.activeSource = 'folder';
    state.uploadId = null;
    state.uploadFileName = null;
    state.uploadIsLocal = false;
    state.uploadLocalPath = null;
    state.columnsBlocked = false;

    if ($('folderPathInput')) $('folderPathInput').value = state.folderPath;
    if ($('f_dataset_dir')) $('f_dataset_dir').value = state.folderPath;
    if ($('fileinfo')) $('fileinfo').style.display = 'none';
    if ($('colCheck')) $('colCheck').innerHTML = '';
    flash('', 'err', 'runMsg');

    if ($('folderName')) $('folderName').textContent = state.folderName;
    if ($('folderMeta')) {
      $('folderMeta').textContent =
        Number(data.total_files || 0).toLocaleString() + ' files · ' + fmtSize(data.total_bytes || 0) +
        (data.truncated ? ' (capped)' : '');
    }

    const pillsEl = $('folderSummaryPills');
    if (pillsEl) {
      const kindLabels = {
        minerva_hep: 'MINERvA / HEP Multi-File',
        scientific_folder: 'Scientific Multi-File',
        tabular_folder: 'Tabular Folder',
        generic_folder: 'Dataset Folder',
      };
      const exts = Object.entries(data.by_extension || {})
        .sort((a, b) => b[1] - a[1])
        .slice(0, 6)
        .map(([ext, cnt]) => '<span class="pill">' + esc(ext) + ': ' + Number(cnt).toLocaleString() + '</span>');
      const subdirs = (data.subdirs || []).slice(0, 5)
        .map((sd) => '<span class="pill">' + esc(sd) + '/</span>');
      pillsEl.innerHTML =
        '<span class="pill" style="border-color:var(--accent);color:var(--accent)">' +
        esc(kindLabels[state.folderDatasetKind] || state.folderDatasetKind) + '</span>' +
        exts.join('') + subdirs.join('');
    }

    const listEl = $('folderFileList');
    if (listEl) {
      const files = data.loadable_files || [];
      if (!files.length) {
        listEl.innerHTML = '<div class="hint" style="padding:8px;margin:0">Folder ready for folder-wide Physics/HEP analysis.</div>';
      } else {
        listEl.innerHTML =
          '<div class="folder-file-row" style="background:rgba(91,157,255,.08)">' +
            '<span><strong>Folder-wide Physics/HEP mode</strong> (' + esc(state.folderPath) + ')</span>' +
            '<button type="button" class="sm use-folder-mode-btn">Use folder</button>' +
          '</div>' +
          files.slice(0, 40).map((f) =>
            '<div class="folder-file-row">' +
              '<span><code>' + esc(f.relative_path) + '</code> <span class="hint" style="margin:0">(' + fmtSize(f.size_bytes) + ')</span></span>' +
              '<button type="button" class="sm load-local-file-btn" data-rel="' + esc(f.relative_path) + '">Load file</button>' +
            '</div>'
          ).join('');
        const useFolderBtn = listEl.querySelector('.use-folder-mode-btn');
        if (useFolderBtn) {
          useFolderBtn.addEventListener('click', () => {
            state.activeSource = 'folder';
            state.uploadId = null;
            if ($('f_dataset_dir')) $('f_dataset_dir').value = state.folderPath || '';
            runAutoConfigure();
          });
        }
        listEl.querySelectorAll('.load-local-file-btn').forEach((btn) => {
          btn.addEventListener('click', () => loadLocalFileFromFolder(btn.dataset.rel));
        });
      }
    }
    if ($('folderInfo')) $('folderInfo').style.display = 'block';

    if (data.auto_config) {
      applyAutoConfig(data.auto_config);
    } else {
      runAutoConfigure({ silent: true });
    }
    persistWorkbenchSession();
  }

  async function loadLocalFolder(rawPath) {
    const p = String(rawPath || '').trim();
    if (!p) {
      flash('Enter a folder path (e.g. C:\\dataset\\minerva) or click Browse…', 'err', 'uploadMsg');
      return;
    }
    flash('Scanning folder ' + p + '…', 'ok', 'uploadMsg');
    if ($('loadFolderBtn')) $('loadFolderBtn').disabled = true;
    try {
      const r = await safeFetchJson('/api/load-folder', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: p }),
      });
      if (!r.ok) {
        flash(r.error || 'Could not load folder', 'err', 'uploadMsg');
        return;
      }
      applyLoadedFolder(r.data);
      flash('Loaded folder ' + r.data.name + ' (' + Number(r.data.total_files || 0).toLocaleString() + ' files) and auto-created CLI flags.', 'ok', 'uploadMsg');
    } finally {
      if ($('loadFolderBtn')) $('loadFolderBtn').disabled = false;
    }
  }

  async function pickOsFolder() {
    if ($('pickFolderBtn')) $('pickFolderBtn').disabled = true;
    flash('Opening native OS folder browser…', 'ok', 'uploadMsg');
    try {
      const r = await safeFetchJson('/api/pick-folder', { method: 'POST' });
      if (!r.ok) {
        flash(r.error || 'Native OS folder picker unavailable; paste path or click Upload folder.', 'warn', 'uploadMsg');
        return;
      }
      if (r.data && r.data.cancelled) {
        flash('', 'ok', 'uploadMsg');
        return;
      }
      if (r.data && r.data.path) {
        if ($('folderPathInput')) $('folderPathInput').value = r.data.path;
        await loadLocalFolder(r.data.path);
      }
    } finally {
      if ($('pickFolderBtn')) $('pickFolderBtn').disabled = false;
    }
  }

  async function uploadFolderFiles(fileList) {
    if (!fileList || !fileList.length) return;
    flash('Uploading folder (' + fileList.length + ' files)…', 'ok', 'uploadMsg');
    if ($('uploadFolderBtn')) $('uploadFolderBtn').disabled = true;
    try {
      const body = new FormData();
      for (const f of Array.from(fileList)) {
        body.append('files', f);
        body.append('paths', f.webkitRelativePath || f.name);
      }
      const r = await safeFetchJson('/api/upload-folder', { method: 'POST', body });
      if (!r.ok) {
        flash(r.error || 'Folder upload failed', 'err', 'uploadMsg');
        return;
      }
      applyLoadedFolder(r.data);
      flash('Uploaded folder ' + r.data.name + ' (' + Number(r.data.total_files || 0).toLocaleString() + ' files) and auto-created CLI flags.', 'ok', 'uploadMsg');
    } finally {
      if ($('uploadFolderBtn')) $('uploadFolderBtn').disabled = false;
      if ($('folderInput')) $('folderInput').value = '';
    }
  }

  async function loadLocalFileFromFolder(relPath) {
    if (!state.folderId || !relPath) return;
    flash('Inspecting ' + relPath + '…', 'ok', 'uploadMsg');
    const r = await safeFetchJson('/api/load-local-file', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ folder_id: state.folderId, relative_path: relPath }),
    });
    if (!r.ok) {
      flash(r.error || 'Could not inspect file', 'err', 'uploadMsg');
      return;
    }
    applyLoadedUpload(r.data, { autoConfig: r.data.auto_config });
    flash('Loaded ' + relPath + ' from folder and auto-created CLI flags.', 'ok', 'uploadMsg');
  }

  if ($('loadFolderBtn')) {
    $('loadFolderBtn').addEventListener('click', () => loadLocalFolder($('folderPathInput') ? $('folderPathInput').value : ''));
  }
  if ($('folderPathInput')) {
    $('folderPathInput').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        loadLocalFolder($('folderPathInput').value);
      }
    });
  }
  if ($('pickFolderBtn')) $('pickFolderBtn').addEventListener('click', pickOsFolder);
  if ($('uploadFolderBtn') && $('folderInput')) {
    $('uploadFolderBtn').addEventListener('click', () => $('folderInput').click());
    $('folderInput').addEventListener('change', () => {
      if ($('folderInput').files && $('folderInput').files.length) {
        uploadFolderFiles($('folderInput').files);
      }
    });
  }

  /* ── automatic CLI flag generation from dataset / folder ──────────── */
  function renderAutoConfigBanner(cfg) {
    const box = $('autoConfigBanner');
    if (!box) return;
    if (!cfg || !cfg.ok) {
      box.style.display = 'none';
      box.innerHTML = '';
      return;
    }
    const reasons = Array.isArray(cfg.reasons) ? cfg.reasons : [];
    box.style.display = 'block';
    box.innerHTML =
      '<strong>Auto-created CLI flags</strong> <span class="badge badge-num">' + esc(cfg.dataset_kind || cfg.source_kind || 'auto') + '</span>' +
      (reasons.length ? '<ul>' + reasons.map((r) => '<li>' + esc(r) + '</li>').join('') + '</ul>' : '');
  }

  function applyAutoConfig(cfg) {
    if (!cfg || !cfg.ok || !cfg.flags) return;
    state.autoConfig = cfg;
    const f = cfg.flags;
    const task = String(f.task || 'auto').toLowerCase();

    if ($('f_task')) {
      $('f_task').value = task;
      syncTaskOptsVisibility();
    }
    if (cfg.goal_mode === 'physics' || task === 'physics') {
      setGoalMode('physics', { skipCheck: true });
    } else if (cfg.goal_mode === 'train') {
      setGoalMode('train', { skipCheck: true });
    } else {
      setGoalMode('predict', { skipCheck: true });
    }

    if (f.predict && f.predict.length) setColumnSelect('f_predict', f.predict);
    else if (task === 'clustering' || task === 'anomaly' || task === 'recommender' || task === 'astro' || (task === 'physics' && state.activeSource === 'folder')) {
      setColumnSelect('f_predict', []);
    }
    if (f.datetime_col !== undefined) setColumnSelect('f_datetime_col', f.datetime_col ? [f.datetime_col] : []);
    if (f.horizon != null && $('f_horizon')) $('f_horizon').value = String(f.horizon);
    if (f.group_col !== undefined) setColumnSelect('f_group_col', f.group_col ? [f.group_col] : []);
    if (f.cv_strategy && $('f_cv_strategy')) $('f_cv_strategy').value = f.cv_strategy;
    if (f.text_cols !== undefined) setColumnSelect('f_text_cols', f.text_cols || []);
    if (f.nlp_method && $('f_nlp_method')) $('f_nlp_method').value = f.nlp_method;
    if (f.image_cols !== undefined) setColumnSelect('f_image_cols', f.image_cols || []);
    if ($('f_transfer_learning')) $('f_transfer_learning').checked = Boolean(f.transfer_learning);
    if (f.transfer_backend && $('f_transfer_backend')) $('f_transfer_backend').value = f.transfer_backend;
    if (f.transfer_strategy && $('f_transfer_strategy')) $('f_transfer_strategy').value = f.transfer_strategy;
    if (f.cluster_algo && $('f_cluster_algo')) $('f_cluster_algo').value = f.cluster_algo;
    if (f.dim_reduce && $('f_dim_reduce')) $('f_dim_reduce').value = f.dim_reduce;
    if (f.anomaly_algo && $('f_anomaly_algo')) $('f_anomaly_algo').value = f.anomaly_algo;
    if (f.time_col !== undefined) setColumnSelect('f_time_col', f.time_col ? [f.time_col] : []);
    if (f.event_col !== undefined) setColumnSelect('f_event_col', f.event_col ? [f.event_col] : []);
    if (f.query_col !== undefined) setColumnSelect('f_query_col', f.query_col ? [f.query_col] : []);
    if (f.user_col !== undefined) setColumnSelect('f_user_col', f.user_col ? [f.user_col] : []);
    if (f.item_col !== undefined) setColumnSelect('f_item_col', f.item_col ? [f.item_col] : []);
    if (f.rating_col !== undefined) setColumnSelect('f_rating_col', f.rating_col ? [f.rating_col] : []);
    if (f.scale_mode && $('f_scale_mode')) $('f_scale_mode').value = f.scale_mode;
    if ($('f_chunk_size')) $('f_chunk_size').value = f.chunk_size != null ? String(f.chunk_size) : '';

    // Physics / HEP & Astronomy specific options
    if ($('f_dataset_dir')) $('f_dataset_dir').value = f.dataset_dir || (state.activeSource === 'folder' ? (state.folderPath || '') : '');
    if (f.physics_mode && $('f_physics_mode')) $('f_physics_mode').value = f.physics_mode;
    if (f.unfolding && $('f_unfolding')) $('f_unfolding').value = f.unfolding;
    if ($('f_astro_target')) $('f_astro_target').value = f.astro_target || '';
    if (f.detrend_method && $('f_detrend_method')) $('f_detrend_method').value = f.detrend_method;
    if (f.min_period != null && $('f_min_period')) $('f_min_period').value = String(f.min_period);
    if (f.max_period != null && $('f_max_period')) $('f_max_period').value = String(f.max_period);
    if ($('f_vet_benchmark')) $('f_vet_benchmark').value = f.vet_benchmark || '';
    if ($('f_plots')) $('f_plots').checked = Boolean(f.plots);
    if ($('f_lean_audit')) $('f_lean_audit').checked = Boolean(f.lean_audit);
    if ($('f_gate0_advisory')) $('f_gate0_advisory').checked = Boolean(f.gate0_advisory);

    // Run mode sync
    if ($('f_simple')) $('f_simple').checked = Boolean(f.simple);
    if ($('f_skip_benchmark')) $('f_skip_benchmark').checked = f.skip_benchmark !== false;
    if ($('runMode')) {
      $('runMode').value = f.simple ? 'quick' : 'standard';
      if ($('runModeHint')) $('runModeHint').textContent = MODE_HINTS[$('runMode').value] || '';
    }

    syncTaskOptsVisibility();
    renderTargetPicker();
    renderAutoConfigBanner(cfg);
    refreshCommand();
    clearTimeout(columnCheckTimer);
    if (state.activeSource === 'file' && task !== 'physics' && task !== 'astro') checkColumns();
  }

  async function runAutoConfigure(opts) {
    const body = (state.activeSource === 'folder' && state.folderId)
      ? { folder_id: state.folderId }
      : (state.uploadId ? { upload_id: state.uploadId } : (state.folderId ? { folder_id: state.folderId } : null));
    if (!body) {
      if (!opts || !opts.silent) {
        flash('Load a dataset file or folder first to auto-create CLI flags.', 'warn', 'runMsg');
      }
      return;
    }
    const btns = [$('autoConfigBtn'), $('autoConfigCmdBtn')].filter(Boolean);
    btns.forEach((b) => { b.disabled = true; });
    try {
      const r = await safeFetchJson('/api/auto-configure', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!r.ok) {
        if (!opts || !opts.silent) flash(r.error || 'Auto-configure failed', 'err', 'runMsg');
        return;
      }
      applyAutoConfig(r.data);
    } finally {
      btns.forEach((b) => { b.disabled = false; });
    }
  }

  if ($('autoConfigBtn')) {
    $('autoConfigBtn').addEventListener('click', () => ACDSOFeedback.runAction($('autoConfigBtn'), () => runAutoConfigure(), {
      busyLabel: 'Synthesizing…',
      doneLabel: 'Flags ready',
      okToast: () => (state.uploadId || state.folderId) ? 'Auto-created optimal CLI flags.' : null,
    }));
  }
  if ($('autoConfigCmdBtn')) {
    $('autoConfigCmdBtn').addEventListener('click', () => ACDSOFeedback.runAction($('autoConfigCmdBtn'), () => runAutoConfigure(), {
      busyLabel: 'Synthesizing…',
      doneLabel: 'Flags ready',
      okToast: () => (state.uploadId || state.folderId) ? 'Auto-created optimal CLI flags.' : null,
    }));
  }

  if ($('copyCmdBtn')) {
    $('copyCmdBtn').addEventListener('click', async () => {
      const text = $('cmd') ? $('cmd').textContent : '';
      if (!text) return;
      let copied = false;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
          copied = true;
        }
      } catch (_) {}
      if (!copied) {
        try {
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          copied = document.execCommand('copy');
          document.body.removeChild(ta);
        } catch (_) {}
      }
      const btn = $('copyCmdBtn');
      ACDSOFeedback.pulse(btn, copied ? 'ok' : 'err', copied ? 'Copied!' : 'Copy failed', 1500);
      ACDSOFeedback.toast(copied ? 'Copied CLI command to clipboard.' : 'Could not copy CLI command.', copied ? 'ok' : 'err', { triggerEl: btn });
    });
  }

  function renderDatasetSummaryPills(stats, rows) {
    const box = $('datasetSummaryPills');
    if (!box) return;
    if (!stats || !stats.length) { box.innerHTML = ''; return; }
    const numCols = stats.filter((s) => s.role_hint === 'numeric').length;
    const catCols = stats.filter((s) => s.role_hint === 'categorical').length;
    const dtCols = stats.filter((s) => s.role_hint === 'datetime').length;
    const withNulls = stats.filter((s) => s.null_count > 0).length;
    box.innerHTML = [
      rows != null ? '<span class="pill">' + Number(rows).toLocaleString() + ' rows</span>' : '',
      '<span class="pill">' + stats.length + ' cols</span>',
      '<span class="pill">' + numCols + ' numeric</span>',
      '<span class="pill">' + catCols + ' categorical</span>',
      dtCols ? '<span class="pill">' + dtCols + ' datetime</span>' : '',
      '<span class="pill">' + withNulls + ' cols with nulls</span>',
    ].filter(Boolean).join('');
  }

  async function sendFile(file) {
    flash('Uploading and profiling ' + file.name + '…', 'ok', 'uploadMsg');
    drop.classList.add('busy');
    $('recentUploads').disabled = true;
    try {
      const body = new FormData();
      body.append('file', file);
      const r = await safeFetchJson('/api/upload', { method: 'POST', body });
      if (!r.ok) {
        flash(r.error || 'Upload failed', 'err', 'uploadMsg');
        return;
      }
      applyLoadedUpload(r.data);
      flash('Loaded ' + r.data.filename + '. Pick a target below.', 'ok', 'uploadMsg');
      loadRecentUploads(r.data.upload_id);
    } finally {
      drop.classList.remove('busy');
      $('recentUploads').disabled = false;
      fileInput.value = '';
    }
  }

  async function loadRecentUploads(selectedId) {
    const sel = $('recentUploads');
    if (!sel) return;
    const r = await safeFetchJson('/api/uploads');
    if (!r.ok) {
      sel.innerHTML = '<option value="">Could not list uploads</option>';
      return;
    }
    const list = (r.data && r.data.uploads) || [];
    if (!list.length) {
      sel.innerHTML = '<option value="">No uploaded datasets yet</option>';
      return;
    }
    const nameCounts = new Map();
    for (const u of list) {
      const key = u.filename || '';
      nameCounts.set(key, (nameCounts.get(key) || 0) + 1);
    }
    sel.innerHTML = list.map((u) => {
      const info = u.rows != null
        ? Number(u.rows).toLocaleString() + ' rows, ' + (u.columns ? u.columns.length : '?') + ' cols'
        : fmtSize(u.size_bytes);
      const dupTag = (nameCounts.get(u.filename || '') || 0) > 1 && u.upload_id
        ? ' · #' + String(u.upload_id).slice(0, 6)
        : '';
      return '<option value="' + esc(u.upload_id) + '">' + esc(u.filename) + ' (' + esc(info) + esc(dupTag) + ')</option>';
    }).join('');
    if (selectedId) sel.value = selectedId;
    else if (state.uploadId) sel.value = state.uploadId;
  }

  async function loadUploadById(uid) {
    if (!uid) return;
    flash('Loading saved upload…', 'ok', 'uploadMsg');
    $('loadRecentBtn').disabled = true;
    try {
      const r = await safeFetchJson('/api/uploads/' + encodeURIComponent(uid));
      if (!r.ok) {
        flash(r.error || 'Could not load upload', 'err', 'uploadMsg');
        return;
      }
      applyLoadedUpload(r.data);
      flash('Loaded ' + r.data.filename + '.', 'ok', 'uploadMsg');
    } finally {
      $('loadRecentBtn').disabled = false;
    }
  }

  if ($('loadRecentBtn')) {
    $('loadRecentBtn').addEventListener('click', () => {
      const uid = $('recentUploads') ? $('recentUploads').value : '';
      if (!uid) {
        ACDSOFeedback.pulse($('loadRecentBtn'), 'err', 'Select a file', 1300);
        flash('Select an uploaded dataset from the dropdown first.', 'warn', 'uploadMsg');
        return;
      }
      ACDSOFeedback.runAction($('loadRecentBtn'), () => loadUploadById(uid), {
        busyLabel: 'Loading…',
        doneLabel: 'Loaded',
      });
    });
  }
  if ($('refreshUploadsBtn')) {
    $('refreshUploadsBtn').addEventListener('click', () => ACDSOFeedback.runAction(
      $('refreshUploadsBtn'),
      async () => {
        await loadRecentUploads();
        const n = $('recentUploads') ? $('recentUploads').options.length : 0;
        return { ok: true, count: n };
      },
      {
        busyLabel: 'Refreshing…',
        doneLabel: 'Refreshed',
        okToast: (res) => 'Recent uploads refreshed (' + ((res && res.count) || 0) + ' item(s)).',
      }
    ));
  }

  /* ── target goal toggle & searchable picker ────────────────────────── */
  function setGoalMode(mode, opts) {
    state.goalMode = mode;
    const isPredict = mode === 'predict';
    const isTrain = mode === 'train';
    const isPhysics = mode === 'physics';
    if ($('goalPredictBtn')) $('goalPredictBtn').classList.toggle('active', isPredict);
    if ($('goalTrainBtn')) $('goalTrainBtn').classList.toggle('active', isTrain);
    if ($('goalPhysicsBtn')) $('goalPhysicsBtn').classList.toggle('active', isPhysics);
    if ($('predictSelectWrap')) $('predictSelectWrap').style.display = isTrain ? 'none' : 'block';
    if ($('trainSelectWrap')) $('trainSelectWrap').style.display = isTrain ? 'block' : 'none';
    if (isPredict) {
      if ($('f_target')) Array.from($('f_target').options).forEach((o) => { o.selected = false; });
      if ($('f_task') && $('f_task').value === 'physics') {
        $('f_task').value = 'auto';
        syncTaskOptsVisibility();
      }
    } else if (isTrain) {
      if ($('f_predict')) Array.from($('f_predict').options).forEach((o) => { o.selected = false; });
      if ($('f_task') && $('f_task').value === 'physics') {
        $('f_task').value = 'auto';
        syncTaskOptsVisibility();
      }
    } else if (isPhysics) {
      if ($('f_task') && $('f_task').value !== 'physics') {
        $('f_task').value = 'physics';
        syncTaskOptsVisibility();
      }
    }
    renderTargetPicker();
    refreshCommand();
    if (!opts || !opts.skipCheck) {
      clearTimeout(columnCheckTimer);
      if (!isPhysics) checkColumns();
    }
  }

  if ($('goalPredictBtn')) {
    $('goalPredictBtn').addEventListener('click', () => {
      setGoalMode('predict');
      ACDSOFeedback.toast('Goal mode: Predict & Train (--predict)', 'info', { durationMs: 2000, triggerEl: $('goalPredictBtn') });
    });
  }
  if ($('goalTrainBtn')) {
    $('goalTrainBtn').addEventListener('click', () => {
      setGoalMode('train');
      ACDSOFeedback.toast('Goal mode: Train Only (--target)', 'info', { durationMs: 2000, triggerEl: $('goalTrainBtn') });
    });
  }
  if ($('goalPhysicsBtn')) {
    $('goalPhysicsBtn').addEventListener('click', () => {
      setGoalMode('physics');
      ACDSOFeedback.toast('Goal mode: Physics / HEP (--task physics)', 'info', { durationMs: 2000, triggerEl: $('goalPhysicsBtn') });
    });
  }

  function activeTargetSelectId() {
    return state.goalMode === 'train' ? 'f_target' : 'f_predict';
  }

  function renderTargetPicker() {
    const listEl = $('targetPickerList');
    if (!listEl) return;
    if (!state.columns.length) {
      listEl.innerHTML = '<div class="hint" style="padding:10px; margin:0">Upload or load a dataset to browse columns.</div>';
      return;
    }
    const term = ($('targetSearch').value || '').trim().toLowerCase();
    const sel = $(activeTargetSelectId());
    const selectedVals = new Set(Array.from(sel.selectedOptions).map((o) => o.value));
    const statsByName = new Map(state.columnStats.map((s) => [s.name, s]));

    const rows = state.columns.filter((col) => {
      if (!term) return true;
      const st = statsByName.get(col);
      const dt = (st ? st.dtype : (state.dtypes[col] || '')).toLowerCase();
      return col.toLowerCase().includes(term) || dt.includes(term);
    });

    if (!rows.length) {
      listEl.innerHTML = '<div class="hint" style="padding:10px; margin:0">No columns match "' + esc(term) + '".</div>';
      return;
    }

    listEl.innerHTML = rows.map((col) => {
      const st = statsByName.get(col) || {
        name: col, dtype: state.dtypes[col] || '', nunique: null, null_pct: null,
        role_hint: 'categorical', predictable: state.predictableSet.has(col), exclude_reason: null,
      };
      const isPred = st.predictable !== false && state.predictableSet.has(col);
      const isSel = selectedVals.has(col);
      const roleClass = st.role_hint === 'numeric' ? 'badge-num'
        : st.role_hint === 'datetime' ? 'badge-date'
        : (st.role_hint === 'id' || st.role_hint === 'constant') ? 'badge-id' : 'badge-cat';
      const metaBadges = [
        st.dtype ? '<span class="badge ' + roleClass + '">' + esc(st.dtype) + '</span>' : '',
        st.nunique != null ? '<span class="badge">' + st.nunique + ' uniq</span>' : '',
        st.null_pct != null && st.null_pct > 0 ? '<span class="badge">' + st.null_pct + '% null</span>' : '',
        !isPred && st.role_hint ? '<span class="badge badge-id">' + esc(st.role_hint) + '</span>' : '',
      ].filter(Boolean).join(' ');

      return '<div class="picker-item' + (isSel ? ' selected' : '') + (!isPred ? ' disabled' : '') + '" ' +
        'data-col="' + esc(col) + '" data-pred="' + (isPred ? '1' : '0') + '" ' +
        (st.exclude_reason ? 'title="' + esc(st.exclude_reason) + '"' : '') + '>' +
        '<span><strong>' + esc(col) + '</strong>' +
        (!isPred && st.exclude_reason ? ' <span class="hint" style="margin:0">(' + esc(st.exclude_reason) + ')</span>' : '') +
        '</span><span class="row" style="gap:4px">' + metaBadges + '</span></div>';
    }).join('');

    listEl.querySelectorAll('.picker-item').forEach((row) => {
      row.addEventListener('click', () => {
        if (row.dataset.pred !== '1') return;
        const col = row.dataset.col;
        const targetSel = $(activeTargetSelectId());
        Array.from(targetSel.options).forEach((o) => {
          if (o.value === col) o.selected = !o.selected;
        });
        targetSel.dispatchEvent(new Event('change', { bubbles: true }));
        renderTargetPicker();
      });
    });
  }

  if ($('targetSearch')) $('targetSearch').addEventListener('input', renderTargetPicker);
  if ($('f_predict')) $('f_predict').addEventListener('change', renderTargetPicker);
  if ($('f_target')) $('f_target').addEventListener('change', renderTargetPicker);

  if ($('excludeSearch')) {
    $('excludeSearch').addEventListener('input', () => {
      const term = ($('excludeSearch').value || '').trim().toLowerCase();
      Array.from($('f_exclude').options).forEach((opt) => {
        opt.hidden = Boolean(term) && !opt.value.toLowerCase().includes(term);
      });
    });
  }

  /* ── target suggestion ─────────────────────────────────────────────── */
  async function loadTargetSuggestion() {
    const predictBox = $('targetSuggestion');
    const trainBox = $('trainTargetSuggestion');
    const btn = $('suggestTargetBtn');
    if (!state.uploadId || !btn) return;
    btn.disabled = true;
    btn.textContent = 'Analyzing targets…';
    try {
      const r = await safeFetchJson('/api/suggest-target', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ upload_id: state.uploadId }),
      });
      if (!r.ok) {
        const box = state.goalMode === 'predict' ? predictBox : trainBox;
        box.style.display = 'block';
        box.innerHTML = '<div class="msg warn" style="display:block">Could not auto-suggest targets: ' + esc(r.error) + '</div>';
        return;
      }
      const suggestions = (r.data && r.data.suggestions) || [];
      if (!suggestions.length) {
        const box = state.goalMode === 'predict' ? predictBox : trainBox;
        box.style.display = 'block';
        box.innerHTML = '<div class="msg warn" style="display:block">No predictable target columns were detected automatically. Check the excluded reasons above.</div>';
        return;
      }
      renderSuggestionBox(predictBox, r.data, 'f_predict');
      renderSuggestionBox(trainBox, r.data, 'f_target');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Suggest target';
    }
  }

  if ($('suggestTargetBtn')) {
    $('suggestTargetBtn').addEventListener('click', () => {
      if (!state.uploadId) {
        ACDSOFeedback.pulse($('suggestTargetBtn'), 'err', 'Load file first', 1400);
        flash('Upload or load a dataset file first to suggest targets.', 'warn', 'uploadMsg');
        return;
      }
      loadTargetSuggestion().then(() => {
        ACDSOFeedback.pulse($('suggestTargetBtn'), 'ok', 'Suggested', 1200);
        ACDSOFeedback.toast('Target column suggestions updated.', 'ok', { triggerEl: $('suggestTargetBtn') });
      });
    });
  }

  function fmtVotes(votes) {
    if (!votes) return '';
    const parts = [];
    const rb = toFiniteNum(votes.rule_based);
    if (Number.isFinite(rb)) parts.push('naming/dtype: ' + rb.toFixed(2));
    const lm = votes.learnability ? toFiniteNum(votes.learnability.score) : NaN;
    if (votes.learnability && Number.isFinite(lm)) parts.push(String(votes.learnability.metric || 'score') + '=' + lm.toFixed(2));
    else parts.push('learnability: n/a');
    return parts.length ? ' · votes: ' + parts.join(', ') : '';
  }

  function renderSuggestionBox(box, data, targetFieldId) {
    const sourceNote = data.source === 'llm'
      ? 'LLM verdict, weighing votes against column semantics'
      : 'rules + fast CV learnability';
    box.style.display = 'block';
    box.innerHTML = data.suggestions.map((s, i) =>
      '<div class="msg ok" style="display:block; margin-bottom:6px">' +
      '<strong>Suggested target: ' + esc(s.column) + '</strong> ' +
      '<button type="button" class="sm use-suggestion" data-col="' + esc(s.column) + '" style="margin-left:8px">Use this</button>' +
      '<div class="hint" style="margin:4px 0 0">' + esc(s.reason) + esc(fmtVotes(s.votes)) +
      (i === 0 ? ' (' + sourceNote + ')' : '') + '</div></div>'
    ).join('');
    box.querySelectorAll('.use-suggestion').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sel = $(targetFieldId);
        const col = btn.dataset.col;
        Array.from(sel.options).forEach((o) => { if (o.value === col) o.selected = true; });
        sel.dispatchEvent(new Event('change', { bubbles: true }));
        renderTargetPicker();
      });
    });
  }

  function renderPreview(columns, rows, dtypes) {
    const head = '<thead><tr>' + columns.map(
      (c) => '<th scope="col">' + esc(c) + '<br><span class="hint" style="margin:0">' + esc(dtypes[c] || '') + '</span></th>'
    ).join('') + '</tr></thead>';
    const body = '<tbody>' + rows.map(
      (r) => '<tr>' + columns.map((c) => '<td>' + esc(r[c] === null || r[c] === undefined ? '' : String(r[c])) + '</td>').join('') + '</tr>'
    ).join('') + '</tbody>';
    $('preview').innerHTML = head + body;
  }

  function fillColumnSelects(columns) {
    document.querySelectorAll('select[data-columns]').forEach((sel) => {
      const blank = sel.multiple ? '' : '<option value="">(none)</option>';
      sel.innerHTML = blank +
        columns.map((c) => '<option value="' + esc(c) + '">' + esc(c) + '</option>').join('');
    });
  }

  function restrictPredictTargetOptions(predictable, allColumns) {
    const blockedCount = allColumns.length - predictable.length;
    ['f_predict', 'f_target'].forEach((id) => {
      const sel = $(id);
      if (!sel) return;
      sel.innerHTML = predictable.map((c) => '<option value="' + esc(c) + '">' + esc(c) + '</option>').join('');
    });
    const note = $('predictHiddenNote');
    if (note) {
      note.textContent = blockedCount > 0
        ? blockedCount + ' column(s) marked non-predictable (date/period, constant, ID, or high-cardinality categorical).'
        : '';
    }
  }

  /* ── run mode syncing ──────────────────────────────────────────────── */
  const MODE_HINTS = {
    standard: 'Runs full EDA, Risk Analysis, AutoML, and Time Series on your dataset.',
    quick: 'Fast EDA + AutoML (--simple). Skips Time Series and benchmark comparisons.',
    benchmark: 'Compares ACDSO against external AutoML benchmarks (--benchmark).',
    decision: 'Runs causal uplift & action optimization (--decision) with optional treatment & budget.',
    modes: 'Select a specialized built-in mode below.',
  };

  function syncDecisionOptsVisibility() {
    if ($('decisionOptsWrap') && $('f_decision')) {
      $('decisionOptsWrap').style.display = $('f_decision').checked ? 'block' : 'none';
    }
  }

  const TASK_TARGET_HINTS = {
    auto: 'Pick target column(s) above. Leave Task on auto to infer classification vs regression.',
    classification: 'Pick a categorical or binary target column to classify.',
    regression: 'Pick a continuous numeric target column to regress.',
    clustering: 'Clustering is targetless -- no Predict/Target column is needed.',
    anomaly: 'Anomaly detection is targetless -- no Predict/Target column is needed.',
    multilabel: 'Pick 2+ target columns (or a delimited multi-label column).',
    ranking: 'Pick a relevance target column and a Query group column (--query-col).',
    survival: 'Pick Time column (--time-col) and Event column (--event-col), or 2 target columns.',
    recommender: 'Recommender is targetless -- pick User (--user-col) and Item (--item-col) columns.',
    transfer: 'Pick a target column (and optional text/image columns) for transfer learning.',
    physics: 'Physics / HEP mode runs on a dataset folder (--dataset-dir) or scientific/physics file (--file) and writes JSON, HTML, Markdown reports & optional figures.',
    astro: 'Exoplanet transit mode runs on a TESS/Kepler FITS file (--file), light-curve folder (--dataset-dir), or MAST target star (--astro-target) with fail-closed Gate 0-2 vetting.',
  };

  function syncTaskOptsVisibility() {
    const task = ($('f_task') && $('f_task').value) ? String($('f_task').value).trim().toLowerCase() : 'auto';
    const wraps = {
      physicsOptsWrap: task === 'physics',
      astroOptsWrap: task === 'astro',
      clusterOptsWrap: task === 'clustering',
      anomalyOptsWrap: task === 'anomaly',
      survivalOptsWrap: task === 'survival',
      rankingOptsWrap: task === 'ranking',
      recommenderOptsWrap: task === 'recommender',
    };
    for (const [id, show] of Object.entries(wraps)) {
      if ($(id)) $(id).style.display = show ? 'block' : 'none';
    }
    if ($('goalPhysicsBtn')) {
      if (task === 'physics') {
        state.goalMode = 'physics';
        $('goalPhysicsBtn').classList.add('active');
        if ($('goalPredictBtn')) $('goalPredictBtn').classList.remove('active');
        if ($('goalTrainBtn')) $('goalTrainBtn').classList.remove('active');
      } else if (state.goalMode === 'physics') {
        state.goalMode = 'predict';
        $('goalPhysicsBtn').classList.remove('active');
        if ($('goalPredictBtn')) $('goalPredictBtn').classList.add('active');
      }
    }
    if ($('taskTargetHint')) {
      $('taskTargetHint').textContent = TASK_TARGET_HINTS[task] || '';
    }
  }

  if ($('f_task')) {
    $('f_task').addEventListener('change', () => {
      syncTaskOptsVisibility();
      refreshCommand();
      checkColumns();
    });
  }

  if ($('runMode')) {
    $('runMode').addEventListener('change', () => {
      const m = $('runMode').value;
      $('runModeHint').textContent = MODE_HINTS[m] || '';
      $('modeSwitchesWrap').style.display = m === 'modes' ? 'block' : 'none';

      $('f_simple').checked = (m === 'quick');
      $('f_benchmark').checked = (m === 'benchmark');
      $('f_skip_benchmark').checked = (m !== 'benchmark');
      $('f_decision').checked = (m === 'decision');
      if (m !== 'modes') {
        $('f_timeseries').checked = false;
        $('f_policy').checked = false;
        $('f_v3').checked = false;
        $('f_all').checked = false;
      }
      syncDecisionOptsVisibility();
      refreshCommand();
    });
  }
  if ($('f_decision')) $('f_decision').addEventListener('change', syncDecisionOptsVisibility);

  /* ── forecast + SVG chart ──────────────────────────────────────────── */
  function preselectForecastColumns(columns, dtypes) {
    const isNumeric = (c) => /int|float/i.test(dtypes[c] || '');
    const dateCandidates = columns.filter((c) => !isNumeric(c));
    const dateGuess = dateCandidates.find((c) => /^(date|month|period|day|time|timestamp)$/i.test(c))
      || dateCandidates.find((c) => /date|month|period|time/i.test(c));
    const numeric = columns.filter(isNumeric);
    const valueGuess = numeric.find((c) => /total|amount|bytes|transfer|value|cost|qty|count|price/i.test(c))
      || numeric[0];
    if (dateGuess && $('fc_date')) $('fc_date').value = dateGuess;
    if (valueGuess && $('fc_value')) $('fc_value').value = valueGuess;
  }

  function renderForecast(d) {
    const col = d.value_col;
    const agg = d.aggregation;
    const rows = (label, items) => items.map((p) =>
      '<tr><td>' + esc(p.period) + '</td><td>' + fmtValue(p.value, col) + '</td>' +
      '<td class="hint" style="margin:0">' + label + '</td></tr>').join('');

    const hist = rows('actual', d.history);
    const fc = d.forecast.map((p) =>
      '<tr style="background:rgba(91,157,255,.10)"><td><strong>' + esc(p.period) + '</strong></td>' +
      '<td><strong>' + fmtValue(p.value, col) + '</strong></td>' +
      '<td class="hint" style="margin:0">forecast</td></tr>').join('');

    const methods = d.methods.map((m) =>
      '<tr' + (m.method === d.chosen_method ? ' style="background:rgba(79,209,139,.12)"' : '') +
      '><td>' + esc(m.method) + '</td><td>' +
      (m.mae == null ? '<span class="hint" style="margin:0">not testable</span>' : fmtValue(m.mae, col)) +
      '</td><td>' + (m.method === d.chosen_method ? '&#10003; selected' : '') + '</td></tr>').join('');

    const chartSvg = Charts.renderForecastChart ? Charts.renderForecastChart(d) : '';
    $('fcOut').innerHTML =
      '<div class="row" style="gap:18px; margin-bottom:10px">' +
        '<div><div class="hint" style="margin:0">next ' + d.forecast.length + ' periods</div>' +
        '<strong style="font-size:20px">' + fmtValue(d.forecast_total, col) + '</strong></div>' +
        '<div><div class="hint" style="margin:0">method (lowest backtest MAE)</div>' +
        '<strong>' + esc(d.chosen_method) + '</strong></div>' +
        '<div><div class="hint" style="margin:0">grain / periods</div>' +
        '<strong>' + esc(agg.grain) + ' &middot; ' + agg.periods + '</strong></div>' +
      '</div>' +
      '<div class="hint">' + agg.rows_used.toLocaleString() + ' of ' +
        agg.rows_in.toLocaleString() + ' rows aggregated by ' + esc(agg.agg) +
        (agg.dropped_periods.length ? ' &middot; dropped ' + agg.dropped_periods.map((p) => esc(p)).join(', ') : '') +
      '</div>' +
      chartSvg +
      '<div class="row" style="margin:10px 0">' +
        '<a class="btn primary" href="/api/artifact?path=' + encodeURIComponent(d.csv_path) + '">Download CSV</a>' +
        '<a class="btn sm" href="/api/print/artifact?path=' + encodeURIComponent(d.csv_path) + '&autoprint=1" target="_blank" rel="noopener">Print Forecast</a>' +
        '<button type="button" class="sm inspect-btn" data-path="' + esc(d.csv_path) + '">Inspect CSV</button>' +
        '<span class="hint" style="margin:0">' + esc(d.csv_path) + '</span>' +
      '</div>' +
      '<div class="scroll-x" tabindex="0" role="region" aria-label="Forecast table" style="max-height:240px; overflow-y:auto">' +
        '<table><thead><tr><th>period</th><th>' + esc(col) + '</th><th></th></tr></thead><tbody>' + hist + fc + '</tbody></table></div>' +
      '<details style="margin-top:12px"><summary class="hint" style="cursor:pointer">' +
        'method comparison (one-step-ahead backtest)</summary>' +
        '<table><thead><tr><th>method</th><th>MAE</th><th></th></tr></thead><tbody>' + methods + '</tbody></table></details>' +
      (d.warnings && d.warnings.length
        ? '<div class="msg warn" style="display:block; margin-top:12px"><strong>Notes:</strong><ul style="margin:6px 0 0 18px">' +
          d.warnings.map((w) => '<li>' + esc(w) + '</li>').join('') + '</ul></div>'
        : '');
    $('fcOut').querySelectorAll('.inspect-btn').forEach((b) => {
      b.addEventListener('click', () => inspectReport(b.dataset.path));
    });
  }

  if ($('fcBtn')) {
    $('fcBtn').addEventListener('click', async () => {
      flash('', 'err', 'fcMsg');
      if (!state.uploadId) { flash('Upload or load a dataset first.', 'err', 'fcMsg'); return; }
      const rawH = $('fc_horizon').value;
      const hNum = Number(rawH);
      if (!rawH || !Number.isInteger(hNum) || hNum < 1 || hNum > 36) {
        flash('Forecast periods must be a whole number between 1 and 36.', 'err', 'fcMsg');
        return;
      }
      const body = {
        upload_id: state.uploadId,
        date_col: $('fc_date').value,
        value_col: $('fc_value').value,
        agg: $('fc_agg').value,
        horizon: hNum,
        drop_first: $('fc_drop_first').checked,
        drop_last: $('fc_drop_last').checked,
      };
      if (!body.date_col || !body.value_col) {
        flash('Pick both a period column and a value column.', 'err', 'fcMsg');
        return;
      }
      $('fcBtn').disabled = true;
      $('fcStatus').textContent = 'aggregating and forecasting…';
      try {
        const r = await safeFetchJson('/api/forecast', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (!r.ok) {
          flash(r.error || 'Forecast failed', 'err', 'fcMsg');
          $('fcOut').innerHTML = '';
          return;
        }
        renderForecast(r.data);
      } finally {
        $('fcBtn').disabled = false;
        $('fcStatus').textContent = '';
      }
    });
  }

  /* ── payload + command preview ──────────────────────────────────────── */
  const CLUSTER_ONLY_FLAGS = new Set(['cluster_algo', 'n_clusters', 'dim_reduce', 'cluster_metric']);
  const ANOMALY_ONLY_FLAGS = new Set(['anomaly_algo', 'contamination']);
  const SURVIVAL_ONLY_FLAGS = new Set(['time_col', 'event_col']);
  const RANKING_ONLY_FLAGS = new Set(['query_col']);
  const RECOMMENDER_ONLY_FLAGS = new Set(['user_col', 'item_col', 'rating_col']);
  const PHYSICS_ONLY_FLAGS = new Set(['physics_mode', 'unfolding', 'lean_audit']);
  const ASTRO_ONLY_FLAGS = new Set(['astro_target', 'detrend_method', 'min_period', 'max_period', 'vet_benchmark']);
  const SCIENTIFIC_SHARED_FLAGS = new Set(['plots', 'gate0_advisory', 'dataset_dir']);

  function collectPayload() {
    const useFolder = state.activeSource === 'folder' && Boolean(state.folderId);
    const payload = {
      upload_id: useFolder ? null : state.uploadId,
      folder_id: useFolder ? state.folderId : null,
    };
    const decisionActive = $('f_decision') ? $('f_decision').checked : false;
    const task = ($('f_task') && $('f_task').value) ? String($('f_task').value).trim().toLowerCase() : 'auto';
    const formEl = $('form');
    if (formEl) {
      formEl.querySelectorAll('[data-kind]').forEach((el) => {
        if ((el.name === 'treatment' || el.name === 'budget') && !decisionActive) return;
        if (CLUSTER_ONLY_FLAGS.has(el.name) && task !== 'clustering') return;
        if (ANOMALY_ONLY_FLAGS.has(el.name) && task !== 'anomaly') return;
        if (SURVIVAL_ONLY_FLAGS.has(el.name) && task !== 'survival') return;
        if (RANKING_ONLY_FLAGS.has(el.name) && task !== 'ranking') return;
        if (RECOMMENDER_ONLY_FLAGS.has(el.name) && task !== 'recommender') return;
        if (PHYSICS_ONLY_FLAGS.has(el.name) && task !== 'physics') return;
        if (ASTRO_ONLY_FLAGS.has(el.name) && task !== 'astro') return;
        if (SCIENTIFIC_SHARED_FLAGS.has(el.name) && task !== 'physics' && task !== 'astro') return;
        if ((el.name === 'predict' || el.name === 'target') && (task === 'clustering' || task === 'anomaly' || task === 'recommender' || task === 'astro' || (task === 'physics' && useFolder))) {
          payload[el.name] = [];
          return;
        }
        const kind = el.dataset.kind;
        if (kind === 'bool') {
          payload[el.name] = el.checked;
        } else if (el.multiple) {
          payload[el.name] = Array.from(el.selectedOptions).map((o) => o.value).filter(Boolean);
        } else if (kind === 'int' || kind === 'float') {
          payload[el.name] = el.value === '' ? null : Number(el.value);
        } else {
          payload[el.name] = el.value;
        }
      });
    }
    if ($('queueIfBusy') && $('queueIfBusy').checked) {
      payload.queue = true;
    }
    return payload;
  }

  function refreshCommand() {
    const cmdEl = $('cmd');
    if (!cmdEl) return;
    const p = collectPayload();
    const task = String(p.task || 'auto').trim().toLowerCase();
    const useFolder = Boolean(p.folder_id || ((task === 'physics' || task === 'astro') && p.dataset_dir && !p.upload_id));
    const parts = ['python', 'run_acdso.py'];
    if (useFolder) {
      const dd = p.dataset_dir || state.folderPath || '<folder>';
      parts.push('--dataset-dir', quoteArg(dd));
    } else if (state.uploadId) {
      const disp = state.uploadIsLocal && state.uploadLocalPath
        ? state.uploadLocalPath
        : ('uploads/' + (state.uploadFileName || '<your file>'));
      parts.push('--file', quoteArg(disp));
    }
    for (const meta of FLAG_META) {
      if (meta.name === 'dataset_dir') continue;
      if (PHYSICS_ONLY_FLAGS.has(meta.name) && task !== 'physics') continue;
      if (ASTRO_ONLY_FLAGS.has(meta.name) && task !== 'astro') continue;
      if (SCIENTIFIC_SHARED_FLAGS.has(meta.name) && task !== 'physics' && task !== 'astro') continue;
      if ((task === 'physics' || task === 'astro') && (meta.name === 'autonomous' || meta.name === 'skip_benchmark' || meta.name === 'horizon' || meta.name === 'time_budget')) {
        continue;
      }
      if ((meta.name === 'predict' || meta.name === 'target') && (task === 'clustering' || task === 'anomaly' || task === 'recommender' || task === 'astro' || (task === 'physics' && useFolder))) {
        continue;
      }
      const v = p[meta.name];
      if (meta.kind === 'bool') { if (v) parts.push(meta.cli); continue; }
      if (meta.kind === 'columns') {
        const joined = (Array.isArray(v) ? v : String(v || '').split(','))
          .map((s) => s.trim()).filter(Boolean).join(',');
        if (joined) parts.push(meta.cli, joined);
        continue;
      }
      if (v === null || v === '' || v === undefined) continue;
      if (meta.name === 'contamination') {
        const ct = String(v).trim().toLowerCase();
        if (ct === '' || ct === 'auto') continue;
      }
      if (meta.kind === 'choice' && String(v) === String(meta.default)) continue;
      parts.push(meta.cli, quoteArg(String(v)));
    }
    cmdEl.textContent = parts.join(' ');
  }

  if ($('form')) {
    $('form').addEventListener('input', () => { refreshCommand(); persistWorkbenchSession(); });
    $('form').addEventListener('change', () => { refreshCommand(); persistWorkbenchSession(); });
  }

  /* ── column-role validation & horizon suggestion ────────────────────── */
  const ROLE_FIELDS = [
    'f_predict', 'f_target', 'f_exclude', 'f_datetime_col', 'f_treatment',
    'f_group_col', 'f_text_cols', 'f_image_cols', 'f_time_col', 'f_event_col',
    'f_query_col', 'f_user_col', 'f_item_col', 'f_rating_col',
  ];
  let columnCheckTimer = null;
  let horizonCheckTimer = null;

  function renderColumnCheck(result) {
    state.columnsBlocked = !result.ok;
    const box = $('colCheck');
    if (!box) return;
    if (!result.issues || !result.issues.length) { box.innerHTML = ''; return; }
    const rows = result.issues.map((i) =>
      '<div class="msg ' + (i.severity === 'block' ? 'err' : 'warn') + '" style="display:block; margin-bottom:6px">' +
      (i.severity === 'block' ? '&#10060; ' : '&#9888; ') + esc(i.message) + '</div>'
    ).join('');
    const sourceNote = result.source === 'llm' ? 'rules + LLM check' : 'rule-based check';
    box.innerHTML = rows + '<div class="hint" style="margin:0">' + sourceNote + '</div>';
  }

  function collectColumnValues(id) {
    const el = $(id);
    if (!el) return [];
    return el.multiple ? Array.from(el.selectedOptions).map((o) => o.value).filter(Boolean)
                        : (el.value ? [el.value] : []);
  }

  async function checkColumns() {
    if (!state.uploadId) { renderColumnCheck({ ok: true, issues: [] }); return; }
    const roles = {
      upload_id: state.uploadId,
      task: ($('f_task') && $('f_task').value) ? $('f_task').value : 'auto',
      predict: collectColumnValues('f_predict'),
      target: collectColumnValues('f_target'),
      exclude: collectColumnValues('f_exclude'),
      datetime_col: collectColumnValues('f_datetime_col'),
      treatment: collectColumnValues('f_treatment'),
      group_col: collectColumnValues('f_group_col'),
      text_cols: collectColumnValues('f_text_cols'),
      image_cols: collectColumnValues('f_image_cols'),
      time_col: collectColumnValues('f_time_col'),
      event_col: collectColumnValues('f_event_col'),
      query_col: collectColumnValues('f_query_col'),
      user_col: collectColumnValues('f_user_col'),
      item_col: collectColumnValues('f_item_col'),
      rating_col: collectColumnValues('f_rating_col'),
    };
    const hasAnyRole = [
      'predict', 'target', 'exclude', 'datetime_col', 'treatment',
      'group_col', 'text_cols', 'image_cols', 'time_col', 'event_col',
      'query_col', 'user_col', 'item_col', 'rating_col',
    ].some((k) => roles[k].length > 0);
    if (!hasAnyRole) {
      renderColumnCheck({ ok: true, issues: [] });
      return;
    }
    const r = await safeFetchJson('/api/validate-columns', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(roles),
    });
    if (r.ok && r.data) renderColumnCheck(r.data);
    else if ($('colCheck')) $('colCheck').innerHTML = '<div class="msg warn" style="display:block">Column validation check unavailable: ' + esc(r.error) + '</div>';
  }

  ROLE_FIELDS.forEach((id) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener('change', () => {
      clearTimeout(columnCheckTimer);
      columnCheckTimer = setTimeout(checkColumns, 300);
      clearTimeout(horizonCheckTimer);
      horizonCheckTimer = setTimeout(loadHorizonSuggestion, 350);
    });
  });

  async function loadHorizonSuggestion() {
    const box = $('horizonSuggestion');
    if (!box) return;
    box.style.display = 'none';
    const datetimeCol = collectColumnValues('f_datetime_col')[0];
    const targetCol = collectColumnValues('f_predict')[0] || collectColumnValues('f_target')[0];
    if (!state.uploadId || !datetimeCol || !targetCol) return;

    const r = await safeFetchJson('/api/suggest-horizon', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ upload_id: state.uploadId, datetime_col: datetimeCol, target_col: targetCol }),
    });
    if (!r.ok) {
      box.style.display = 'block';
      box.innerHTML = '<div class="msg warn" style="display:block">Could not suggest horizon: ' + esc(r.error) + '</div>';
      return;
    }
    const data = r.data;
    if (!data || data.horizon == null) return;
    const sourceNote = data.source === 'llm' ? 'LLM + seasonality' : 'seasonality data vote';
    let voteText = '';
    if (data.votes && data.votes.data) {
      const dv = data.votes.data;
      voteText = dv.seasonality_period
        ? ' · seasonality period ' + dv.seasonality_period + ' (strength ' + dv.seasonality_strength.toFixed(2) + ')'
        : ' · no strong seasonality detected';
    }
    box.style.display = 'block';
    box.innerHTML =
      '<div class="msg ok" style="display:block">' +
      '<strong>Suggested horizon: ' + esc(String(data.horizon)) + '</strong> ' +
      '<button type="button" class="sm" id="useSuggestedHorizon" style="margin-left:8px">Use this</button>' +
      '<div class="hint" style="margin:4px 0 0">' + esc(data.reason) + esc(voteText) +
      ' (' + sourceNote + ')</div></div>';
    $('useSuggestedHorizon').addEventListener('click', () => {
      $('f_horizon').value = data.horizon;
      $('f_horizon').dispatchEvent(new Event('input', { bubbles: true }));
    });
  }

  /* ── natural-language plan ─────────────────────────────────────────── */
  if ($('nlPlanBtn')) {
    $('nlPlanBtn').addEventListener('click', async () => {
      const prompt = $('nlPrompt').value.trim();
      const status = $('nlPlanStatus');
      $('nlPlanOut').innerHTML = '';
      if (!state.uploadId) { status.textContent = 'Upload or load a dataset first.'; return; }
      if (!prompt) { status.textContent = 'Type a request first.'; return; }
      $('nlPlanBtn').disabled = true;
      status.textContent = 'Thinking…';
      try {
        const r = await safeFetchJson('/api/nl-plan', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ upload_id: state.uploadId, prompt }),
        });
        if (!r.ok) { status.textContent = r.error || 'Could not build a plan.'; return; }
        status.textContent = '';
        renderNlPlan(r.data);
      } finally {
        $('nlPlanBtn').disabled = false;
      }
    });
  }

  function renderNlPlan(plan) {
    const sourceNote = plan.method === 'llm' ? 'LLM-parsed' : 'keyword match';
    const warnings = (plan.warnings || []).map((w) =>
      '<div class="msg warn" style="display:block; margin-bottom:6px">&#9888; ' + esc(w) + '</div>'
    ).join('');
    const taskName = plan.task || 'auto';
    const isTargetless = taskName === 'clustering' || taskName === 'anomaly' || taskName === 'survival' || taskName === 'recommender';
    const predText = (plan.predict || []).join(', ') || (isTargetless ? '(not required for ' + taskName + ')' : '(none found)');
    const extraPairs = [
      ['Group column', plan.group_col],
      ['CV strategy', plan.cv_strategy],
      ['Text columns', plan.text_cols],
      ['NLP method', plan.nlp_method],
      ['Cluster algo', plan.cluster_algo],
      ['Dim reduce', plan.dim_reduce],
      ['Anomaly algo', plan.anomaly_algo],
      ['Time column', plan.time_col],
      ['Event column', plan.event_col],
      ['Query column', plan.query_col],
      ['User column', plan.user_col],
      ['Item column', plan.item_col],
      ['Rating column', plan.rating_col],
      ['Scale mode', plan.scale_mode],
      ['Image columns', plan.image_cols],
      ['Transfer backend', plan.transfer_backend],
      ['Transfer strategy', plan.transfer_strategy],
    ].map(([lbl, v]) => {
      const text = Array.isArray(v) ? v.join(', ') : (v || '');
      return text ? '<strong>' + esc(lbl) + ':</strong> ' + esc(text) + '<br>' : '';
    }).join('');
    $('nlPlanOut').innerHTML =
      warnings +
      '<div class="msg ok" style="display:block">' +
      '<strong>Predict:</strong> ' + esc(predText) + '<br>' +
      '<strong>Task:</strong> ' + esc(taskName) + '<br>' +
      (plan.exclude && plan.exclude.length ? '<strong>Exclude:</strong> ' + esc(plan.exclude.join(', ')) + '<br>' : '') +
      (plan.datetime_col && plan.datetime_col.length ? '<strong>Datetime column:</strong> ' + esc(plan.datetime_col.join(', ')) + '<br>' : '') +
      extraPairs +
      '<div class="hint" style="margin:6px 0 0">' + esc(plan.explanation) + ' (' + sourceNote + ')</div>' +
      '<div class="row" style="margin-top:10px">' +
      '<button type="button" class="sm" id="nlApply">Use this plan</button>' +
      '<span class="hint" style="margin:0">Applies to Task &amp; Target above &mdash; review, then press Run.</span>' +
      '</div></div>';
    $('nlApply').addEventListener('click', () => applyNlPlan(plan));
  }

  function setColumnSelect(id, values) {
    const sel = $(id);
    if (!sel) return;
    const wanted = new Set(Array.isArray(values) ? values : (values ? [values] : []));
    Array.from(sel.options).forEach((o) => { o.selected = wanted.has(o.value); });
    if (!sel.multiple && wanted.size === 1) {
      sel.value = Array.from(wanted)[0];
    } else if (!sel.multiple && wanted.size === 0) {
      sel.value = '';
    }
    sel.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function applyNlPlan(plan) {
    setGoalMode('predict', { skipCheck: true });
    if ($('f_task')) {
      $('f_task').value = plan.task || 'auto';
      syncTaskOptsVisibility();
    }
    const rawPred = plan.predict || [];
    const allowedPred = state.predictableSet && state.predictableSet.size
      ? rawPred.filter((c) => state.predictableSet.has(c))
      : rawPred;
    const skipped = rawPred.filter((c) => !allowedPred.includes(c));
    setColumnSelect('f_predict', allowedPred);
    setColumnSelect('f_exclude', plan.exclude);
    setColumnSelect('f_datetime_col', plan.datetime_col);
    setColumnSelect('f_group_col', plan.group_col);
    setColumnSelect('f_text_cols', plan.text_cols);
    setColumnSelect('f_image_cols', plan.image_cols);
    setColumnSelect('f_time_col', plan.time_col);
    setColumnSelect('f_event_col', plan.event_col);
    setColumnSelect('f_query_col', plan.query_col);
    setColumnSelect('f_user_col', plan.user_col);
    setColumnSelect('f_item_col', plan.item_col);
    setColumnSelect('f_rating_col', plan.rating_col);
    if ($('f_cv_strategy')) $('f_cv_strategy').value = plan.cv_strategy || 'auto';
    if ($('f_nlp_method')) $('f_nlp_method').value = plan.nlp_method || 'auto';
    if ($('f_cluster_algo')) $('f_cluster_algo').value = plan.cluster_algo || 'auto';
    if ($('f_dim_reduce')) $('f_dim_reduce').value = plan.dim_reduce || 'none';
    if ($('f_cluster_metric')) $('f_cluster_metric').value = plan.cluster_metric || 'silhouette';
    if ($('f_anomaly_algo')) $('f_anomaly_algo').value = plan.anomaly_algo || 'auto';
    if ($('f_scale_mode')) $('f_scale_mode').value = plan.scale_mode || 'auto';
    if ($('f_transfer_backend')) $('f_transfer_backend').value = plan.transfer_backend || 'auto';
    if ($('f_transfer_strategy')) $('f_transfer_strategy').value = plan.transfer_strategy || 'auto';
    if ($('f_n_clusters')) $('f_n_clusters').value = plan.n_clusters != null ? String(plan.n_clusters) : '';
    if ($('f_contamination')) $('f_contamination').value = plan.contamination != null ? String(plan.contamination) : '';
    if ($('nlPlanStatus')) {
      $('nlPlanStatus').textContent = skipped.length
        ? ('Skipped non-predictable target(s): ' + skipped.join(', '))
        : '';
    }
    renderTargetPicker();
    refreshCommand();
    clearTimeout(columnCheckTimer);
    checkColumns();
  }

  /* ── preflight, run, stop, SSE streaming + polling fallback & queue ── */
  function validateRunPreflight(payload) {
    if (state.columnsBlocked) return 'Resolve the column selection conflict above before running.';
    const hasFolder = Boolean(payload.folder_id || (payload.dataset_dir && String(payload.dataset_dir).trim()));
    const hasInput = Boolean(state.uploadId || hasFolder);
    const task = String(payload.task || 'auto').trim().toLowerCase();
    const hasAstroTarget = Boolean(task === 'astro' && payload.astro_target && String(payload.astro_target).trim());
    const noFileMode = Boolean(
      payload.all || payload.v3 || payload.policy || payload.timeseries || payload.decision ||
      hasAstroTarget || (payload.benchmark && !hasInput)
    );
    if (!hasInput && !noFileMode) return 'Upload a dataset file, load a dataset folder, or pick a built-in demo mode.';
    const predict = payload.predict || [];
    const target = payload.target || [];
    if (hasInput && !noFileMode) {
      if (task === 'clustering' || task === 'anomaly' || task === 'physics' || task === 'astro') {
        // Targetless tasks permitted without predict/target
      } else if (task === 'survival') {
        const hasTime = Array.isArray(payload.time_col) ? payload.time_col.length > 0 : Boolean(payload.time_col);
        const hasEvent = Array.isArray(payload.event_col) ? payload.event_col.length > 0 : Boolean(payload.event_col);
        if (!(hasTime && hasEvent) && predict.length !== 2 && target.length !== 2) {
          return 'Survival analysis requires Time column + Event column (or 2 target columns).';
        }
      } else if (task === 'recommender') {
        const hasUser = Array.isArray(payload.user_col) ? payload.user_col.length > 0 : Boolean(payload.user_col);
        const hasItem = Array.isArray(payload.item_col) ? payload.item_col.length > 0 : Boolean(payload.item_col);
        if (!(hasUser && hasItem)) {
          return 'Recommender requires User column (--user-col) and Item column (--item-col).';
        }
      } else if (task === 'ranking') {
        const hasQuery = Array.isArray(payload.query_col) ? payload.query_col.length > 0 : Boolean(payload.query_col);
        const hasGroup = Array.isArray(payload.group_col) ? payload.group_col.length > 0 : Boolean(payload.group_col);
        if (!predict.length && !target.length) {
          return 'Ranking requires a relevance target column.';
        }
        if (!hasQuery && !hasGroup) {
          return 'Ranking requires a Query group column (--query-col or --group-col).';
        }
      } else if (!predict.length && !target.length) {
        return 'Pick at least one target column to predict or train on.';
      }
    }
    const exSet = new Set(payload.exclude || []);
    const overlap = [...predict, ...target].filter((c) => exSet.has(c));
    if (overlap.length) return 'Column conflict: ' + overlap.join(', ') + ' cannot be both target/predict and excluded.';
    if (predict.length && target.length) {
      const pSet = new Set(predict), tSet = new Set(target);
      const same = pSet.size === tSet.size && [...pSet].every((x) => tSet.has(x));
      if (!same) return 'Predict target(s) and Train-only target(s) differ; use the Goal toggle or clear one.';
    }
    if (payload.horizon != null && (!Number.isInteger(payload.horizon) || payload.horizon < 1)) {
      return 'Forecast horizon (--horizon) must be a positive integer (>= 1).';
    }
    if (payload.budget != null && (!Number.isFinite(payload.budget) || payload.budget < 0)) {
      return 'Budget constraint (--budget) must be a finite number >= 0.';
    }
    if (payload.time_budget != null && (!Number.isInteger(payload.time_budget) || payload.time_budget < 1)) {
      return 'Time budget (--time-budget) must be a positive integer (>= 1).';
    }
    if (payload.n_clusters != null && (!Number.isInteger(payload.n_clusters) || payload.n_clusters < 2)) {
      return 'Number of clusters (--n-clusters) must be an integer >= 2.';
    }
    if (payload.chunk_size != null && (!Number.isInteger(payload.chunk_size) || payload.chunk_size < 1)) {
      return 'Chunk size (--chunk-size) must be a positive integer (>= 1).';
    }
    if (payload.contamination != null && String(payload.contamination).trim() !== '') {
      const ct = String(payload.contamination).trim().toLowerCase();
      if (ct !== 'auto') {
        const cn = Number(ct);
        if (!Number.isFinite(cn) || cn <= 0 || cn > 0.5) {
          return "Contamination (--contamination) must be 'auto' or a finite number in (0, 0.5].";
        }
      }
    }
    return null;
  }

  function resetLogView(initialText) {
    state.logLines = [];
    if ($('log')) $('log').textContent = initialText || '';
    if ($('logCapNotice')) {
      $('logCapNotice').style.display = 'none';
      $('logCapNotice').textContent = '';
    }
  }

  function appendLogChunk(lines) {
    if (!lines || !lines.length) return;
    const logEl = $('log');
    if (!logEl) return;
    if (!state.logLines.length && logEl.textContent === 'Nothing running yet.') logEl.textContent = '';
    for (const l of lines) state.logLines.push(l);
    if (state.logLines.length > MAX_CLIENT_LOG_LINES) {
      state.logLines.splice(0, state.logLines.length - MAX_CLIENT_LOG_LINES);
      logEl.textContent = state.logLines.join('\n') + '\n';
      $('logCapNotice').style.display = 'block';
      $('logCapNotice').textContent = 'Showing last ' + MAX_CLIENT_LOG_LINES.toLocaleString() + ' lines (full log saved on disk).';
    } else {
      logEl.appendChild(document.createTextNode(lines.join('\n') + '\n'));
    }
    if ($('autoscroll') && $('autoscroll').checked) logEl.scrollTop = logEl.scrollHeight;
  }

  function renderProgress(prog, jobStatus) {
    const wrap = $('progressWrap');
    if (!wrap) return;
    const isRun = jobStatus === 'running' || jobStatus === 'queued';
    if ($('progressFill')) $('progressFill').classList.toggle('running', isRun);
    const steps = Array.from($('pipelineStepper').querySelectorAll('.step'));
    if (!prog) {
      if (isRun) {
        wrap.style.display = 'block';
        $('progressLabel').textContent = jobStatus === 'queued' ? 'Queued — waiting for active run…' : 'Running pipeline…';
        $('progressPct').textContent = jobStatus === 'queued' ? 'queued' : '…';
        $('progressFill').style.width = jobStatus === 'queued' ? '4%' : '10%';
      } else {
        wrap.style.display = 'none';
      }
      steps.forEach((el) => { el.className = 'step'; });
      return;
    }
    wrap.style.display = 'block';
    const pct = prog.percent != null ? prog.percent : 0;
    $('progressFill').style.width = pct + '%';
    $('progressPct').textContent = pct + '%';
    $('progressLabel').textContent = (prog.name || 'Pipeline') + (prog.detail ? ' — ' + prog.detail : '');

    const nameLower = String(prog.name || '').toLowerCase();
    let activeIdx = -1;
    if (nameLower) {
      activeIdx = steps.findIndex((el) => {
        const raw = [el.dataset.match || '', el.dataset.matchR7 || ''].join(',');
        const tokens = raw.split(',').map((s) => s.trim()).filter(Boolean);
        return tokens.some((tok) => nameLower.includes(tok));
      });
    }
    if (activeIdx < 0 && steps.length > 0) {
      const total = Number(prog.total || 0), phase = Number(prog.phase || 0);
      const ratio = total > 0 ? Math.min(1, Math.max(0, phase / total)) : Math.min(1, Math.max(0, pct / 100));
      activeIdx = Math.min(steps.length - 1, Math.max(0, Math.round(ratio * (steps.length - 1))));
    }

    steps.forEach((el, idx) => {
      el.className = 'step';
      if (jobStatus === 'finished') el.classList.add('done');
      else if (prog.status === 'error' && idx === activeIdx) el.classList.add('error');
      else if (idx < activeIdx || (idx === activeIdx && prog.status === 'done')) el.classList.add('done');
      else if (idx === activeIdx) el.classList.add('running');
    });
  }

  function setStreamBadge(mode) {
    const el = $('streamBadge');
    if (!el) return;
    if (mode === 'sse') {
      el.textContent = 'SSE live';
      el.className = 'stream-badge sse';
      el.style.display = 'inline';
    } else if (mode === 'poll') {
      el.textContent = 'polling';
      el.className = 'stream-badge';
      el.style.display = 'inline';
    } else {
      el.style.display = 'none';
    }
  }

  function teardownTracking() {
    if (state.sse) {
      try { state.sse.close(); } catch (_) {}
      state.sse = null;
    }
    if (state.poll) {
      clearInterval(state.poll);
      state.poll = null;
    }
    setStreamBadge(null);
  }

  async function loadQueue() {
    const box = $('queuePanel');
    if (!box) return;
    const r = await safeFetchJson('/api/queue');
    if (!r.ok || !r.data) return;
    const q = r.data.queue || [];
    if (!q.length) {
      box.style.display = 'none';
      box.innerHTML = '';
      return;
    }
    box.style.display = 'block';
    box.innerHTML =
      '<div class="hint" style="margin:0 0 6px"><strong>Queued Runs (' + q.length + ')</strong> — will start automatically in FIFO order</div>' +
      q.map((item) =>
        '<div class="queue-item"><span><strong>#' + item.queue_position + '</strong> <code class="inline">' + esc(item.job_id) + '</code> ' +
        '<span class="hint" style="margin:0">' + esc(String(item.command || '').slice(0, 80)) + '</span></span>' +
        '<button type="button" class="sm danger cancel-q-btn" data-jid="' + esc(item.job_id) + '">Cancel</button></div>'
      ).join('');
    box.querySelectorAll('.cancel-q-btn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        await safeFetchJson('/api/queue/' + encodeURIComponent(btn.dataset.jid), { method: 'DELETE' });
        loadQueue();
      });
    });
  }

  function handleJobTerminal(data) {
    teardownTracking();
    $('runBtn').disabled = false;
    $('stopBtn').disabled = true;
    $('stopBtn').textContent = 'Stop';
    loadReportHistory();
    loadQueue();
    if (data.status === 'finished' && state.autoInspectedJob !== state.jobId && data.artifacts && data.artifacts.length) {
      const preferred =
        data.artifacts.find((a) => /_combined\.json$/i.test(a.path)) ||
        data.artifacts.find((a) => /^audit_.*\.json$/i.test(a.name || a.path)) ||
        data.artifacts.find((a) => /^predictions_.*\.csv$/i.test(a.name || a.path));
      if (preferred) {
        state.autoInspectedJob = state.jobId;
        inspectReport(preferred.path);
      }
    }
    // Check if a queued job automatically started
    safeFetchJson('/api/health').then((hr) => {
      if (hr.ok && hr.data && hr.data.active_job && hr.data.active_job !== state.jobId) {
        startJobTracking(hr.data.active_job);
      }
    });
  }

  function startPollingFallback() {
    if (state.poll) return;
    setStreamBadge('poll');
    poll();
    state.poll = setInterval(poll, 1200);
  }

  function startJobTracking(jobId, command) {
    teardownTracking();
    state.jobId = jobId;
    state.cursor = 0;
    state.pollInFlight = false;
    state.pollFailures = 0;
    state.autoInspectedJob = null;
    resetLogView('');
    if (command && $('cmd')) $('cmd').textContent = command;
    $('runBtn').disabled = !($('queueIfBusy') && $('queueIfBusy').checked);
    $('stopBtn').disabled = false;
    $('stopBtn').textContent = 'Stop';
    setStatus('running');
    renderProgress(null, 'running');

    if (typeof globalScope.EventSource === 'function') {
      try {
        const es = new globalScope.EventSource('/api/job/' + encodeURIComponent(jobId) + '/stream?cursor=' + state.cursor);
        state.sse = es;
        setStreamBadge('sse');

        es.addEventListener('log', (ev) => {
          if (jobId !== state.jobId) return;
          try {
            const payload = JSON.parse(ev.data);
            if (payload.lines && payload.lines.length) {
              const nextC = typeof payload.cursor === 'number' ? payload.cursor : (state.cursor + payload.lines.length);
              if (nextC > state.cursor) {
                appendLogChunk(payload.lines);
                state.cursor = nextC;
              }
            }
          } catch (_) {}
        });

        es.addEventListener('progress', (ev) => {
          if (jobId !== state.jobId) return;
          try {
            const payload = JSON.parse(ev.data);
            renderProgress(payload.progress, payload.status || 'running');
          } catch (_) {}
        });

        es.addEventListener('status', (ev) => {
          if (jobId !== state.jobId) return;
          try {
            const payload = JSON.parse(ev.data);
            if (payload.command && $('cmd')) $('cmd').textContent = payload.command;
            if (payload.elapsed != null) $('elapsed').textContent = payload.elapsed + 's elapsed';
            if (payload.log_file) $('logfile').textContent = 'log: ' + payload.log_file;
            setStatus(payload.status, payload.returncode);
          } catch (_) {}
        });

        es.addEventListener('done', (ev) => {
          if (jobId !== state.jobId) return;
          try {
            const payload = JSON.parse(ev.data);
            if (payload.elapsed != null) $('elapsed').textContent = payload.elapsed + 's elapsed';
            if (payload.log_file) $('logfile').textContent = 'log: ' + payload.log_file;
            setStatus(payload.status, payload.returncode);
            renderProgress(payload.progress, payload.status);
            renderArtifacts(payload.artifacts);
            handleJobTerminal(payload);
          } catch (_) {
            startPollingFallback();
          }
        });

        es.onerror = () => {
          if (state.sse === es) {
            try { es.close(); } catch (_) {}
            state.sse = null;
            if (state.jobId === jobId) startPollingFallback();
          }
        };
        return;
      } catch (_) {
        // Fall through to polling
      }
    }
    startPollingFallback();
  }

  async function poll() {
    if (!state.jobId || state.pollInFlight) return;
    const reqJobId = state.jobId;
    const reqCursor = state.cursor;
    state.pollInFlight = true;
    let r;
    try {
      r = await safeFetchJson('/api/job/' + encodeURIComponent(reqJobId) + '?cursor=' + reqCursor);
    } finally {
      state.pollInFlight = false;
    }
    if (reqJobId !== state.jobId) return;
    if (!r.ok) {
      state.pollFailures += 1;
      if (r.status === 404 || state.pollFailures >= 5) {
        teardownTracking();
        $('runBtn').disabled = false;
        $('stopBtn').disabled = true;
        $('stopBtn').textContent = 'Stop';
        setStatus('failed');
        flash('Job polling stopped: ' + r.error, 'err', 'runMsg');
      }
      return;
    }
    state.pollFailures = 0;
    const data = r.data;
    if (data.command && $('cmd')) $('cmd').textContent = data.command;
    if (data.lines && data.lines.length && reqCursor === state.cursor) {
      appendLogChunk(data.lines);
      if (typeof data.cursor === 'number' && data.cursor > state.cursor) state.cursor = data.cursor;
      else state.cursor += data.lines.length;
    }
    $('elapsed').textContent = data.elapsed + 's elapsed';
    $('logfile').textContent = 'log: ' + data.log_file;
    setStatus(data.status, data.returncode);
    renderProgress(data.progress, data.status);
    renderArtifacts(data.artifacts);

    if (data.status !== 'running' && data.status !== 'queued') {
      handleJobTerminal(data);
    }
  }

  if ($('jumpLatestBtn')) {
    $('jumpLatestBtn').addEventListener('click', () => {
      if ($('log')) $('log').scrollTop = $('log').scrollHeight;
      ACDSOFeedback.pulse($('jumpLatestBtn'), 'ok', 'At latest', 1000);
      ACDSOFeedback.toast('Scrolled to latest live output.', 'info', { durationMs: 1800, triggerEl: $('jumpLatestBtn') });
    });
  }
  if ($('clearLogBtn')) {
    $('clearLogBtn').addEventListener('click', () => {
      resetLogView('');
      ACDSOFeedback.pulse($('clearLogBtn'), 'ok', 'Cleared', 1000);
      ACDSOFeedback.toast('Log view cleared (saved on-disk log untouched).', 'info', { durationMs: 2200, triggerEl: $('clearLogBtn') });
    });
  }
  if ($('queueIfBusy')) {
    $('queueIfBusy').addEventListener('change', () => {
      if (state.sse || state.poll) {
        $('runBtn').disabled = !$('queueIfBusy').checked;
      }
    });
  }

  if ($('runBtn')) {
    $('runBtn').addEventListener('click', async () => {
      flash('', 'err', 'runMsg');
      const payload = collectPayload();
      const errMsg = validateRunPreflight(payload);
      if (errMsg) { flash(errMsg, 'err', 'runMsg'); return; }
      $('runBtn').disabled = true;
      $('runBtn').textContent = 'Starting…';
      const r = await safeFetchJson('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      $('runBtn').textContent = 'Run pipeline';
      if (!r.ok) {
        $('runBtn').disabled = false;
        flash(r.error || 'Could not start the run', 'err', 'runMsg');
        if (r.data && r.data.column_issues) renderColumnCheck(r.data.column_issues);
        return;
      }
      if (r.status === 202 || (r.data && r.data.status === 'queued')) {
        $('runBtn').disabled = !($('queueIfBusy') && $('queueIfBusy').checked);
        flash('Enqueued job #' + r.data.queue_position + ' (' + r.data.job_id + '). Will run automatically.', 'ok', 'runMsg');
        loadQueue();
        return;
      }
      startJobTracking(r.data.job_id, r.data.command);
      loadQueue();
    });
  }

  if ($('stopBtn')) {
    $('stopBtn').addEventListener('click', async () => {
      if (!state.jobId) return;
      $('stopBtn').disabled = true;
      $('stopBtn').textContent = 'Stopping…';
      const r = await safeFetchJson('/api/job/' + encodeURIComponent(state.jobId) + '/stop', { method: 'POST' });
      if (!r.ok) {
        flash('Stop failed: ' + r.error, 'err', 'runMsg');
        $('stopBtn').disabled = false;
        $('stopBtn').textContent = 'Stop';
        return;
      }
      poll();
    });
  }

  function setStatus(status, code) {
    const el = $('status');
    if (!el) return;
    el.style.display = 'inline';
    el.className = 'status ' + status;
    el.textContent = status + (code != null && status !== 'running' && status !== 'queued' ? ' (exit ' + code + ')' : '');
  }

  /* ── artifacts & 5-tab results inspector with visual analytics ─────── */
  const INSPECTABLE_KINDS = new Set(['json', 'csv']);
  const VIEWABLE_KINDS = new Set(['html', 'json', 'csv', 'txt', 'md', 'png', 'svg']);
  const PRINTABLE_KINDS = new Set(['html', 'htm', 'json', 'csv', 'txt', 'md', 'markdown', 'png', 'jpg', 'jpeg', 'svg']);

  function openPrintableUrl(url, triggerEl, label) {
    if (!url) return;
    if (typeof globalScope.open === 'function') {
      globalScope.open(url, '_blank', 'noopener');
    }
    if (triggerEl) ACDSOFeedback.pulse(triggerEl, 'ok', 'Opened', 1100);
    ACDSOFeedback.toast('Opened printable report: ' + (label || 'Print Preview'), 'ok', { triggerEl });
  }

  function renderArtifacts(items) {
    const box = $('artifacts');
    if (!box) return;
    if (!items || !items.length) { box.textContent = 'None yet.'; return; }
    box.innerHTML = '<div class="scroll-x"><table><thead><tr><th>file</th><th>size</th><th></th></tr></thead><tbody>' +
      items.map((a) => {
        const q = encodeURIComponent(a.path);
        const inspect = INSPECTABLE_KINDS.has(a.kind)
          ? '<button type="button" class="sm inspect-btn" data-path="' + esc(a.path) + '">Inspect</button> '
          : '';
        const printLink = PRINTABLE_KINDS.has(a.kind)
          ? '<a class="print-link" href="/api/print/artifact?path=' + q + '&autoprint=1" target="_blank" rel="noopener">print</a> ' : '';
        const view = VIEWABLE_KINDS.has(a.kind)
          ? '<a href="/api/artifact?path=' + q + '&inline=1" target="_blank">view</a> ' : '';
        return '<tr><td>' + esc(a.path) + '</td><td>' + fmtSize(a.size) + '</td>' +
               '<td>' + inspect + printLink + view + '<a href="/api/artifact?path=' + q + '">download</a></td></tr>';
      }).join('') + '</tbody></table></div>';
    box.querySelectorAll('.inspect-btn').forEach((b) => {
      b.addEventListener('click', () => inspectReport(b.dataset.path));
    });
  }

  async function inspectReport(path) {
    if (!path) return;
    flash('', 'err', 'inspectorMsg');
    $('inspectorFile').textContent = path;
    $('inspectorBody').innerHTML = 'Loading report summary…';
    const r = await safeFetchJson('/api/report-summary?path=' + encodeURIComponent(path) + '&limit=50');
    if (!r.ok) {
      flash('Could not inspect report: ' + r.error, 'err', 'inspectorMsg');
      $('inspectorBody').textContent = 'Unable to inspect "' + path + '".';
      return;
    }
    state.inspectorData = r.data;
    state.inspectorPath = path;
    if (r.data.kind === 'csv') state.inspectorTab = 'predictions';
    else if (r.data.kind === 'audit') state.inspectorTab = 'models';
    else state.inspectorTab = 'overview';
    renderInspector();
    persistWorkbenchSession();
  }

  function setInspectorTab(tab) {
    state.inspectorTab = tab;
    document.querySelectorAll('#reportInspector .tab-btn').forEach((btn) => {
      btn.setAttribute('aria-selected', btn.dataset.tab === tab ? 'true' : 'false');
    });
    renderInspector();
    persistWorkbenchSession();
  }

  document.querySelectorAll('#reportInspector .tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => setInspectorTab(btn.dataset.tab));
  });

  function wireParetoInteractions(body, cands, paretoNames, selName) {
    body.querySelectorAll('.axis-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.paretoAxis = btn.dataset.axis;
        renderInspector();
      });
    });
    const readout = $('paretoReadout');
    if (readout && Charts.formatParetoReadout) {
      body.querySelectorAll('.pareto-point').forEach((pt) => {
        const update = () => {
          const idx = Number(pt.dataset.pidx);
          const c = cands[idx];
          if (!c) return;
          const name = c.model_name || c.name || '';
          readout.innerHTML = Charts.formatParetoReadout(c, name, paretoNames.has(name), name === selName);
        };
        pt.addEventListener('mouseenter', update);
        pt.addEventListener('focus', update);
        pt.addEventListener('click', update);
      });
    }
  }

  function renderInspector() {
    document.querySelectorAll('#reportInspector .tab-btn').forEach((btn) => {
      btn.setAttribute('aria-selected', btn.dataset.tab === state.inspectorTab ? 'true' : 'false');
    });
    const d = state.inspectorData;
    const body = $('inspectorBody');
    if (!body) return;
    if (!d) {
      body.innerHTML = 'Select <strong>Inspect</strong> on any JSON or CSV report below.';
      return;
    }
    const tab = state.inspectorTab;
    const statusEl = $('tableSortStatus');

    if (d.kind === 'csv') {
      if (tab !== 'predictions') {
        body.innerHTML = '<div class="hint">CSV reports show row previews under the <strong>Predictions Preview</strong> tab.</div>';
        return;
      }
      const cols = d.columns || [];
      const rows = d.rows || [];
      const head = '<thead><tr>' + cols.map((c) => '<th scope="col">' + esc(c) + '</th>').join('') + '</tr></thead>';
      const trs = '<tbody>' + rows.map((r) =>
        '<tr>' + cols.map((c) => {
          const hl = /_predicted$|_probability$|^type$/i.test(c) ? ' style="background:rgba(91,157,255,.12); font-weight:600"' : '';
          return '<td' + hl + '>' + esc(r[c] == null ? '' : r[c]) + '</td>';
        }).join('') + '</tr>'
      ).join('') + '</tbody>';
      const totalRowsNum = d.total_rows != null && String(d.total_rows).trim() !== '' && typeof d.total_rows !== 'boolean'
        ? Number(d.total_rows)
        : 0;
      const totalRowsStr = Number.isFinite(totalRowsNum) ? totalRowsNum.toLocaleString() : 'n/a';
      body.innerHTML =
        '<div class="row" style="justify-content:space-between; margin-bottom:8px; gap:8px; flex-wrap:wrap">' +
          '<span class="hint" style="margin:0">Showing ' + rows.length + ' of ' + totalRowsStr + ' rows</span>' +
          '<div class="row" style="gap:6px">' +
            '<a class="btn primary sm" href="/api/print/artifact?path=' + encodeURIComponent(d.path) + '&autoprint=1" target="_blank" rel="noopener">Print Table</a>' +
            '<a class="btn sm" href="/api/artifact?path=' + encodeURIComponent(d.path) + '">Download full CSV</a>' +
          '</div>' +
        '</div>' +
        '<div class="scroll-x" tabindex="0" role="region" aria-label="CSV predictions preview" style="max-height:320px; overflow-y:auto"><table>' + head + trs + '</table></div>';
      return;
    }

    if (d.kind === 'physics' && tab === 'overview') {
      const phys = d.physics || {};
      const inv = phys.inventory || {};
      const p1a = (phys.root_opendata_audit && phys.root_opendata_audit.playlist1a_event_analysis) || {};
      const cf = p1a.cutflow || {};
      const wr = p1a.w_exp_regions || {};
      const chans = phys.channels_analysis || {};
      const w24 = (phys.wiener_svd_benchmark && phys.wiener_svd_benchmark.grid_24cell_wiener_svd_benchmark) || {};
      const gates = (phys.gate_runner && phys.gate_runner.audit) || {};
      const lean = phys.lean_formal_audit || null;
      const sfr = phys.single_file_results || {};
      const figs = phys.figures && typeof phys.figures === 'object' ? Object.entries(phys.figures) : [];
      const htmlPath = phys.html_report_path || (d.meta && d.meta.html_report_path) || '';
      const mdPath = phys.markdown_report_path || '';

      const kpiCards = [
        ['Physics Mode', phys.physics_mode || 'physics'],
        ['Unfolding', phys.unfolding || 'wiener_svd'],
        inv.total_files != null ? ['Files Analyzed', Number(inv.total_files).toLocaleString()] : null,
        cf.after_muon_pz_1p5_to_60gev != null ? ['Inclusive Events', Number(cf.after_muon_pz_1p5_to_60gev).toLocaleString()] : null,
        chans.published_covariance_audits ? ['Covariance Audits', String(chans.published_covariance_audits.length)] : null,
        w24.wiener_effective_dof != null ? ['Wiener-SVD Eff. DOF', fmtNum(w24.wiener_effective_dof, 2) + ' / 24'] : null,
        gates.blinded !== undefined ? ['Blinding Gate', gates.blinded ? 'BLINDED (Fail-Closed)' : 'UNBLINDED'] : null,
        lean ? ['Lean 4 Audit', lean.passed ? 'PASS (' + (lean.physics_theorems ? lean.physics_theorems.length : 0) + ' thms)' : 'ADVISORY'] : null,
        sfr.uncertainty && sfr.uncertainty.reduced_chi2 != null ? ['Reduced chi2', fmtNum(sfr.uncertainty.reduced_chi2, 3)] : null,
        sfr.symbolic && sfr.symbolic.best_equation ? ['Equation', sfr.symbolic.best_equation] : null,
      ].filter(Boolean).map(([lbl, val]) =>
        '<div class="kpi-card"><div class="k-label">' + esc(lbl) + '</div><div class="k-val">' + esc(val) + '</div></div>'
      ).join('');

      const reportLinks =
        '<div class="row" style="gap:8px; margin:10px 0; flex-wrap:wrap">' +
          '<a class="btn primary sm" href="/api/print/artifact?path=' + encodeURIComponent(d.path) + '&autoprint=1" target="_blank" rel="noopener">Print Physics Report</a>' +
          (htmlPath ? '<a class="btn sm" href="/api/print/artifact?path=' + encodeURIComponent(htmlPath) + '&autoprint=1" target="_blank" rel="noopener">Print Full HTML</a>' : '') +
          (htmlPath ? '<a class="btn sm" href="/api/artifact?path=' + encodeURIComponent(htmlPath) + '&inline=1" target="_blank">Open Full HTML Report</a>' : '') +
          (mdPath ? '<a class="btn sm" href="/api/artifact?path=' + encodeURIComponent(mdPath) + '&inline=1" target="_blank">View Markdown Report</a>' : '') +
          '<a class="btn sm" href="/api/artifact?path=' + encodeURIComponent(d.path) + '">Download JSON</a>' +
        '</div>';

      const figHtml = figs.length
        ? '<div class="physics-fig-grid">' + figs.map(([k, relP]) =>
            '<figure class="physics-fig-card"><figcaption>' + esc(k) + '</figcaption>' +
            '<a href="/api/artifact?path=' + encodeURIComponent(relP) + '&inline=1" target="_blank">' +
            '<img src="/api/artifact?path=' + encodeURIComponent(relP) + '&inline=1" alt="' + esc(k) + '" loading="lazy"></a></figure>'
          ).join('') + '</div>'
        : '';

      const cutRows = cf.total_events
        ? '<div class="scroll-x" style="margin-top:10px"><table><thead><tr><th>MINERvA-101 Selection Cut</th><th>Passing Events</th><th>Retention</th></tr></thead><tbody>' +
          [
            ['Total AnaTuple events', cf.total_events],
            ['Fiducial Z (5980..8422 mm)', cf.after_fiducial_z],
            ['Hexagonal Apothem (<= 850 mm)', cf.after_hex_apothem],
            ['MINOS Track Match', cf.after_minos_match],
            ['Negative Muon Charge', cf.after_negative_charge_numu],
            ['Dead Time (<= 1)', cf.after_deadtime_le_1],
            ['Muon Angle (< 20 deg)', cf.after_muon_theta_lt_20deg],
            ['Muon p_z (1.5..60 GeV/c)', cf.after_muon_pz_1p5_to_60gev],
          ].map(([lbl, cnt]) => {
            const pct = cf.total_events > 0 ? ((Number(cnt || 0) / cf.total_events) * 100).toFixed(2) + '%' : 'n/a';
            return '<tr><td>' + esc(lbl) + '</td><td><strong>' + Number(cnt || 0).toLocaleString() + '</strong></td><td>' + pct + '</td></tr>';
          }).join('') + '</tbody></table></div>'
        : '';

      const wHtml = wr.n_valid_w_events
        ? '<div class="msg ok" style="display:block; margin-top:10px">' +
          '<strong>Higher-Order Resonance Regime (1.4 &le; W &lt; 1.8 GeV):</strong> ' +
          Number(wr.higher_res_region_1p4_to_1p8_gev || 0).toLocaleString() + ' events (' +
          ((Number(wr.frac_higher_res_1p4_to_1p8 || 0)) * 100).toFixed(1) + '%) &middot; ' +
          'Delta(1232) W &lt; 1.4 GeV: ' + Number(wr.delta_region_lt_1p4_gev || 0).toLocaleString() + ' &middot; ' +
          'SIS/DIS W &ge; 1.8 GeV: ' + Number(wr.sis_dis_region_ge_1p8_gev || 0).toLocaleString() +
          '</div>'
        : '';

      const gateMsg = phys.gate_runner && phys.gate_runner.blinding_enforcement_check
        ? '<div class="hint" style="margin-top:8px"><strong>Gate Runner:</strong> ' + esc(phys.gate_runner.blinding_enforcement_check) + '</div>'
        : '';

      const singleHtml = Object.keys(sfr).length && Charts.renderTaskSummaryBlocksHtml
        ? Charts.renderTaskSummaryBlocksHtml({ metrics: sfr.uncertainty || sfr.symbolic || sfr.unfolding || sfr.pinn || sfr.dimensional_contract })
        : '';

      body.innerHTML = '<div class="kpi-grid">' + kpiCards + '</div>' + reportLinks + figHtml + wHtml + cutRows + singleHtml + gateMsg;
      return;
    }

    if (tab === 'overview') {
      const sel = d.selected_model || {};
      const metrics = sel.metrics || {};
      const topMetrics = d.metrics && typeof d.metrics === 'object' ? d.metrics : {};
      const tp = d.test_performance || {};
      const sum = d.summary || {};
      const ds = d.dataset_info || {};
      const phases = d.phases || [];
      const taskLabel = d.task || (d.meta && d.meta.task) || '';
      const primaryScore = (() => {
        if (metrics.metric != null) return metrics.metric;
        if (sel.metric != null) return sel.metric;
        for (const k of ['metric', 'silhouette_score', 'f1_micro', 'ndcg_at_k', 'c_index', 'rmse', 'accuracy', 'r2', 'f1', 'roc_auc', 'n_anomalies']) {
          if (Number.isFinite(toFiniteNum(topMetrics[k]))) {
            return topMetrics[k];
          }
        }
        return null;
      })();
      const targetReports = d.target_reports && typeof d.target_reports === 'object' ? d.target_reports : null;
      const mtRows = targetReports
        ? Object.entries(targetReports).map(([tname, tr]) => {
            const ts = (tr && tr.selected_model) || {};
            const tm = ts.metrics || {};
            const sc = tm.metric != null ? tm.metric : ts.metric;
            const tt = tm.train_time_s != null ? tm.train_time_s : ts.train_time_s;
            return '<tr><td><strong>' + esc(tname) + '</strong></td><td>' +
              esc(ts.name || ts.model_name || 'None') + '</td><td>' +
              fmtNum(sc, 4) + '</td><td>' +
              (Number.isFinite(toFiniteNum(tt)) ? fmtNum(tt, 2) + 's' : 'n/a') +
              '</td></tr>';
          }).join('')
        : '';
      const dsRowsNum = toFiniteNum(ds.rows);
      const taskBlocksHtml = Charts.renderTaskSummaryBlocksHtml ? Charts.renderTaskSummaryBlocksHtml(d) : '';
      body.innerHTML =
        '<div class="kpi-grid">' +
          (taskLabel ? '<div class="kpi-card"><div class="k-label">Task</div><div class="k-val">' + esc(taskLabel) + '</div></div>' : '') +
          '<div class="kpi-card"><div class="k-label">Selected Model</div><div class="k-val">' + esc(sel.name || sel.model_name || 'None') + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Primary Score</div><div class="k-val">' + fmtNum(primaryScore, 4) + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Train Time</div><div class="k-val">' + (Number.isFinite(toFiniteNum(metrics.train_time_s)) ? fmtNum(metrics.train_time_s, 2) + 's' : (Number.isFinite(toFiniteNum(sum.total_time)) ? fmtNum(sum.total_time, 1) + 's' : 'n/a')) + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Peak Memory</div><div class="k-val">' + (Number.isFinite(toFiniteNum(metrics.peak_mem_mb)) ? fmtNum(metrics.peak_mem_mb, 1) + ' MB' : 'n/a') + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Dataset</div><div class="k-val">' + (Number.isFinite(dsRowsNum) ? dsRowsNum.toLocaleString() + ' x ' + esc(ds.columns || '?') : 'n/a') + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Phases OK</div><div class="k-val">' + (sum.successful != null ? esc(sum.successful + '/' + sum.total_phases) : (phases.length || 'n/a')) + '</div></div>' +
        '</div>' +
        taskBlocksHtml +
        (mtRows
          ? '<div class="scroll-x" style="max-height:220px; overflow-y:auto; margin-bottom:8px; margin-top:10px"><table><thead><tr><th>Target</th><th>Selected Model</th><th>CV Score</th><th>Train (s)</th></tr></thead><tbody>' +
            mtRows + '</tbody></table></div>'
          : '') +
        (Object.keys(tp).length
          ? '<div class="row" style="gap:8px; margin:8px 0">' +
            '<span class="hint" style="margin:0"><strong>Test performance:</strong></span>' +
            Object.entries(tp).map(([k, v]) => {
              const valStr = typeof v === 'number' && Number.isFinite(v) ? v.toFixed(4) : String(v);
              return '<span class="pill">' + esc(k.toUpperCase()) + ': <strong>' + esc(valStr) + '</strong></span>';
            }).join('') + '</div>'
          : '') +
        (phases.length
          ? '<div class="scroll-x" tabindex="0" role="region" aria-label="Pipeline phases" style="max-height:220px; overflow-y:auto; margin-top:10px"><table><thead><tr><th>Phase</th><th>Status</th><th>Time (s)</th></tr></thead><tbody>' +
            phases.map((p) => '<tr><td>' + esc(p.name || '') + '</td><td>' + esc(p.status || '') + '</td><td>' + (Number.isFinite(toFiniteNum(p.time)) ? fmtNum(p.time, 2) : '') + '</td></tr>').join('') +
            '</tbody></table></div>'
          : '');
    } else if (tab === 'models') {
      const rawCands = (d.candidates_evaluated && d.candidates_evaluated.length)
        ? d.candidates_evaluated
        : ((d.audit_trail && d.audit_trail.candidates) || []);
      const cands = rawCands.map((c) => {
        if (!c || typeof c !== 'object') return c;
        const mScore = c.metric != null ? c.metric
          : (c.silhouette_score != null ? c.silhouette_score
          : (c.cv_ndcg_at_k != null ? c.cv_ndcg_at_k
          : (c.cv_c_index != null ? c.cv_c_index
          : (c.f1_micro != null ? c.f1_micro
          : (c.score != null ? c.score : c.rmse)))));
        const mName = c.model_name || c.name || c.algorithm || c.strategy || c.method || '';
        return Object.assign({}, c, { name: mName, metric: mScore });
      });
      const paretoNames = new Set((d.pareto_front || []).map((p) => (typeof p === 'string' ? p : (p.model_name || p.name || ''))));
      const selName = (d.selected_model && (d.selected_model.name || d.selected_model.model_name)) || '';
      if (!cands.length) {
        body.innerHTML = '<div class="hint">No candidate model evaluation table in this report.</div>';
        return;
      }
      const paretoPlot = Charts.renderParetoPlotHtml
        ? Charts.renderParetoPlotHtml(cands, d.pareto_front || [], selName, state.paretoAxis)
        : '';
      body.innerHTML = paretoPlot +
        '<div class="scroll-x" tabindex="0" role="region" aria-label="Candidate models leaderboard" style="max-height:300px; overflow-y:auto">' +
        '<table id="modelsLeaderboard">' +
        '<thead><tr>' +
          '<th scope="col" data-type="text"><button type="button" class="sort-btn">Model<span class="sort-icon" aria-hidden="true"></span></button></th>' +
          '<th scope="col" data-type="number"><button type="button" class="sort-btn">Score<span class="sort-icon" aria-hidden="true"></span></button></th>' +
          '<th scope="col" data-type="number"><button type="button" class="sort-btn">Train (s)<span class="sort-icon" aria-hidden="true"></span></button></th>' +
          '<th scope="col" data-type="number"><button type="button" class="sort-btn">Mem (MB)<span class="sort-icon" aria-hidden="true"></span></button></th>' +
          '<th scope="col" data-type="number"><button type="button" class="sort-btn">Risk<span class="sort-icon" aria-hidden="true"></span></button></th>' +
          '<th scope="col">Flags</th>' +
        '</tr></thead><tbody>' +
        cands.map((c) => {
          const name = c.model_name || c.name || '';
          const badges = [
            name === selName ? '<span class="badge badge-cat">selected</span>' : '',
            paretoNames.has(name) ? '<span class="badge badge-num">pareto</span>' : '',
          ].filter(Boolean).join(' ');
          return '<tr><td data-value="' + esc(name) + '"><strong>' + esc(name) + '</strong></td>' +
            '<td data-value="' + esc(c.metric == null ? '' : c.metric) + '">' + fmtNum(c.metric, 4) + '</td>' +
            '<td data-value="' + esc(c.train_time_s == null ? '' : c.train_time_s) + '">' + fmtNum(c.train_time_s, 2) + '</td>' +
            '<td data-value="' + esc(c.peak_mem_mb == null ? '' : c.peak_mem_mb) + '">' + fmtNum(c.peak_mem_mb, 1) + '</td>' +
            '<td data-value="' + esc(c.risk_penalty == null ? '' : c.risk_penalty) + '">' + fmtNum(c.risk_penalty, 3) + '</td>' +
            '<td>' + badges + '</td></tr>';
        }).join('') + '</tbody></table></div>';
      wireParetoInteractions(body, cands, paretoNames, selName);
      if (Charts.enhanceSortableTable) Charts.enhanceSortableTable($('modelsLeaderboard'), statusEl);
    } else if (tab === 'risk') {
      const rr = d.risk_report || {};
      if (!Object.keys(rr).length) {
        body.innerHTML = '<div class="hint">No risk_report section in this report.</div>';
        return;
      }
      const notes = rr.notes || [];
      const missNum = toFiniteNum(rr.missing_ratio);
      const missPct = Number.isFinite(missNum) ? (missNum * 100).toFixed(1) + '%' : 'n/a';
      body.innerHTML =
        '<div class="kpi-grid">' +
          '<div class="kpi-card"><div class="k-label">Task</div><div class="k-val">' + esc(rr.task || 'n/a') + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Missing Ratio</div><div class="k-val">' + missPct + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Max VIF</div><div class="k-val">' + fmtNum(rr.vif_max, 2) + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Leakage Score</div><div class="k-val">' + fmtNum(rr.leakage_proxy_score_max, 3) + '</div></div>' +
        '</div>' +
        (notes.length
          ? '<ul style="margin:6px 0 0 18px">' + notes.map((n) => '<li>' + esc(n) + '</li>').join('') + '</ul>'
          : '<div class="hint">No risk warnings recorded.</div>');
    } else if (tab === 'eda') {
      const eda = d.eda_report || {};
      const htmlPath = d.meta && typeof d.meta.html_report_path === 'string' ? d.meta.html_report_path.split(/[\\/]/).pop() : '';
      const edaRowsNum = toFiniteNum(eda.n_rows);
      const fiChart = Charts.renderFeatureImportanceHtml ? Charts.renderFeatureImportanceHtml(d.feature_importance) : '';
      body.innerHTML =
        '<div class="kpi-grid">' +
          '<div class="kpi-card"><div class="k-label">Quality Score</div><div class="k-val">' + (Number.isFinite(toFiniteNum(eda.quality_score)) ? fmtNum(eda.quality_score, 1) + '/100' : 'n/a') + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Rows</div><div class="k-val">' + (Number.isFinite(edaRowsNum) ? edaRowsNum.toLocaleString() : 'n/a') + '</div></div>' +
          '<div class="kpi-card"><div class="k-label">Columns</div><div class="k-val">' + (eda.n_cols != null ? esc(eda.n_cols) : 'n/a') + '</div></div>' +
        '</div>' +
        fiChart +
        (htmlPath ? '<a class="btn sm" href="/api/artifact?path=' + encodeURIComponent(htmlPath) + '&inline=1" target="_blank">Open full HTML report</a>' : '');
    } else if (tab === 'predictions') {
      const pred = d.predictions;
      var predTask = d.task || (d.meta && d.meta.task) || (d.risk_report && d.risk_report.task) || '';
      if (!pred) {
        body.innerHTML = '<div class="hint">Inspect a <code class="inline">predictions_*.csv</code> or <code class="inline">forecast_*.csv</code> file in Report History to preview predicted rows.</div>';
      } else if (typeof pred === 'object' && !Array.isArray(pred)) {
        const stats = pred.statistics && typeof pred.statistics === 'object' ? pred.statistics : {};
        const samples = Array.isArray(pred.sample_values) ? pred.sample_values : [];
        const totalPredNum = pred.total_predictions != null && String(pred.total_predictions).trim() !== '' && typeof pred.total_predictions !== 'boolean'
          ? Number(pred.total_predictions)
          : NaN;
        const kpis = [
          pred.total_predictions != null
            ? '<div class="kpi-card"><div class="k-label">Predictions</div><div class="k-val">' + (Number.isFinite(totalPredNum) ? totalPredNum.toLocaleString() : 'n/a') + '</div></div>'
            : '',
          stats.mean != null ? '<div class="kpi-card"><div class="k-label">Mean</div><div class="k-val">' + fmtNum(stats.mean, 4) + '</div></div>' : '',
          stats.std != null ? '<div class="kpi-card"><div class="k-label">Std Dev</div><div class="k-val">' + fmtNum(stats.std, 4) + '</div></div>' : '',
          stats.min != null && stats.max != null
            ? '<div class="kpi-card"><div class="k-label">Range</div><div class="k-val">' + fmtNum(stats.min, 3) + ' – ' + fmtNum(stats.max, 3) + '</div></div>'
            : '',
        ].filter(Boolean).join('');
        let diagChart = Charts.renderPredictionDiagnosticsHtml ? Charts.renderPredictionDiagnosticsHtml(pred, predTask) : '';
        if (!diagChart && stats.distribution && Charts.renderDistributionHtml) {
          diagChart = Charts.renderDistributionHtml(stats.distribution, predTask);
        }
        const sampleCols = samples.length && typeof samples[0] === 'object' ? Object.keys(samples[0]) : [];
        const sampleTable = sampleCols.length
          ? '<div class="scroll-x" tabindex="0" role="region" aria-label="Sample predictions" style="max-height:240px; overflow-y:auto"><table><thead><tr>' +
            sampleCols.map((c) => '<th scope="col">' + esc(c) + '</th>').join('') + '</tr></thead><tbody>' +
            samples.map((row) => '<tr>' + sampleCols.map((c) => {
              const v = row[c];
              const fmt = typeof v === 'number' && Number.isFinite(v) && c !== 'row' ? v.toFixed(4) : (v == null ? '' : String(v));
              return '<td>' + esc(fmt) + '</td>';
            }).join('') + '</tr>').join('') + '</tbody></table></div>'
          : '<div class="hint">' + esc(JSON.stringify(pred, null, 2)) + '</div>';
        body.innerHTML = (kpis ? '<div class="kpi-grid">' + kpis + '</div>' : '') + diagChart + sampleTable;
      } else {
        body.innerHTML = '<div class="hint">' + esc(JSON.stringify(pred, null, 2)) + '</div>';
      }
    }
  }

  /* ── report history + side-by-side comparison ──────────────────────── */
  let reportCache = [];

  function fmtDuration(seconds) {
    if (!seconds || seconds < 1) return '<1s';
    const m = Math.floor(seconds / 60), s = Math.round(seconds % 60);
    return m ? m + 'm ' + s + 's' : s + 's';
  }

  function updateCompareButton() {
    const btn = $('compareRunsBtn');
    if (!btn) return;
    const count = state.selectedCompare.size;
    btn.textContent = 'Compare selected (' + count + ')';
    btn.disabled = count < 2 || count > 4;
  }

  function reportRow(a) {
    const q = encodeURIComponent(a.path);
    const isJson = a.kind === 'json';
    const cmpBox = isJson
      ? '<input type="checkbox" class="cmp-check" data-path="' + esc(a.path) + '"' +
        (state.selectedCompare.has(a.path) ? ' checked' : '') + ' aria-label="Select ' + esc(a.path) + ' for comparison">'
      : '';
    const inspect = INSPECTABLE_KINDS.has(a.kind)
      ? '<button type="button" class="sm inspect-btn" data-path="' + esc(a.path) + '">Inspect</button> '
      : '';
    const printLink = PRINTABLE_KINDS.has(a.kind)
      ? '<a class="print-link" href="/api/print/artifact?path=' + q + '&autoprint=1" target="_blank" rel="noopener">print</a> ' : '';
    const view = VIEWABLE_KINDS.has(a.kind)
      ? '<a href="/api/artifact?path=' + q + '&inline=1" target="_blank">view</a> ' : '';
    const when = new Date(a.modified * 1000).toLocaleString();
    const start = new Date(a.run_start * 1000).toLocaleTimeString();
    const end = new Date(a.run_end * 1000).toLocaleTimeString();
    const runtime = '<span title="' + esc(start + ' -> ' + end) + '">' + fmtDuration(a.run_seconds) + '</span>';
    return '<tr><td>' + cmpBox + '</td>' +
           '<td data-value="' + esc(a.path) + '">' + esc(a.path) + '</td>' +
           '<td data-value="' + esc(a.modified) + '" class="hint" style="margin:0">' + when + '</td>' +
           '<td data-value="' + esc(a.run_seconds || 0) + '">' + runtime + '</td>' +
           '<td data-value="' + esc(a.size || 0) + '">' + fmtSize(a.size) + '</td>' +
           '<td>' + inspect + printLink + view + '<a href="/api/artifact?path=' + q + '">download</a> ' +
           '<a href="#" class="report-delete link-danger" data-path="' + esc(a.path) + '">delete</a></td></tr>';
  }

  function renderReportHistory() {
    const box = $('reportHistory');
    if (!box) return;
    const term = ($('reportFilter').value || '').trim().toLowerCase();
    const items = term ? reportCache.filter((a) => a.path.toLowerCase().includes(term)) : reportCache;
    if (!items.length) { box.textContent = term ? 'No files match "' + term + '".' : 'No reports yet.'; return; }
    box.innerHTML = '<div class="scroll-x" tabindex="0" role="region" aria-label="Report history" style="max-height:360px; overflow-y:auto">' +
      '<table id="reportHistoryTable"><thead><tr>' +
        '<th scope="col" title="Compare 2-4 JSON runs">Cmp</th>' +
        '<th scope="col" data-type="text"><button type="button" class="sort-btn">file<span class="sort-icon" aria-hidden="true"></span></button></th>' +
        '<th scope="col" data-type="number"><button type="button" class="sort-btn">modified<span class="sort-icon" aria-hidden="true"></span></button></th>' +
        '<th scope="col" data-type="number"><button type="button" class="sort-btn">runtime<span class="sort-icon" aria-hidden="true"></span></button></th>' +
        '<th scope="col" data-type="number"><button type="button" class="sort-btn">size<span class="sort-icon" aria-hidden="true"></span></button></th>' +
        '<th scope="col"></th>' +
      '</tr></thead><tbody>' +
      items.map(reportRow).join('') + '</tbody></table></div>';
    box.querySelectorAll('.inspect-btn').forEach((b) => {
      b.addEventListener('click', () => inspectReport(b.dataset.path));
    });
    box.querySelectorAll('.report-delete').forEach((el) => {
      el.addEventListener('click', (e) => { e.preventDefault(); deleteReport(el.dataset.path); });
    });
    box.querySelectorAll('.cmp-check').forEach((cb) => {
      cb.addEventListener('change', () => {
        if (cb.checked) {
          if (state.selectedCompare.size >= 4) {
            cb.checked = false;
            flash('Compare supports up to 4 JSON reports at once.', 'warn', 'reportMsg');
            return;
          }
          state.selectedCompare.add(cb.dataset.path);
        } else {
          state.selectedCompare.delete(cb.dataset.path);
        }
        updateCompareButton();
      });
    });
    if (Charts.enhanceSortableTable) Charts.enhanceSortableTable($('reportHistoryTable'), $('tableSortStatus'));
    updateCompareButton();
  }

  async function runCompareReports() {
    const paths = Array.from(state.selectedCompare);
    if (paths.length < 2) return;
    const card = $('compareCard');
    const out = $('compareBody');
    if (card) card.style.display = 'block';
    if (out) out.innerHTML = 'Comparing selected runs…';
    const r = await safeFetchJson('/api/compare-reports', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paths }),
    });
    if (!r.ok) {
      flash(r.error || 'Could not compare reports', 'err', 'reportMsg');
      if (out) out.textContent = r.error || 'Comparison failed.';
      return;
    }
    if (out && Charts.renderRunComparisonHtml) {
      out.innerHTML = Charts.renderRunComparisonHtml(r.data);
    }
  }

  if ($('compareRunsBtn')) $('compareRunsBtn').addEventListener('click', runCompareReports);
  if ($('printCompareBtn')) {
    $('printCompareBtn').addEventListener('click', () => {
      const paths = Array.from(state.selectedCompare);
      if (paths.length < 2) {
        ACDSOFeedback.pulse($('printCompareBtn'), 'err', 'Select 2-4', 1200);
        flash('Select 2 to 4 JSON reports first to print a comparison.', 'warn', 'reportMsg');
        return;
      }
      const qs = paths.map((p) => 'path=' + encodeURIComponent(p)).join('&') + '&autoprint=1';
      openPrintableUrl('/api/print/comparison?' + qs, $('printCompareBtn'), 'Experiment Run Comparison');
    });
  }
  if ($('printInspectorBtn')) {
    $('printInspectorBtn').addEventListener('click', () => {
      if (state.inspectorPath) {
        openPrintableUrl(
          '/api/print/artifact?path=' + encodeURIComponent(state.inspectorPath) + '&autoprint=1',
          $('printInspectorBtn'),
          state.inspectorPath
        );
        return;
      }
      ACDSOFeedback.pulse($('printInspectorBtn'), 'err', 'Inspect a report', 1300);
      flash('Click Inspect on any Physics, Exoplanet, or AutoML report in Report History first, or click its print link directly.', 'warn', 'inspectorMsg');
    });
  }
  document.querySelectorAll('.report-quick-filter').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.report-quick-filter').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      if ($('reportFilter')) $('reportFilter').value = btn.dataset.q || '';
      renderReportHistory();
      ACDSOFeedback.pulse(btn, 'ok', null, 800);
    });
  });
  if ($('closeCompareBtn')) {
    $('closeCompareBtn').addEventListener('click', () => {
      if ($('compareCard')) $('compareCard').style.display = 'none';
    });
  }

  async function loadReportHistory() {
    flash('', 'err', 'reportMsg');
    const r = await safeFetchJson('/api/reports?limit=500');
    if (!r.ok) {
      flash('Could not load report history: ' + r.error, 'err', 'reportMsg');
      if ($('reportHistory')) $('reportHistory').textContent = 'Could not load report history.';
      return;
    }
    reportCache = (r.data && r.data.reports) || [];
    const existingPaths = new Set(reportCache.map((x) => x.path));
    for (const p of Array.from(state.selectedCompare)) {
      if (!existingPaths.has(p)) state.selectedCompare.delete(p);
    }
    renderReportHistory();
    if (r.data && r.data.total > r.data.shown) {
      $('reportHistory').insertAdjacentHTML(
        'beforeend',
        '<div class="hint" style="margin-top:8px">Showing ' + r.data.shown + ' of ' + r.data.total +
        ' files &mdash; narrow with the filter box to find older ones.</div>'
      );
    }
  }

  async function deleteReport(path) {
    if (!confirm('Delete "' + path + '"? This cannot be undone.')) return;
    const r = await safeFetchJson('/api/reports?path=' + encodeURIComponent(path), { method: 'DELETE' });
    if (!r.ok) { flash(r.error || 'Delete failed', 'err', 'reportMsg'); return; }
    state.selectedCompare.delete(path);
    await loadReportHistory();
  }

  async function deleteAllReports() {
    if (!confirm('Delete ALL ' + reportCache.length + ' report files? This cannot be undone.')) return;
    const r = await safeFetchJson('/api/reports?all=1', { method: 'DELETE' });
    if (!r.ok) { flash(r.error || 'Delete failed', 'err', 'reportMsg'); return; }
    state.selectedCompare.clear();
    await loadReportHistory();
  }

  if ($('reportFilter')) $('reportFilter').addEventListener('input', renderReportHistory);
  if ($('reportRefresh')) {
    $('reportRefresh').addEventListener('click', () => ACDSOFeedback.runAction(
      $('reportRefresh'),
      async () => {
        await loadReportHistory();
        return { ok: true, count: reportCache.length };
      },
      {
        busyLabel: 'Refreshing…',
        doneLabel: 'Refreshed',
        okToast: (res) => 'Report history refreshed (' + ((res && res.count) || 0) + ' files).',
      }
    ));
  }
  if ($('reportDeleteAll')) $('reportDeleteAll').addEventListener('click', deleteAllReports);

  /* ── TUI-ported keyboard shortcuts, dense mode & native <dialog> ───── */
  function setDenseMode(enabled) {
    const on = Boolean(enabled);
    if (document.body) document.body.classList.toggle('dense-mode', on);
    const btn = $('denseModeBtn');
    if (btn) btn.setAttribute('aria-pressed', on ? 'true' : 'false');
    try { localStorage.setItem('acdso.denseMode', on ? '1' : '0'); } catch (_) {}
  }

  function initShortcutsAndDenseMode() {
    let savedDense = false;
    try { savedDense = localStorage.getItem('acdso.denseMode') === '1'; } catch (_) {}
    setDenseMode(savedDense);

    const denseBtn = $('denseModeBtn');
    if (denseBtn) {
      denseBtn.addEventListener('click', () => {
        const isOn = document.body && document.body.classList.contains('dense-mode');
        setDenseMode(!isOn);
        ACDSOFeedback.pulse(denseBtn, 'ok', null, 800);
        ACDSOFeedback.toast(!isOn ? 'Dense Mode enabled (compact TUI layout).' : 'Dense Mode disabled.', 'info', { durationMs: 2000, triggerEl: denseBtn });
      });
    }

    const dlg = $('shortcutsDialog');
    const shortcutsBtn = $('shortcutsBtn');

    function toggleShortcutsDialog() {
      if (!dlg) return;
      if (dlg.open) {
        dlg.close();
      } else if (typeof dlg.showModal === 'function') {
        dlg.showModal();
      }
    }

    if (shortcutsBtn && dlg) {
      shortcutsBtn.addEventListener('click', toggleShortcutsDialog);
      dlg.addEventListener('close', () => { dlg.returnValue = ''; });

      // Light-dismiss fallback for browsers lacking <dialog closedby="any">
      if (typeof HTMLDialogElement !== 'undefined' && !('closedBy' in HTMLDialogElement.prototype)) {
        const outside = (e) => {
          const r = dlg.getBoundingClientRect();
          return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
        };
        let pressedOutside = false;
        dlg.addEventListener('pointerdown', (e) => { pressedOutside = outside(e); });
        dlg.addEventListener('pointerup', (e) => {
          if (pressedOutside && outside(e)) dlg.close();
        });
      }
    }

    const tabOrder = ['overview', 'models', 'risk', 'eda', 'predictions'];
    document.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tgt = e.target;
      const tag = tgt && tgt.tagName ? tgt.tagName.toUpperCase() : '';
      const inEditable =
        tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (tgt && tgt.isContentEditable);
      if (inEditable) return;

      if (e.key === '?') {
        e.preventDefault();
        toggleShortcutsDialog();
        return;
      }
      if (dlg && dlg.open) return;

      if (e.key === '/') {
        const search = $('targetSearch');
        if (search) {
          e.preventDefault();
          search.focus();
          search.select();
        }
      } else if (e.key === 'r' || e.key === 'R') {
        const btn = $('runBtn');
        if (btn && !btn.disabled) { e.preventDefault(); btn.click(); }
      } else if (e.key === 'x' || e.key === 'X') {
        const btn = $('stopBtn');
        if (btn && !btn.disabled) { e.preventDefault(); btn.click(); }
      } else if (e.key === 's' || e.key === 'S') {
        const btn = $('suggestTargetBtn');
        if (btn && !btn.disabled) { e.preventDefault(); btn.click(); }
      } else if (e.key === 'd' || e.key === 'D') {
        e.preventDefault();
        const isOn = document.body && document.body.classList.contains('dense-mode');
        setDenseMode(!isOn);
      } else if (e.key === 'P' && e.shiftKey) {
        const allBtn = $('globalPrintAllBtn');
        if (allBtn && !allBtn.disabled) { e.preventDefault(); allBtn.click(); }
      } else if (e.key === 'p' || e.key === 'P') {
        const btn = $('globalPrintBtn');
        if (btn && !btn.disabled) { e.preventDefault(); btn.click(); }
      } else if (/^[1-5]$/.test(e.key)) {
        const tabName = tabOrder[Number(e.key) - 1];
        const tabBtn = document.querySelector('.tab-btn[data-tab="' + tabName + '"]');
        if (tabBtn) { e.preventDefault(); tabBtn.click(); }
      }
    });
  }

  function renderRustBadge(rustInfo) {
    const badge = $('rustBadge');
    if (!badge || !rustInfo) return;
    badge.style.display = 'inline-block';
    if (rustInfo.available) {
      badge.className = 'pill rust-badge';
      badge.textContent = 'Rust Rayon (' + (rustInfo.rayon_threads || 1) + 'T)';
      badge.title = 'Native acdso-core-rs v' + (rustInfo.version || '2.1.0') + ' active';
    } else {
      badge.className = 'pill rust-badge fallback';
      badge.textContent = 'Python Core';
      badge.title = 'Pure-Python numerical fallback active';
    }
  }

  async function hydrateLastWorkbenchJob(jobId) {
    if (!jobId) return;
    const r = await safeFetchJson('/api/job/' + encodeURIComponent(jobId) + '?cursor=0');
    if (!r.ok || !r.data) return;
    const d = r.data;
    if (d.status === 'running' || d.status === 'queued') {
      startJobTracking(d.job_id || jobId, d.command);
      return;
    }
    state.jobId = d.job_id || jobId;
    resetLogView('');
    if (d.command && $('cmd')) $('cmd').textContent = d.command;
    if (d.lines && d.lines.length) {
      appendLogChunk(d.lines);
      state.cursor = typeof d.cursor === 'number' ? d.cursor : d.lines.length;
    }
    if ($('elapsed') && d.elapsed != null) $('elapsed').textContent = d.elapsed + 's elapsed';
    if ($('logfile') && d.log_file) $('logfile').textContent = 'log: ' + d.log_file;
    setStatus(d.status, d.returncode);
    renderProgress(d.progress, d.status);
    renderArtifacts(d.artifacts);
  }

  async function restoreWorkbenchSession() {
    let wb = null;
    try {
      const sr = await safeFetchJson('/api/ui-session');
      if (sr.ok && sr.data && sr.data.session && sr.data.session.workbench) {
        wb = sr.data.session.workbench;
      }
    } catch (_) {}
    if (!wb) {
      try {
        const localObj = JSON.parse(localStorage.getItem('acdso.ui.session.v1') || '{}');
        if (localObj && localObj.workbench) wb = localObj.workbench;
      } catch (_) {}
    }
    if (!wb || typeof wb !== 'object') return;

    state.restoringWorkbenchSession = true;
    try {
      if (wb.activeSource === 'folder' && wb.folderPath) {
        if ($('folderPathInput')) $('folderPathInput').value = wb.folderPath;
        await loadLocalFolder(wb.folderPath);
      } else if (wb.uploadId) {
        const ur = await safeFetchJson('/api/uploads/' + encodeURIComponent(wb.uploadId));
        if (ur.ok && ur.data) {
          applyLoadedUpload(ur.data, { skipAutoConfig: true });
          if ($('recentUploads')) $('recentUploads').value = wb.uploadId;
        }
      }
      if (wb.task && $('f_task')) {
        $('f_task').value = wb.task;
        syncTaskOptsVisibility();
      }
      if (wb.goalMode && ['predict', 'train', 'physics'].includes(wb.goalMode)) {
        setGoalMode(wb.goalMode, { skipCheck: true });
      }
      if (wb.runMode && $('runMode')) {
        $('runMode').value = wb.runMode;
        $('runMode').dispatchEvent(new Event('change', { bubbles: true }));
      }
      if (Array.isArray(wb.predict) && wb.predict.length) setColumnSelect('f_predict', wb.predict);
      if (Array.isArray(wb.target) && wb.target.length) setColumnSelect('f_target', wb.target);
      if (Array.isArray(wb.exclude) && wb.exclude.length) setColumnSelect('f_exclude', wb.exclude);
      if ($('f_autoresearch') && typeof wb.autoresearch === 'boolean') {
        $('f_autoresearch').checked = wb.autoresearch;
      }
      renderTargetPicker();
      refreshCommand();
      if (wb.paretoAxis) state.paretoAxis = wb.paretoAxis;
      if (wb.inspectorPath) {
        await inspectReport(wb.inspectorPath);
        if (wb.inspectorTab) setInspectorTab(wb.inspectorTab);
      }
    } finally {
      state.restoringWorkbenchSession = false;
    }
  }

  /* ── workbench initialization & active-job reconnect ───────────────── */
  async function initWorkbench() {
    initShortcutsAndDenseMode();
    syncTaskOptsVisibility();
    refreshCommand();
    const [healthRes] = await Promise.all([
      safeFetchJson('/api/health'),
      loadRecentUploads(),
      loadReportHistory(),
      loadQueue(),
    ]);
    if (healthRes.ok && healthRes.data) {
      if (healthRes.data.rust_backend) renderRustBadge(healthRes.data.rust_backend);
      if (healthRes.data.active_job) {
        startJobTracking(healthRes.data.active_job, healthRes.data.active_job_info && healthRes.data.active_job_info.command);
      } else if (healthRes.data.latest_job && healthRes.data.latest_job.job_id) {
        await hydrateLastWorkbenchJob(healthRes.data.latest_job.job_id);
      }
    }
    await restoreWorkbenchSession();
  }

  // Expose testable functions for Node VM tests & inspection
  globalScope.state = state;
  globalScope.setDenseMode = setDenseMode;
  globalScope.setGoalMode = setGoalMode;
  globalScope.applyAutoConfig = applyAutoConfig;
  globalScope.applyLoadedFolder = applyLoadedFolder;
  globalScope.renderInspector = renderInspector;
  globalScope.renderForecast = renderForecast;
  globalScope.collectPayload = collectPayload;
  globalScope.validateRunPreflight = validateRunPreflight;
  globalScope.applyNlPlan = applyNlPlan;
  globalScope.refreshCommand = refreshCommand;
  globalScope.syncTaskOptsVisibility = syncTaskOptsVisibility;
  globalScope.fmtVotes = fmtVotes;
  globalScope.startJobTracking = startJobTracking;
  globalScope.loadQueue = loadQueue;

  initWorkbench();
})(typeof globalThis !== 'undefined' ? globalThis : window);
