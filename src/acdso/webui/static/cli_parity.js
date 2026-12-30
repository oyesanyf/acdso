/* ACDSO WebUI — Full CLI-Parity Controller (24/7 Swarm, Planet Hunter, Deep-Vetting, MINERvA, Fusion & CLI Runner) */
(function (globalScope) {
  'use strict';

  const $ = (id) => document.getElementById(id);

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
  }

  function flashMsg(targetId, text, kind) {
    const el = $(targetId);
    if (!el) return;
    el.textContent = text || '';
    el.className = text ? ('msg ' + (kind || 'ok')) : 'msg';
  }

  async function apiJson(url, opts) {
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

  function fmtNum(v, digits) {
    if (v == null || typeof v === 'boolean' || String(v).trim() === '') return '-';
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(digits) : '-';
  }

  const cliState = {
    activeWorkspace: 'workbench',
    candFilter: 'all',
    swarmTimer: null,
    logTimer: null,
    activeJobId: null,
    activeSse: null,
    activePoll: null,
    activeCursor: 0,
    activeLogLines: [],
    entrypointsLoaded: false,
  };

  function getLocalRootParam() {
    const inp = $('swarmLocalRoot');
    const val = inp ? String(inp.value || '').trim() : '';
    return val ? ('local_root=' + encodeURIComponent(val)) : '';
  }

  function withRoot(url) {
    const lr = getLocalRootParam();
    if (!lr) return url;
    return url + (url.includes('?') ? '&' : '?') + lr;
  }

  /* ── Accessible Workspace Tabs (with keyboard nav & find-in-page beforematch) ── */
  function selectWorkspace(name, focusTab) {
    const tabs = Array.from(document.querySelectorAll('.ws-tab[role="tab"]'));
    const panels = Array.from(document.querySelectorAll('[data-workspace-panel]'));
    if (!tabs.length) return;

    cliState.activeWorkspace = name;
    for (const tab of tabs) {
      const isSel = tab.dataset.workspace === name;
      tab.setAttribute('aria-selected', isSel ? 'true' : 'false');
      tab.tabIndex = isSel ? 0 : -1;
      if (isSel && focusTab) {
        tab.focus();
      }
      if (isSel && typeof tab.scrollIntoView === 'function') {
        try {
          tab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
        } catch (_) {}
      }
    }
    for (const panel of panels) {
      const isMatch = panel.dataset.workspacePanel === name;
      if (isMatch) {
        panel.removeAttribute('hidden');
      } else {
        panel.setAttribute('hidden', 'until-found');
      }
    }

    if (name === 'swarm') {
      loadSwarmStatus();
      loadSwarmLogs();
      startSwarmTimers();
    } else {
      stopSwarmTimers();
    }
    if (name === 'candidates') {
      loadCandidates();
    }
    if (name === 'autoresearch') {
      loadAutoresearchSessions();
    }
    if (name === 'cli') {
      loadCliEntrypoints();
      loadMinervaInfo();
      loadFusionInfo();
    }
  }

  function initWorkspaceTabs() {
    const tablist = $('workspaceTablist');
    if (!tablist) return;
    const tabs = Array.from(tablist.querySelectorAll('.ws-tab[role="tab"]'));
    tabs.forEach((tab, idx) => {
      tab.addEventListener('click', () => selectWorkspace(tab.dataset.workspace, false));
      tab.addEventListener('keydown', (e) => {
        let nextIdx = -1;
        if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
        else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === 'Home') nextIdx = 0;
        else if (e.key === 'End') nextIdx = tabs.length - 1;
        if (nextIdx >= 0) {
          e.preventDefault();
          selectWorkspace(tabs[nextIdx].dataset.workspace, true);
        }
      });
    });

    // Support browser Find-in-Page revealing hidden="until-found" panels
    document.querySelectorAll('[data-workspace-panel]').forEach((panel) => {
      panel.addEventListener('beforematch', () => {
        if (panel.dataset.workspacePanel) {
          selectWorkspace(panel.dataset.workspacePanel, false);
        }
      });
    });

    const hdrBadge = $('headerSwarmBadge');
    if (hdrBadge) {
      hdrBadge.addEventListener('click', () => selectWorkspace('swarm', false));
    }
  }

  /* ── Shared Live Job SSE Streamer (Mirrors Swarm/Deep-Vet/CLI into Both Panels) ── */
  function teardownCliStream() {
    if (cliState.activeSse) {
      try { cliState.activeSse.close(); } catch (_) {}
      cliState.activeSse = null;
    }
    if (cliState.activePoll) {
      clearInterval(cliState.activePoll);
      cliState.activePoll = null;
    }
  }

  function setCliProgress(prog, status) {
    const fill = $('cliProgressFill');
    const lbl = $('cliProgressLabel');
    const pct = $('cliProgressPct');
    if (!fill || !lbl || !pct) return;
    if (!prog) {
      if (status === 'finished') {
        fill.style.width = '100%';
        pct.textContent = '100%';
        lbl.textContent = 'Completed';
      } else if (status === 'running') {
        fill.style.width = '8%';
        pct.textContent = '8%';
        lbl.textContent = 'Running...';
      }
      return;
    }
    const p = Math.max(0, Math.min(100, Number(prog.percent || 0)));
    fill.style.width = p + '%';
    pct.textContent = p + '%';
    const detail = prog.detail ? (' — ' + prog.detail) : '';
    lbl.textContent = (prog.name || 'Running') + detail;
  }

  function setCliBadges(status, rc, elapsed) {
    const label = status === 'failed' && rc != null ? ('failed (exit ' + rc + ')') : (status || '');
    for (const id of ['cliJobStatus', 'cliConsoleStatus']) {
      const el = $(id);
      if (!el) continue;
      if (!status) {
        el.style.display = 'none';
      } else {
        el.style.display = 'inline-block';
        el.textContent = label;
        el.className = 'status ' + status;
      }
    }
    const elEl = $('cliJobElapsed');
    if (elEl && elapsed != null) elEl.textContent = elapsed + 's';
    const active = status === 'running' || status === 'queued';
    if ($('cliJobStopBtn')) $('cliJobStopBtn').disabled = !active;
    if ($('cliConsoleStopBtn')) $('cliConsoleStopBtn').disabled = !active;
  }

  function appendCliLog(lines) {
    if (!lines || !lines.length) return;
    for (const ln of lines) cliState.activeLogLines.push(ln);
    if (cliState.activeLogLines.length > 1500) {
      cliState.activeLogLines = cliState.activeLogLines.slice(-1500);
    }
    const text = cliState.activeLogLines.join('\n');
    for (const id of ['cliLiveLog', 'cliConsoleLog']) {
      const pre = $(id);
      if (!pre) continue;
      pre.textContent = text;
      pre.scrollTop = pre.scrollHeight;
    }
  }

  function trackCliJob(jobId, command) {
    teardownCliStream();
    cliState.activeJobId = jobId;
    cliState.activeCursor = 0;
    cliState.activeLogLines = [];
    if (command && $('cliConsoleCmd')) $('cliConsoleCmd').textContent = command;
    for (const id of ['cliLiveLog', 'cliConsoleLog']) {
      const pre = $(id);
      if (pre) pre.textContent = '';
    }
    setCliBadges('running', null, 0);
    setCliProgress(null, 'running');

    // Also keep main Workbench tab synced if user switches back to it
    if (typeof globalScope.startJobTracking === 'function') {
      try { globalScope.startJobTracking(jobId, command); } catch (_) {}
    }

    function finishJob(payload) {
      teardownCliStream();
      setCliBadges(payload.status, payload.returncode, payload.elapsed);
      setCliProgress(payload.progress, payload.status);
      loadSwarmStatus();
      loadSwarmLogs();
      if (cliState.activeWorkspace === 'candidates') loadCandidates();
      if (typeof globalScope.loadQueue === 'function') {
        try { globalScope.loadQueue(); } catch (_) {}
      }
    }

    function startPoll() {
      if (cliState.activePoll) return;
      const tick = async () => {
        if (!cliState.activeJobId) return;
        const r = await apiJson('/api/job/' + encodeURIComponent(jobId) + '?cursor=' + cliState.activeCursor);
        if (!r.ok || !r.data) return;
        const d = r.data;
        if (d.lines && d.lines.length) {
          appendCliLog(d.lines);
          cliState.activeCursor = typeof d.cursor === 'number' ? d.cursor : (cliState.activeCursor + d.lines.length);
        }
        setCliBadges(d.status, d.returncode, d.elapsed);
        setCliProgress(d.progress, d.status);
        if (d.status !== 'running' && d.status !== 'queued') {
          finishJob(d);
        }
      };
      tick();
      cliState.activePoll = setInterval(tick, 1200);
    }

    if (typeof globalScope.EventSource === 'function') {
      try {
        const es = new globalScope.EventSource('/api/job/' + encodeURIComponent(jobId) + '/stream?cursor=0');
        cliState.activeSse = es;
        es.addEventListener('log', (ev) => {
          try {
            const p = JSON.parse(ev.data);
            if (p.lines && p.lines.length) {
              appendCliLog(p.lines);
              if (typeof p.cursor === 'number') cliState.activeCursor = p.cursor;
            }
          } catch (_) {}
        });
        es.addEventListener('progress', (ev) => {
          try {
            const p = JSON.parse(ev.data);
            setCliProgress(p.progress, p.status || 'running');
          } catch (_) {}
        });
        es.addEventListener('status', (ev) => {
          try {
            const p = JSON.parse(ev.data);
            setCliBadges(p.status, p.returncode, p.elapsed);
          } catch (_) {}
        });
        es.addEventListener('done', (ev) => {
          try {
            finishJob(JSON.parse(ev.data));
          } catch (_) {
            startPoll();
          }
        });
        es.onerror = () => {
          if (cliState.activeSse === es) {
            try { es.close(); } catch (_) {}
            cliState.activeSse = null;
            startPoll();
          }
        };
        return;
      } catch (_) {}
    }
    startPoll();
  }

  async function stopActiveCliJob() {
    if (!cliState.activeJobId) return;
    const r = await apiJson('/api/job/' + encodeURIComponent(cliState.activeJobId) + '/stop', { method: 'POST' });
    if (!r.ok) {
      flashMsg('swarmMsg', 'Stop failed: ' + r.error, 'err');
    }
  }

  /* ── 24/7 Swarm Status, Control & Live Log Tail ── */
  async function loadSwarmStatus() {
    const r = await apiJson(withRoot('/api/swarm/status'));
    const hdr = $('headerSwarmBadge');
    if (!r.ok || !r.data) {
      if (hdr) {
        hdr.textContent = 'Swarm: offline';
        hdr.className = 'sm swarm-header-pill';
      }
      return;
    }

    const d = r.data;
    const daemon = d.daemon || {};
    const stateObj = daemon.state || {};
    const bb = d.blackboard || {};
    const astro = bb.astro_summary || {};
    const queues = bb.queues || {};
    const astroQ = queues.astro || {};
    const kv = bb.kv_state || {};
    const disk = kv.sentinel_disk_status || {};

    const running = Boolean(daemon.running);
    const audited = Number(astro.candidates_audited || 0);
    const promoted = Number(astro.candidates_promoted || 0);
    const novel = Number(astro.novel_promoted || 0);
    const nextSec = astro.next_tess_sector != null ? astro.next_tess_sector : '?';

    if (hdr) {
      hdr.innerHTML = running
        ? ('<span class="live-dot" aria-hidden="true"></span>Swarm LIVE &bull; ' + esc(audited) + ' audited &bull; S' + esc(nextSec))
        : ('Swarm stopped &bull; ' + esc(audited) + ' audited');
      hdr.className = 'sm swarm-header-pill ' + (running ? 'live' : 'stopped');
    }

    if ($('kpiDaemonState')) {
      $('kpiDaemonState').textContent = running ? ('LIVE (PID ' + daemon.pid + ')') : 'STOPPED';
      $('kpiDaemonSub').textContent = running
        ? ('cycles=' + (stateObj.cycles_completed || 0) + ' • tracks=' + ((stateObj.tracks || []).join(',') || 'astro'))
        : 'Click Start 24/7 Daemon to resume';
      $('kpiAudited').textContent = String(audited);
      $('kpiSectorSub').textContent = 'Next TESS Sector: ' + nextSec;
      $('kpiPromoted').textContent = String(promoted);
      $('kpiNovelSub').textContent = 'Novel: ' + novel + ' • Known: ' + Math.max(0, promoted - novel);
      $('kpiQueue').textContent = String(astroQ.queued || 0);
      $('kpiRetrySub').textContent = 'Completed: ' + (astroQ.completed || 0) + ' • Retry: ' + (astroQ.retry || 0);
      $('kpiDisk').textContent = disk.free_disk_gb != null ? (Number(disk.free_disk_gb).toFixed(1) + ' GB') : 'OK';
      $('kpiKeepAwakeSub').textContent = 'Keep-awake: ' + (stateObj.keep_awake_active ? 'active' : 'off');
    }

    const rootInput = $('swarmLocalRoot');
    if (rootInput && !rootInput.value && d.local_root) {
      rootInput.placeholder = d.local_root;
    }

    // Heartbeats table
    const hbBody = $('swarmHeartbeatsBody');
    if (hbBody) {
      const hbs = Array.isArray(bb.heartbeats) ? bb.heartbeats : [];
      if (!hbs.length) {
        hbBody.innerHTML = '<tr><td colspan="6" class="hint">No agent heartbeats recorded yet.</td></tr>';
      } else {
        hbBody.innerHTML = hbs.map((h) => {
          const errStr = h.last_error ? esc(String(h.last_error).slice(0, 80)) : '-';
          const ts = h.updated_at ? esc(String(h.updated_at).replace('T', ' ').slice(0, 19)) : '-';
          return '<tr>' +
            '<th>' + esc(h.agent_name) + '</th>' +
            '<td>' + esc(h.status) + '</td>' +
            '<td>' + esc(h.cycle_count) + '</td>' +
            '<td>' + esc(h.items_processed) + '</td>' +
            '<td>' + ts + '</td>' +
            '<td>' + errStr + '</td>' +
            '</tr>';
        }).join('');
      }
    }

    // Circuit breakers pills
    const brRow = $('swarmBreakersRow');
    if (brRow) {
      const cbs = Array.isArray(bb.circuit_breakers) ? bb.circuit_breakers : [];
      brRow.innerHTML = cbs.map((cb) => {
        const cls = cb.state === 'closed' ? 'pass' : 'fail';
        return '<span class="gate-badge ' + cls + '">' + esc(cb.track) + ': ' + esc(cb.state) + ' (' + esc(cb.consecutive_failures) + ')</span>';
      }).join('');
    }
  }

  async function loadSwarmLogs() {
    const pre = $('swarmDaemonLog');
    if (!pre) return;
    const sel = $('swarmLogLines');
    const nLines = sel ? Number(sel.value || 120) : 120;
    const r = await apiJson(withRoot('/api/swarm/logs?lines=' + encodeURIComponent(nLines)));
    if (!r.ok || !r.data) {
      pre.textContent = 'Could not read swarm_daemon.log: ' + (r.error || 'unknown error');
      return;
    }
    if (!r.data.exists || !r.data.lines.length) {
      pre.textContent = 'No log lines yet at ' + (r.data.log_file || 'swarm_daemon.log');
      return;
    }
    const atBottom = (pre.scrollHeight - pre.scrollTop - pre.clientHeight) < 40;
    pre.textContent = r.data.lines.join('\n');
    if (atBottom || ($('swarmLogAutoFollow') && $('swarmLogAutoFollow').checked)) {
      pre.scrollTop = pre.scrollHeight;
    }
  }

  function startSwarmTimers() {
    stopSwarmTimers();
    cliState.swarmTimer = setInterval(() => {
      if (cliState.activeWorkspace === 'swarm') loadSwarmStatus();
    }, 8000);
    cliState.logTimer = setInterval(() => {
      if (cliState.activeWorkspace === 'swarm' && $('swarmLogAutoFollow') && $('swarmLogAutoFollow').checked) {
        loadSwarmLogs();
      }
    }, 4000);
  }

  function stopSwarmTimers() {
    if (cliState.swarmTimer) { clearInterval(cliState.swarmTimer); cliState.swarmTimer = null; }
    if (cliState.logTimer) { clearInterval(cliState.logTimer); cliState.logTimer = null; }
  }

  function collectSwarmPayload() {
    const lr = $('swarmLocalRoot') ? String($('swarmLocalRoot').value || '').trim() : '';
    const out = {
      tracks: $('swarmTracks') ? $('swarmTracks').value : 'astro',
      astro_batch: $('swarmBatch') ? Number($('swarmBatch').value || 4) : 4,
      astro_workers: $('swarmWorkers') ? Number($('swarmWorkers').value || 4) : 4,
      keep_awake: $('swarmKeepAwake') ? Boolean($('swarmKeepAwake').checked) : true,
      git_push: $('swarmGitPush') ? Boolean($('swarmGitPush').checked) : false,
    };
    if (lr) out.local_root = lr;
    return out;
  }

  /* ── Exoplanet Candidates & Deep-Vetting ── */
  async function loadCandidates() {
    const tbody = $('candidatesTableBody');
    if (!tbody) return;
    const q = $('candSearchInput') ? String($('candSearchInput').value || '').trim() : '';
    const url = withRoot('/api/swarm/candidates?limit=80&filter=' + encodeURIComponent(cliState.candFilter) + (q ? ('&q=' + encodeURIComponent(q)) : ''));
    const r = await apiJson(url);
    if (!r.ok || !r.data) {
      tbody.innerHTML = '<tr><td colspan="11" class="hint">Failed to load candidates: ' + esc(r.error) + '</td></tr>';
      return;
    }
    const items = r.data.candidates || [];
    if (!items.length) {
      tbody.innerHTML = '<tr><td colspan="11" class="hint">No candidates match the current filter.</td></tr>';
      return;
    }
    tbody.innerHTML = items.map((c) => {
      const g0 = '<span class="gate-badge ' + (c.gate0_pass ? 'pass' : 'fail') + '">G0</span>';
      const g1 = '<span class="gate-badge ' + (c.gate1_pass ? 'pass' : 'fail') + '">G1</span>';
      const g2 = '<span class="gate-badge ' + (c.gate2_pass ? 'pass' : 'fail') + '">G2</span>';
      const isNovel = Boolean(c.promoted && String(c.novelty_status || '') === 'NOVEL_CANDIDATE');
      const statusBadge = c.promoted
        ? '<span class="gate-badge ' + (isNovel ? 'novel' : 'pass') + '">PROMOTED &bull; ' + esc(c.novelty_status || 'PASS') + '</span>'
        : '<span class="gate-badge fail">REJECTED</span>';
      const rowCls = isNovel ? ' class="row-novel"' : (c.promoted ? ' class="row-promoted"' : '');
      const reason = c.promoted
        ? esc(c.exofop_match || c.novelty_status || 'PASS')
        : esc((c.failure_reasons || []).slice(0, 2).join(', ') || c.novelty_status || '-');
      const secText = Array.isArray(c.sectors_stitched) && c.sectors_stitched.length
        ? c.sectors_stitched.join(',')
        : (c.sector != null ? String(c.sector) : '-');
      return '<tr' + rowCls + '>' +
        '<th>' + esc(c.tic_id) + '</th>' +
        '<td>' + esc(c.target_name || ('TIC ' + c.tic_id)) + '</td>' +
        '<td>' + esc(secText) + '</td>' +
        '<td>' + fmtNum(c.period_days, 4) + '</td>' +
        '<td>' + fmtNum(c.depth_ppm, 0) + '</td>' +
        '<td>' + fmtNum(c.snr, 1) + '</td>' +
        '<td>' + esc(c.n_transits != null ? c.n_transits : '-') + '</td>' +
        '<td>' + g0 + g1 + g2 + '</td>' +
        '<td>' + statusBadge + '</td>' +
        '<td>' + reason + '</td>' +
        '<td>' +
          '<button type="button" class="sm inspect-cand-btn" data-cid="' + esc(c.id) + '">Audit</button> ' +
          '<button type="button" class="sm deep-vet-row-btn" data-tic="' + esc(c.tic_id) + '">Deep-Vet</button>' +
        '</td>' +
        '</tr>';
    }).join('');

    tbody.querySelectorAll('.inspect-cand-btn').forEach((btn) => {
      btn.addEventListener('click', () => inspectCandidate(btn.dataset.cid));
    });
    tbody.querySelectorAll('.deep-vet-row-btn').forEach((btn) => {
      btn.addEventListener('click', () => launchDeepVet(btn.dataset.tic));
    });
  }

  async function inspectCandidate(candidateId) {
    const box = $('candidateDetailBox');
    const title = $('candidateDetailTitle');
    const summary = $('candidateDetailSummary');
    const pre = $('candidateDetailJson');
    if (!box || !pre) return;
    box.style.display = 'block';
    pre.textContent = 'Loading full observatory audit...';
    if (typeof box.scrollIntoView === 'function') {
      try { box.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); } catch (_) {}
    }
    const r = await apiJson(withRoot('/api/swarm/candidates/' + encodeURIComponent(candidateId)));
    if (!r.ok || !r.data) {
      pre.textContent = 'Error: ' + (r.error || 'Could not load audit.');
      return;
    }
    const c = r.data.candidate || {};
    const pkt = (c.audit && c.audit.packet) || {};
    if (title) title.textContent = 'Observatory Audit: ' + (c.target_name || ('TIC ' + c.tic_id)) + ' (ID #' + c.id + ')';
    if (summary) {
      const pills = [
        'TIC ' + c.tic_id,
        'P=' + fmtNum(c.period_days, 4) + 'd',
        'Depth=' + fmtNum(c.depth_ppm, 0) + 'ppm',
        'SNR=' + fmtNum(c.snr, 1),
        'Tmag=' + fmtNum(pkt.tmag, 2),
        'R*=' + fmtNum(pkt.stellar_radius_rsun, 2) + ' Rsun',
        'RUWE=' + fmtNum(pkt.gaia_ruwe, 3),
        'TPF=' + fmtNum(pkt.tpf_centroid_sigma, 2) + ' sigma',
      ];
      summary.innerHTML = pills.map((p) => '<span class="pill">' + esc(p) + '</span>').join('');
    }
    pre.textContent = JSON.stringify(c, null, 2);
  }

  async function launchDeepVet(ticRaw) {
    const ticVal = String(ticRaw || ($('deepVetTicInput') ? $('deepVetTicInput').value : '')).trim();
    if (!ticVal) {
      flashMsg('candMsg', 'Enter a TIC ID (for example 150428135 for TOI-700).', 'err');
      return;
    }
    if ($('deepVetTicInput')) $('deepVetTicInput').value = ticVal;
    const maxSec = $('deepVetMaxSectors') ? Number($('deepVetMaxSectors').value || 6) : 6;
    const payload = { tic_id: ticVal, max_sectors: maxSec };
    const lr = $('swarmLocalRoot') ? String($('swarmLocalRoot').value || '').trim() : '';
    if (lr) payload.local_root = lr;

    flashMsg('candMsg', 'Launching multi-sector observatory deep-vetting for TIC ' + ticVal + '...', 'ok');
    const r = await apiJson('/api/astro/deep-vet', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!r.ok || !r.data) {
      flashMsg('candMsg', 'Deep-vet launch failed: ' + (r.error || 'unknown error'), 'err');
      return;
    }
    selectWorkspace('swarm', false);
    flashMsg('swarmMsg', 'Deep-vetting TIC ' + ticVal + ' live (job ' + r.data.job_id + ') — report will also save under reports/.', 'ok');
    trackCliJob(r.data.job_id, r.data.command);
  }

  /* ── MINERvA HEP, Local Fusion & CLI Console ── */
  async function loadCliEntrypoints() {
    if (cliState.entrypointsLoaded) return;
    const sel = $('cliEntrypointSelect');
    const presetsRow = $('cliPresetsRow');
    if (!sel) return;
    const r = await apiJson('/api/cli/entrypoints');
    if (!r.ok || !r.data) return;
    cliState.entrypointsLoaded = true;
    const eps = r.data.entrypoints || [];
    sel.innerHTML = eps.map((ep) =>
      '<option value="' + esc(ep.id) + '" data-example="' + esc(ep.example_args || '') + '"' + (ep.available ? '' : ' disabled') + '>' +
      esc(ep.label) + ' [' + esc(ep.category) + ']' + (ep.available ? '' : ' (missing)') +
      '</option>'
    ).join('');
    sel.addEventListener('change', () => {
      const opt = sel.options[sel.selectedIndex];
      if (opt && $('cliArgsInput') && !$('cliArgsInput').value) {
        $('cliArgsInput').placeholder = opt.dataset.example || '';
      }
    });
    if (presetsRow) {
      const presets = r.data.presets || [];
      presetsRow.innerHTML = '<span class="hint" style="margin:4px 4px 0 0">Presets:</span>' +
        presets.map((pr, i) =>
          '<button type="button" class="sm cli-preset-btn" data-idx="' + i + '">' + esc(pr.label) + '</button>'
        ).join('');
      presetsRow.querySelectorAll('.cli-preset-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          const pr = presets[Number(btn.dataset.idx)];
          if (!pr) return;
          sel.value = pr.entrypoint;
          if ($('cliArgsInput')) $('cliArgsInput').value = pr.args;
        });
      });
    }
  }

  async function loadMinervaInfo() {
    const pills = $('minervaSummaryPills');
    const tbody = $('minervaMilestonesBody');
    if (!tbody) return;
    const r = await apiJson(withRoot('/api/swarm/minerva'));
    if (!r.ok || !r.data) {
      tbody.innerHTML = '<tr><td colspan="5" class="hint">Could not load MINERvA status.</td></tr>';
      return;
    }
    const q = r.data.queue || {};
    const focus = r.data.strategic_focus || {};
    if (pills) {
      pills.innerHTML =
        '<span class="pill">Completed subruns: ' + esc(q.completed || 0) + '</span>' +
        '<span class="pill">Queued subruns: ' + esc(q.queued || 0) + '</span>' +
        (focus.playlist ? '<span class="pill">Focus: ' + esc(focus.playlist) + ' (' + esc(focus.focus || '') + ')</span>' : '');
    }
    const ms = r.data.milestones || [];
    if (!ms.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="hint">No MINERvA milestones recorded in local blackboard yet.</td></tr>';
      return;
    }
    tbody.innerHTML = ms.map((m) => {
      const ts = (m.recorded_at || m.created_at) ? esc(String(m.recorded_at || m.created_at).replace('T', ' ').slice(0, 19)) : '-';
      const subruns = (m.data_subruns != null || m.mc_subruns != null)
        ? (esc(m.data_subruns || 0) + ' / ' + esc(m.mc_subruns || 0))
        : '-';
      const blindLabel = m.unblinded ? 'Unblinded' : 'Blinded';
      return '<tr>' +
        '<th>' + esc(m.playlist || m.run_id || '-') + '</th>' +
        '<td>' + subruns + '</td>' +
        '<td>' + esc(m.w_window_events != null ? m.w_window_events : '-') + '</td>' +
        '<td>' + blindLabel + '</td>' +
        '<td>' + ts + '</td>' +
        '</tr>';
    }).join('');
  }

  async function loadFusionInfo() {
    const pills = $('fusionPills');
    const brief = $('fusionBriefing');
    if (!pills || !brief) return;
    const r = await apiJson(withRoot('/api/swarm/fusion'));
    if (!r.ok || !r.data) {
      brief.textContent = 'Could not probe Ollama / Fusion: ' + (r.error || 'unknown error');
      return;
    }
    const ol = r.data.ollama || {};
    const models = Array.isArray(ol.models) ? ol.models : [];
    pills.innerHTML =
      '<span class="gate-badge ' + (ol.reachable ? 'pass' : 'fail') + '">Ollama: ' + (ol.reachable ? 'REACHABLE' : 'OFFLINE') + '</span>' +
      (ol.selected_model ? '<span class="pill">Selected: ' + esc(ol.selected_model) + '</span>' : '') +
      '<span class="pill">Models: ' + esc(models.length) + '</span>' +
      (ol.free_ram_gb != null ? '<span class="pill">Free RAM: ' + fmtNum(ol.free_ram_gb, 1) + ' GB</span>' : '') +
      (ol.free_vram_mb != null ? '<span class="pill">Free VRAM: ' + fmtNum(ol.free_vram_mb, 0) + ' MB</span>' : '');

    const lb = r.data.latest_briefing;
    const modelNames = models
      .map((m) => (typeof m === 'string' ? m : (m && (m.name || m.model)) || ''))
      .filter(Boolean);
    if (lb && typeof lb === 'object') {
      const txt = (lb.fusion_output && lb.fusion_output.plain_language_briefing) || lb.plain_language_briefing || JSON.stringify(lb).slice(0, 500);
      brief.textContent = String(txt);
    } else {
      brief.textContent = modelNames.length
        ? ('Installed local models: ' + modelNames.slice(0, 8).join(', ') + (modelNames.length > 8 ? ' ...' : ''))
        : 'Ollama probe complete (no local models found or server stopped).';
    }
  }

  /* ── Autoresearch Ratchet Workspace ── */
  async function loadAutoresearchSessions() {
    const tbody = $('arSessionsBody');
    const badge = $('arSessionCount');
    if (!tbody) return;
    const r = await apiJson(withRoot('/api/autoresearch/sessions'));
    if (!r.ok || !r.data) {
      tbody.innerHTML = '<tr><td colspan="6" class="hint">Could not load autoresearch sessions: ' + esc(r.error || 'unknown') + '</td></tr>';
      return;
    }
    const sessions = r.data.sessions || [];
    if (badge) badge.textContent = sessions.length + ' session' + (sessions.length === 1 ? '' : 's');
    if (!sessions.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="hint">No autoresearch sessions recorded yet. Launch one above.</td></tr>';
      return;
    }
    tbody.innerHTML = sessions.map((s) => (
      '<tr class="ar-session-row" data-session-id="' + esc(s.session_id) + '" style="cursor:pointer">' +
      '<th><button type="button" class="sm ar-inspect-btn" data-session-id="' + esc(s.session_id) + '">' + esc(s.session_id) + '</button></th>' +
      '<td>' + esc(s.domain) + '</td>' +
      '<td>' + esc(s.ratchet_mode) + '</td>' +
      '<td>' + fmtNum(s.best_metric, 5) + ' <span class="hint">(' + esc(s.metric_name || '') + ')</span></td>' +
      '<td>' + esc(s.trials_completed || 0) + ' (' + esc(s.keeps_count || 0) + ' kept)</td>' +
      '<td><span class="pill">' + esc(s.status) + '</span></td>' +
      '</tr>'
    )).join('');
    tbody.querySelectorAll('.ar-inspect-btn').forEach((btn) => {
      btn.addEventListener('click', () => loadAutoresearchDetail(btn.dataset.sessionId || ''));
    });
    if (sessions[0] && sessions[0].session_id) {
      loadAutoresearchDetail(sessions[0].session_id);
    }
  }

  async function loadAutoresearchDetail(sessionId) {
    if (!sessionId) return;
    const host = $('arChartHost');
    const tbody = $('arTrialsBody');
    const badge = $('arDetailBadge');
    const r = await apiJson(withRoot('/api/autoresearch/sessions/' + encodeURIComponent(sessionId)));
    if (!r.ok || !r.data) {
      flashMsg('arMsg', 'Could not load session detail: ' + (r.error || 'unknown'), 'err');
      return;
    }
    const s = r.data.session || {};
    const trials = r.data.trials || [];
    if (badge) badge.textContent = sessionId + ' · ' + (s.domain || '');
    if (host && globalScope.ACDSOCharts && typeof globalScope.ACDSOCharts.renderAutoresearchChart === 'function') {
      host.innerHTML = globalScope.ACDSOCharts.renderAutoresearchChart(trials, s.domain, s.metric_name);
    }
    if (tbody) {
      if (!trials.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="hint">No trials recorded for this session yet.</td></tr>';
      } else {
        tbody.innerHTML = trials.map((t) => (
          '<tr>' +
          '<th>' + esc(t.trial_id) + '</th>' +
          '<td><span class="gate-badge ' + ((t.status === 'baseline' || t.status === 'keep') ? 'pass' : 'fail') + '">' + esc(t.status) + '</span></td>' +
          '<td>' + fmtNum(t.metric, 5) + '</td>' +
          '<td>' + fmtNum(t.train_time_s, 3) + '</td>' +
          '<td>' + fmtNum(t.peak_mem_mb, 1) + '</td>' +
          '<td>' + esc(t.proposer_backend || '-') + '</td>' +
          '<td>' + esc(t.description || t.error || '-') + '</td>' +
          '</tr>'
        )).join('');
      }
    }
  }

  async function launchAutoresearch() {
    const body = {
      domain: $('arDomainSelect') ? $('arDomainSelect').value : 'tabular',
      ratchet_mode: $('arRatchetSelect') ? $('arRatchetSelect').value : 'pareto_dominance',
      trials: $('arTrialsInput') ? Number($('arTrialsInput').value || 3) : 3,
      time_budget_s: $('arBudgetInput') ? Number($('arBudgetInput').value || 30) : 30,
      proposer_mode: $('arProposerSelect') ? $('arProposerSelect').value : 'auto',
      sandbox_backend: $('arSandboxSelect') ? $('arSandboxSelect').value : 'auto',
    };
    const lr = $('swarmLocalRoot') ? String($('swarmLocalRoot').value || '').trim() : '';
    if (lr) body.local_root = lr;
    flashMsg('arMsg', 'Launching ACDSO Autoresearch (' + body.domain + ', ' + body.trials + ' trials)...', 'ok');
    const r = await apiJson('/api/autoresearch/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!r.ok || !r.data) {
      flashMsg('arMsg', 'Launch failed: ' + (r.error || 'busy'), 'err');
      return;
    }
    flashMsg('arMsg', 'Autoresearch running (job ' + r.data.job_id + '). Watch live stream in CLI Console or click Refresh Sessions.', 'ok');
    trackCliJob(r.data.job_id, r.data.command);
  }

  async function enqueueAutoresearch() {
    const body = {
      domain: $('arDomainSelect') ? $('arDomainSelect').value : 'tabular',
      ratchet_mode: $('arRatchetSelect') ? $('arRatchetSelect').value : 'pareto_dominance',
      trials: $('arTrialsInput') ? Number($('arTrialsInput').value || 3) : 3,
      time_budget_s: $('arBudgetInput') ? Number($('arBudgetInput').value || 30) : 30,
      proposer_mode: $('arProposerSelect') ? $('arProposerSelect').value : 'auto',
      sandbox_backend: $('arSandboxSelect') ? $('arSandboxSelect').value : 'auto',
    };
    const lr = $('swarmLocalRoot') ? String($('swarmLocalRoot').value || '').trim() : '';
    if (lr) body.local_root = lr;
    const r = await apiJson('/api/autoresearch/enqueue', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!r.ok || !r.data) {
      flashMsg('arMsg', 'Swarm enqueue failed: ' + (r.error || 'unknown error'), 'err');
      return;
    }
    flashMsg(
      'arMsg',
      'Queued directive #' + r.data.directive_id + ' for 24/7 swarm autoresearch_agent (' + r.data.domain + ', ' + r.data.n_trials + ' trials).',
      'ok'
    );
  }

  /* ── Wire Button Handlers ── */
  function bindHandlers() {
    if ($('swarmRefreshBtn')) $('swarmRefreshBtn').addEventListener('click', () => { loadSwarmStatus(); loadSwarmLogs(); });
    if ($('swarmLogRefreshBtn')) $('swarmLogRefreshBtn').addEventListener('click', loadSwarmLogs);
    if ($('swarmLogLines')) $('swarmLogLines').addEventListener('change', loadSwarmLogs);
    if ($('cliJobStopBtn')) $('cliJobStopBtn').addEventListener('click', stopActiveCliJob);
    if ($('cliConsoleStopBtn')) $('cliConsoleStopBtn').addEventListener('click', stopActiveCliJob);

    if ($('swarmStartBtn')) {
      $('swarmStartBtn').addEventListener('click', async () => {
        flashMsg('swarmMsg', 'Starting 24/7 autonomous discovery swarm...', 'ok');
        const r = await apiJson('/api/swarm/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(collectSwarmPayload()),
        });
        if (!r.ok) { flashMsg('swarmMsg', 'Start failed: ' + r.error, 'err'); return; }
        flashMsg('swarmMsg', (r.data && r.data.message) || 'Daemon started.', 'ok');
        setTimeout(() => { loadSwarmStatus(); loadSwarmLogs(); }, 800);
      });
    }

    if ($('swarmStopBtn')) {
      $('swarmStopBtn').addEventListener('click', async () => {
        flashMsg('swarmMsg', 'Sending graceful stop signal to 24/7 daemon...', 'warn');
        const r = await apiJson('/api/swarm/stop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(collectSwarmPayload()),
        });
        if (!r.ok) { flashMsg('swarmMsg', 'Stop failed: ' + r.error, 'err'); return; }
        flashMsg('swarmMsg', (r.data && r.data.message) || 'Daemon stopped.', 'ok');
        loadSwarmStatus();
      });
    }

    if ($('swarmRunOnceBtn')) {
      $('swarmRunOnceBtn').addEventListener('click', async () => {
        flashMsg('swarmMsg', 'Launching single foreground discovery cycle (--once)...', 'ok');
        const r = await apiJson('/api/swarm/run-once', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(collectSwarmPayload()),
        });
        if (!r.ok || !r.data) { flashMsg('swarmMsg', 'Run-once failed: ' + (r.error || 'busy'), 'err'); return; }
        flashMsg('swarmMsg', 'Streaming cycle live (job ' + r.data.job_id + ').', 'ok');
        trackCliJob(r.data.job_id, r.data.command);
      });
    }

    if ($('swarmInstallAutostartBtn')) {
      $('swarmInstallAutostartBtn').addEventListener('click', async () => {
        const body = Object.assign({ action: 'install' }, collectSwarmPayload());
        const r = await apiJson('/api/swarm/autostart', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        flashMsg('swarmMsg', r.ok ? ((r.data && r.data.message) || 'Autostart installed.') : ('Autostart failed: ' + r.error), r.ok ? 'ok' : 'err');
      });
    }

    if ($('swarmRemoveAutostartBtn')) {
      $('swarmRemoveAutostartBtn').addEventListener('click', async () => {
        const r = await apiJson('/api/swarm/autostart', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: 'remove' }),
        });
        flashMsg('swarmMsg', r.ok ? ((r.data && r.data.message) || 'Autostart removed.') : ('Remove failed: ' + r.error), r.ok ? 'ok' : 'err');
      });
    }

    if ($('swarmResetBreakersBtn')) {
      $('swarmResetBreakersBtn').addEventListener('click', async () => {
        const r = await apiJson('/api/swarm/reset-breaker', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ track: 'all' }),
        });
        flashMsg('swarmMsg', r.ok ? 'All swarm circuit breakers reset to closed.' : ('Reset failed: ' + r.error), r.ok ? 'ok' : 'err');
        loadSwarmStatus();
      });
    }

    if ($('applyFocusBtn')) {
      $('applyFocusBtn').addEventListener('click', async () => {
        const p = {
          sector_min: Number($('focusSectorMin').value || 72),
          sector_max: Number($('focusSectorMax').value || 95),
          tmag_max: Number($('focusTmagMax').value || 12.0),
          max_rstar_rsun: Number($('focusRstarMax').value || 2.0),
          skip_known_planets: Boolean($('focusSkipKnown').checked),
          purge_known_toi_queued: Boolean($('focusPurgeKnown').checked),
          astro_batch: Number($('swarmBatch').value || 4),
          astro_workers: Number($('swarmWorkers').value || 4),
        };
        const nextSecVal = String($('focusNextSector').value || '').trim();
        if (nextSecVal) p.sector = Number(nextSecVal);
        const body = { target_agent: 'astro_hunter', directive: 'focus_sector', payload: p };
        const lr = $('swarmLocalRoot') ? String($('swarmLocalRoot').value || '').trim() : '';
        if (lr) body.local_root = lr;
        const r = await apiJson('/api/swarm/directive', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        flashMsg('swarmMsg', r.ok ? 'Updated live swarm focus settings.' : ('Directive failed: ' + r.error), r.ok ? 'ok' : 'err');
        loadSwarmStatus();
      });
    }

    if ($('enqueueTicBtn')) {
      $('enqueueTicBtn').addEventListener('click', async () => {
        const rawTic = String($('enqueueTicInput').value || '').trim().toUpperCase().replace(/^TIC\s*/, '');
        const tid = Number(rawTic);
        if (!Number.isInteger(tid) || tid <= 0) {
          flashMsg('swarmMsg', 'Enter a valid numeric TIC ID to enqueue.', 'err');
          return;
        }
        const tname = String($('enqueueTicName').value || '').trim() || ('TIC ' + tid);
        const body = {
          target_agent: 'astro_hunter',
          directive: 'vet_star',
          payload: { tic_id: tid, target_name: tname, priority: 1000 },
        };
        const lr = $('swarmLocalRoot') ? String($('swarmLocalRoot').value || '').trim() : '';
        if (lr) body.local_root = lr;
        const r = await apiJson('/api/swarm/directive', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        flashMsg('swarmMsg', r.ok ? ('Queued priority target ' + tname + ' (TIC ' + tid + ').') : ('Queue failed: ' + r.error), r.ok ? 'ok' : 'err');
        loadSwarmStatus();
      });
    }

    // Candidates tab handlers
    document.querySelectorAll('.cand-filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.cand-filter-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        cliState.candFilter = btn.dataset.filter || 'all';
        loadCandidates();
      });
    });
    if ($('candRefreshBtn')) $('candRefreshBtn').addEventListener('click', loadCandidates);
    if ($('candSearchInput')) {
      $('candSearchInput').addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); loadCandidates(); }
      });
    }
    if ($('candidateDetailCloseBtn')) {
      $('candidateDetailCloseBtn').addEventListener('click', () => {
        if ($('candidateDetailBox')) $('candidateDetailBox').style.display = 'none';
      });
    }
    if ($('deepVetRunBtn')) $('deepVetRunBtn').addEventListener('click', () => launchDeepVet(null));
    document.querySelectorAll('.deep-vet-preset').forEach((btn) => {
      btn.addEventListener('click', () => {
        if ($('deepVetTicInput')) $('deepVetTicInput').value = btn.dataset.tic || '';
      });
    });

    // Autoresearch tab handlers
    if ($('arLaunchBtn')) $('arLaunchBtn').addEventListener('click', launchAutoresearch);
    if ($('arEnqueueBtn')) $('arEnqueueBtn').addEventListener('click', enqueueAutoresearch);
    if ($('arRefreshBtn')) $('arRefreshBtn').addEventListener('click', loadAutoresearchSessions);

    // MINERvA / Fusion / CLI Console handlers
    if ($('minervaRefreshBtn')) $('minervaRefreshBtn').addEventListener('click', loadMinervaInfo);
    if ($('fusionRefreshBtn')) $('fusionRefreshBtn').addEventListener('click', loadFusionInfo);
    if ($('cliRunBtn')) {
      $('cliRunBtn').addEventListener('click', async () => {
        const ep = $('cliEntrypointSelect') ? $('cliEntrypointSelect').value : '';
        const args = $('cliArgsInput') ? $('cliArgsInput').value : '';
        const queue = $('cliQueueIfBusy') ? Boolean($('cliQueueIfBusy').checked) : false;
        if (!ep) { flashMsg('cliMsg', 'Select a CLI entrypoint first.', 'err'); return; }
        flashMsg('cliMsg', 'Running ' + ep + ' ' + args + '...', 'ok');
        const r = await apiJson('/api/cli/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ entrypoint: ep, args, queue }),
        });
        if (!r.ok || !r.data) {
          flashMsg('cliMsg', 'CLI launch failed: ' + (r.error || 'busy'), 'err');
          return;
        }
        flashMsg('cliMsg', 'Streaming CLI output (job ' + r.data.job_id + ').', 'ok');
        trackCliJob(r.data.job_id, r.data.command);
      });
    }
  }

  function initThemeToggle() {
    const btn = $('themeToggleBtn');
    const root = document.documentElement;
    function applyTheme(mode) {
      const isLight = mode === 'light';
      if (isLight) root.setAttribute('data-theme', 'light');
      else root.removeAttribute('data-theme');
      if (btn) {
        btn.setAttribute('aria-pressed', isLight ? 'true' : 'false');
        btn.textContent = isLight ? 'Dark Theme' : 'Light Theme';
      }
      try { localStorage.setItem('acdso.theme', isLight ? 'light' : 'dark'); } catch (_) {}
    }
    let saved = 'dark';
    try { saved = localStorage.getItem('acdso.theme') || 'dark'; } catch (_) {}
    applyTheme(saved);
    if (btn) {
      btn.addEventListener('click', () => {
        applyTheme(root.getAttribute('data-theme') === 'light' ? 'dark' : 'light');
      });
    }
  }

  function initCliParity() {
    initThemeToggle();
    initWorkspaceTabs();
    bindHandlers();
    // Lightweight initial header swarm badge check (does not block Workbench startup)
    loadSwarmStatus();
  }

  globalScope.ACDSOCliParity = {
    selectWorkspace,
    loadSwarmStatus,
    loadCandidates,
    launchDeepVet,
    loadAutoresearchSessions,
    loadAutoresearchDetail,
  };

  initCliParity();
})(typeof globalThis !== 'undefined' ? globalThis : window);
