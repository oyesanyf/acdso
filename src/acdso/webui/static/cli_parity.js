/* ACDSO WebUI — Full CLI-Parity Controller (24/7 Swarm, Planet Hunter, Deep-Vetting, MINERvA, Fusion & CLI Runner) */
(function (globalScope) {
  'use strict';

  const $ = (id) => document.getElementById(id);

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
  }

  function uiFeedback() {
    return globalScope.ACDSOFeedback || null;
  }

  function flashMsg(targetId, text, kind, opts) {
    const el = $(targetId);
    if (el) {
      el.textContent = text || '';
      el.className = text ? ('msg ' + (kind || 'ok')) : 'msg';
    }
    const fb = uiFeedback();
    if (fb && text && !(opts && opts.noToast) && !cliState.restoringSession) {
      fb.toast(text, kind || 'ok', opts);
    }
  }

  function runBtnAction(btn, fn, opts) {
    const fb = uiFeedback();
    if (fb && typeof fb.runAction === 'function') {
      return fb.runAction(btn, fn, opts);
    }
    return Promise.resolve().then(fn);
  }

  function pulseBtn(btn, kind, label, ms) {
    const fb = uiFeedback();
    if (fb && typeof fb.pulse === 'function') {
      fb.pulse(btn, kind, label, ms);
    }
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

  const SESSION_STORAGE_KEY = 'acdso.ui.session.v1';

  function readLocalSession() {
    try {
      const raw = localStorage.getItem(SESSION_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object') return parsed;
      }
    } catch (_) {}
    return {};
  }

  function writeLocalSession(patch) {
    const merged = Object.assign(readLocalSession(), patch || {}, { _updated_at: Date.now() / 1000 });
    try { localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(merged)); } catch (_) {}
    return merged;
  }

  let _serverSyncTimer = null;
  let _pendingServerPatch = {};

  function flushServerSession(useBeacon) {
    const payload = _pendingServerPatch;
    if (!payload || !Object.keys(payload).length) return;
    _pendingServerPatch = {};
    const bodyStr = JSON.stringify({ session: payload });
    if (useBeacon && typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function') {
      try {
        const blob = new Blob([bodyStr], { type: 'application/json' });
        navigator.sendBeacon('/api/ui-session', blob);
        return;
      } catch (_) {}
    }
    try {
      fetch('/api/ui-session', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: bodyStr,
        keepalive: Boolean(useBeacon),
      }).catch(() => {});
    } catch (_) {}
  }

  function persistSessionPatch(patch, immediate) {
    if (!patch || typeof patch !== 'object') return;
    writeLocalSession(patch);
    Object.assign(_pendingServerPatch, patch);
    if (_serverSyncTimer) {
      clearTimeout(_serverSyncTimer);
      _serverSyncTimer = null;
    }
    if (immediate) {
      flushServerSession(false);
    } else {
      _serverSyncTimer = setTimeout(() => {
        _serverSyncTimer = null;
        flushServerSession(false);
      }, 350);
    }
  }

  function fmtDuration(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) return h + 'h ' + m + 'm ' + rem + 's';
    if (m > 0) return m + 'm ' + rem + 's';
    return rem + 's';
  }

  const cliState = {
    activeWorkspace: 'workbench',
    candFilter: 'all',
    swarmTimer: null,
    logTimer: null,
    clockTimer: null,
    activeJobId: null,
    activeJobStatus: null,
    activeJobStartedMs: null,
    activeJobIsAutoresearch: false,
    activeSse: null,
    activePoll: null,
    activeCursor: 0,
    activeLogLines: [],
    entrypointsLoaded: false,
    lastActivity: null,
    lastActivityFetchedMs: 0,
    selectedArSessionId: null,
    selectedCandidateId: null,
    latestPromoted: [],
    restoringSession: false,
    daemonTransition: null,
    daemonTransitionStartedMs: 0,
    lastDaemon: null,
    lastComputeProfile: null,
    userTouchedCompute: false,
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
  const VALID_WORKSPACES = new Set(['workbench', 'swarm', 'candidates', 'autoresearch', 'cli']);

  function selectWorkspace(name, focusTab) {
    if (!VALID_WORKSPACES.has(name)) name = 'workbench';
    const tabs = Array.from(document.querySelectorAll('.ws-tab[role="tab"]'));
    const panels = Array.from(document.querySelectorAll('[data-workspace-panel]'));
    if (!tabs.length) return;

    cliState.activeWorkspace = name;
    if (!cliState.restoringSession) {
      persistSessionPatch({ activeWorkspace: name });
      try {
        const targetHash = '#tab=' + encodeURIComponent(name);
        if (globalScope.location && globalScope.location.hash !== targetHash && globalScope.history && typeof globalScope.history.replaceState === 'function') {
          globalScope.history.replaceState(null, '', targetHash);
        }
      } catch (_) {}
    }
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

  function isForegroundJobActive() {
    return cliState.activeJobStatus === 'running' || cliState.activeJobStatus === 'queued';
  }

  function isAutoresearchCommand(cmd) {
    const s = String(cmd || '').toLowerCase();
    return s.includes('acdso_autoresearch') || s.includes('--autoresearch');
  }

  function updateProgressPair(fillId, trackId, lblId, pctId, prog, status) {
    const fill = $(fillId);
    const lbl = $(lblId);
    const pct = $(pctId);
    const track = $(trackId);
    if (!fill || !lbl || !pct) return;
    const isRun = status === 'running' || status === 'queued';
    fill.classList.toggle('running', isRun);
    if (!prog) {
      if (status === 'finished') {
        fill.style.width = '100%';
        pct.textContent = '100%';
        lbl.textContent = 'Completed';
        if (track) track.setAttribute('aria-valuenow', '100');
      } else if (status === 'failed' || status === 'cancelled') {
        pct.textContent = status;
        lbl.textContent = status === 'cancelled' ? 'Stopped' : 'Failed';
      } else if (isRun) {
        fill.style.width = status === 'queued' ? '5%' : '12%';
        pct.textContent = status === 'queued' ? 'queued' : '12%';
        lbl.textContent = status === 'queued' ? 'Queued — waiting for active run...' : 'Running...';
        if (track) track.setAttribute('aria-valuenow', status === 'queued' ? '5' : '12');
      }
      return;
    }
    const p = Math.max(0, Math.min(100, Number(prog.percent || 0)));
    fill.style.width = p + '%';
    pct.textContent = p + '%';
    if (track) track.setAttribute('aria-valuenow', String(p));
    const detail = prog.detail ? (' — ' + prog.detail) : '';
    lbl.textContent = (prog.name || 'Running') + detail;
  }

  function setCliProgress(prog, status) {
    updateProgressPair('cliProgressFill', null, 'cliProgressLabel', 'cliProgressPct', prog, status);
    if (cliState.activeJobIsAutoresearch || cliState.activeWorkspace === 'autoresearch') {
      updateProgressPair('arProgressFill', 'arProgressTrack', 'arProgressLabel', 'arProgressPct', prog, status);
    }
  }

  function setCliBadges(status, rc, elapsed) {
    cliState.activeJobStatus = status || null;
    if (elapsed != null && (status === 'running' || status === 'queued')) {
      cliState.activeJobStartedMs = Date.now() - Math.max(0, Number(elapsed) * 1000);
    }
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
    const arPill = $('arJobStatus');
    if (arPill && (cliState.activeJobIsAutoresearch || !status || status === 'running' || status === 'queued')) {
      const isRun = status === 'running' || status === 'queued';
      if (!status) {
        arPill.className = 'live-pill stopped';
        arPill.textContent = 'IDLE';
      } else if (isRun) {
        arPill.className = 'live-pill running';
        arPill.innerHTML = '<span class="live-dot" aria-hidden="true"></span>' + esc(status.toUpperCase());
      } else {
        arPill.className = 'live-pill ' + (status === 'finished' ? 'finished' : 'failed');
        arPill.textContent = label.toUpperCase();
      }
    }
    const elapsedText = elapsed != null ? fmtDuration(elapsed) : '';
    const elEl = $('cliJobElapsed');
    if (elEl && elapsed != null) elEl.textContent = elapsedText + ' elapsed';
    const arEl = $('arJobElapsed');
    if (arEl && elapsed != null && (cliState.activeJobIsAutoresearch || status === 'running')) {
      arEl.textContent = elapsedText + ' elapsed';
    }
    const active = status === 'running' || status === 'queued';
    if ($('cliJobStopBtn')) $('cliJobStopBtn').disabled = !active;
    if ($('cliConsoleStopBtn')) $('cliConsoleStopBtn').disabled = !active;
    if ($('arJobStopBtn')) $('arJobStopBtn').disabled = !(active && cliState.activeJobIsAutoresearch);
  }

  function appendCliLog(lines) {
    if (!lines || !lines.length) return;
    let sawTrialLine = false;
    for (const ln of lines) {
      cliState.activeLogLines.push(ln);
      if (cliState.activeJobIsAutoresearch && /\[trial\s+\d+\s*\|/i.test(ln)) {
        sawTrialLine = true;
      }
    }
    if (cliState.activeLogLines.length > 1500) {
      cliState.activeLogLines = cliState.activeLogLines.slice(-1500);
    }
    const text = cliState.activeLogLines.join('\n');
    const targets = ['cliLiveLog', 'cliConsoleLog'];
    if (cliState.activeJobIsAutoresearch) targets.push('arLiveLog');
    for (const id of targets) {
      const pre = $(id);
      if (!pre) continue;
      pre.textContent = text;
      pre.scrollTop = pre.scrollHeight;
    }
    if (sawTrialLine && cliState.activeWorkspace === 'autoresearch') {
      loadAutoresearchSessions();
    }
  }

  function trackCliJob(jobId, command, opts) {
    const options = opts || {};
    teardownCliStream();
    cliState.activeJobId = jobId;
    cliState.activeCursor = 0;
    cliState.activeLogLines = [];
    cliState.activeJobStartedMs = Date.now();
    cliState.activeJobIsAutoresearch = Boolean(options.isAutoresearch || isAutoresearchCommand(command));
    persistSessionPatch({
      lastJobId: jobId,
      lastJobCommand: command || '',
      lastJobIsAutoresearch: cliState.activeJobIsAutoresearch,
    });
    if (command && $('cliConsoleCmd')) $('cliConsoleCmd').textContent = command;
    const logTargets = ['cliLiveLog', 'cliConsoleLog'];
    if (cliState.activeJobIsAutoresearch) logTargets.push('arLiveLog');
    for (const id of logTargets) {
      const pre = $(id);
      if (pre) pre.textContent = '';
    }
    setCliBadges('running', null, 0);
    setCliProgress(null, 'running');

    // Also keep main Workbench tab synced if user switches back to it
    if (!options.skipWorkbenchSync && typeof globalScope.startJobTracking === 'function') {
      try { globalScope.startJobTracking(jobId, command); } catch (_) {}
    }

    function finishJob(payload) {
      teardownCliStream();
      setCliBadges(payload.status, payload.returncode, payload.elapsed);
      setCliProgress(payload.progress, payload.status);
      loadSwarmStatus();
      loadSwarmLogs();
      if (cliState.activeWorkspace === 'candidates') loadCandidates();
      if (cliState.activeJobIsAutoresearch || cliState.activeWorkspace === 'autoresearch') {
        loadAutoresearchSessions();
      }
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
        if (d.command && !cliState.activeJobIsAutoresearch && isAutoresearchCommand(d.command)) {
          cliState.activeJobIsAutoresearch = true;
        }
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
            if (p.command && isAutoresearchCommand(p.command)) cliState.activeJobIsAutoresearch = true;
            if (p.command && $('cliConsoleCmd')) $('cliConsoleCmd').textContent = p.command;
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

  async function hydrateCompletedJob(jobId) {
    if (!jobId) return;
    const r = await apiJson('/api/job/' + encodeURIComponent(jobId) + '?cursor=0');
    if (!r.ok || !r.data) return;
    const d = r.data;
    cliState.activeJobId = d.job_id || jobId;
    cliState.activeJobIsAutoresearch = isAutoresearchCommand(d.command);
    cliState.activeLogLines = [];
    if (d.command && $('cliConsoleCmd')) $('cliConsoleCmd').textContent = d.command;
    if (d.status === 'running' || d.status === 'queued') {
      trackCliJob(cliState.activeJobId, d.command, { isAutoresearch: cliState.activeJobIsAutoresearch });
      return;
    }
    if (d.lines && d.lines.length) {
      appendCliLog(d.lines);
      cliState.activeCursor = typeof d.cursor === 'number' ? d.cursor : d.lines.length;
    }
    setCliBadges(d.status, d.returncode, d.elapsed);
    setCliProgress(d.progress, d.status);
  }

  async function stopActiveCliJob() {
    if (!cliState.activeJobId) return;
    const r = await apiJson('/api/job/' + encodeURIComponent(cliState.activeJobId) + '/stop', { method: 'POST' });
    if (!r.ok) {
      flashMsg('swarmMsg', 'Stop failed: ' + r.error, 'err');
    }
  }

  /* ── Live 24/7 Daemon Activity Banner & 1-Second Ticker ── */
  function renderLiveDaemonActivity(activity) {
    if (!activity || typeof activity !== 'object') return;
    cliState.lastActivity = activity;
    cliState.lastActivityFetchedMs = Date.now();

    const running = Boolean(activity.running);
    const pill = $('swarmDaemonLivePill');
    if (pill) {
      if (running) {
        pill.className = 'live-pill running';
        pill.innerHTML =
          '<span class="live-dot" aria-hidden="true"></span>RUNNING &bull; PID ' +
          esc(activity.pid || '?') +
          ' &bull; Cycle #' + esc(activity.current_cycle || 1);
      } else {
        pill.className = 'live-pill stopped';
        pill.textContent = 'STOPPED';
      }
    }

    const box = $('swarmLiveActivityBox');
    if (box) box.classList.toggle('is-running', running);

    const phaseEl = $('swarmActivityPhase');
    if (phaseEl) {
      phaseEl.innerHTML = running
        ? '<span class="run-spinner" aria-hidden="true"></span>' + esc(activity.current_phase || 'Running 24/7 discovery cycle')
        : esc(activity.current_phase || 'Daemon stopped — click Start 24/7 Daemon to resume');
    }

    const pct = running ? Math.max(8, Math.min(100, Number(activity.phase_percent || 15))) : 0;
    const fill = $('swarmActivityFill');
    const track = $('swarmActivityTrack');
    if (fill) {
      fill.style.width = pct + '%';
      fill.classList.toggle('running', running);
    }
    if (track) track.setAttribute('aria-valuenow', String(pct));

    const chipsEl = $('swarmActiveTargets');
    if (chipsEl) {
      const targets = Array.isArray(activity.active_targets) ? activity.active_targets : [];
      if (!running || !targets.length) {
        chipsEl.innerHTML = running
          ? '<span class="target-chip scanning">Tracks: ' + esc((activity.tracks || ['astro']).join(', ')) + '</span>'
          : '';
      } else {
        const stageLabels = {
          scanning: 'scanning',
          deep_vetting: 'deep-vet',
          done: 'done',
          vetted: 'vetted',
          promoted: 'FOUND!',
        };
        chipsEl.innerHTML = targets.map((t) => {
          const st = String(t.stage || 'scanning');
          const sec = t.sector ? (' · S' + esc(t.sector)) : '';
          return '<span class="target-chip ' + esc(st) + '">TIC ' + esc(t.tic_id) + sec + ' (' + esc(stageLabels[st] || st) + ')</span>';
        }).join('');
      }
    }

    const termMeta = $('swarmTerminalMeta');
    if (termMeta) {
      const kb = activity.log_size_bytes ? (Number(activity.log_size_bytes) / 1024).toFixed(1) + ' KB' : '';
      termMeta.textContent = running
        ? ('swarm_daemon.log · LIVE' + (kb ? ' · ' + kb : ''))
        : ('swarm_daemon.log · stopped' + (kb ? ' · ' + kb : ''));
    }

    // Mirror 24/7 daemon running status into the top progress bar whenever no foreground job is running,
    // so Tab 2 never misleadingly displays "0% Idle" while the 24/7 hunter is actively scanning.
    if (!isForegroundJobActive() && running) {
      const topFill = $('cliProgressFill');
      const topLbl = $('cliProgressLabel');
      const topPct = $('cliProgressPct');
      const topStatus = $('cliJobStatus');
      if (topFill) {
        topFill.style.width = pct + '%';
        topFill.classList.add('running');
      }
      if (topLbl) {
        topLbl.textContent = '24/7 Daemon Active — Cycle #' + (activity.current_cycle || 1) + ' · ' + (activity.current_phase || 'Running');
      }
      if (topPct) topPct.textContent = pct + '%';
      if (topStatus) {
        topStatus.style.display = 'inline-block';
        topStatus.className = 'status running';
        topStatus.textContent = '24/7 running';
      }
    }

    tickLiveClocks();
  }

  function tickLiveClocks() {
    const nowMs = Date.now();
    const act = cliState.lastActivity;
    const clockEl = $('swarmActivityClock');
    if (clockEl && act) {
      const deltaSec = Math.max(0, (nowMs - cliState.lastActivityFetchedMs) / 1000);
      if (act.running) {
        const cycSec = (Number(act.cycle_elapsed_sec || 0)) + deltaSec;
        const ageSec = act.log_age_sec != null ? (Number(act.log_age_sec) + deltaSec) : null;
        const parts = ['Cycle #' + (act.current_cycle || 1), fmtDuration(cycSec) + ' elapsed'];
        if (ageSec != null) parts.push('last log ' + fmtDuration(ageSec) + ' ago');
        clockEl.textContent = parts.join(' · ');
        clockEl.classList.toggle('stale', ageSec != null && ageSec > 360);
        if (!isForegroundJobActive() && $('cliJobElapsed')) {
          $('cliJobElapsed').textContent = fmtDuration(cycSec) + ' (cycle)';
        }
      } else {
        const ageStr = act.log_age_sec != null ? ('last log ' + fmtDuration(act.log_age_sec) + ' ago') : 'stopped';
        clockEl.textContent = 'Cycles completed: ' + (act.cycles_completed || 0) + ' · ' + ageStr;
        clockEl.classList.remove('stale');
      }
    }

    if (isForegroundJobActive() && cliState.activeJobStartedMs != null) {
      const elSec = Math.max(0, (nowMs - cliState.activeJobStartedMs) / 1000);
      const txt = fmtDuration(elSec) + ' elapsed';
      if ($('cliJobElapsed')) $('cliJobElapsed').textContent = txt;
      if (cliState.activeJobIsAutoresearch && $('arJobElapsed')) $('arJobElapsed').textContent = txt;
    }

    if (cliState.daemonTransition && cliState.daemonTransitionStartedMs > 0) {
      const trSec = Math.max(0, Math.floor((nowMs - cliState.daemonTransitionStartedMs) / 1000));
      const box = $('swarmActionStatus');
      if (box) {
        const verb = cliState.daemonTransition === 'stopping'
          ? 'Stopping 24/7 daemon gracefully (writes stop.flag, waits up to 15s)… '
          : 'Starting detached 24/7 planet-hunting daemon… ';
        box.innerHTML =
          '<progress aria-label="' + esc(cliState.daemonTransition) + '" class="loading-spinner"></progress>' +
          '<span>' + esc(verb + trSec + 's') + '</span>';
      }
    }
  }

  function renderDaemonControlState(daemon, activity) {
    const running = Boolean(daemon && daemon.running);
    const pid = daemon && daemon.pid ? daemon.pid : null;
    const tr = cliState.daemonTransition;
    const pill = $('swarmControlStatePill');
    const startBtn = $('swarmStartBtn');
    const stopBtn = $('swarmStopBtn');
    const actionBox = $('swarmActionStatus');

    if (tr === 'starting') {
      if (pill) {
        pill.className = 'live-pill transitioning';
        pill.innerHTML = '<progress aria-label="Starting daemon" class="loading-spinner"></progress>STARTING&hellip;';
      }
      if (startBtn) {
        startBtn.setAttribute('aria-disabled', 'true');
        startBtn.setAttribute('aria-busy', 'true');
        startBtn.classList.remove('is-active-state');
        startBtn.innerHTML = '<progress aria-label="Starting" class="loading-spinner"></progress>Starting&hellip;';
      }
      if (stopBtn) {
        stopBtn.setAttribute('aria-disabled', 'true');
        stopBtn.setAttribute('aria-busy', 'false');
        stopBtn.textContent = 'Stop Daemon';
      }
      if (actionBox) {
        actionBox.className = 'daemon-action-status is-transitioning';
        actionBox.innerHTML = '<progress aria-label="Starting daemon" class="loading-spinner"></progress><span>Starting detached 24/7 planet-hunting daemon&hellip;</span>';
      }
      return;
    }

    if (tr === 'stopping') {
      if (pill) {
        pill.className = 'live-pill transitioning';
        pill.innerHTML = '<progress aria-label="Stopping daemon" class="loading-spinner"></progress>STOPPING&hellip;';
      }
      if (startBtn) {
        startBtn.setAttribute('aria-disabled', 'true');
        startBtn.setAttribute('aria-busy', 'false');
        startBtn.classList.remove('is-active-state');
        startBtn.textContent = 'Start 24/7 Daemon';
      }
      if (stopBtn) {
        stopBtn.setAttribute('aria-disabled', 'true');
        stopBtn.setAttribute('aria-busy', 'true');
        stopBtn.innerHTML = '<progress aria-label="Stopping" class="loading-spinner"></progress>Stopping&hellip;';
      }
      if (actionBox) {
        actionBox.className = 'daemon-action-status is-transitioning';
        actionBox.innerHTML = '<progress aria-label="Stopping daemon" class="loading-spinner"></progress><span>Stopping 24/7 daemon gracefully (writes stop.flag, waits up to 15s)&hellip;</span>';
      }
      return;
    }

    if (running) {
      const cyc = activity && activity.current_cycle ? (' &bull; Cycle #' + esc(activity.current_cycle)) : '';
      if (pill) {
        pill.className = 'live-pill running';
        pill.innerHTML = '<span class="live-dot" aria-hidden="true"></span>RUNNING &bull; PID ' + esc(pid || '?') + cyc;
      }
      if (startBtn) {
        startBtn.setAttribute('aria-disabled', 'true');
        startBtn.setAttribute('aria-busy', 'false');
        startBtn.classList.add('is-active-state');
        startBtn.innerHTML = '<span class="live-dot" aria-hidden="true"></span>Running (PID ' + esc(pid || '?') + ')';
      }
      if (stopBtn) {
        stopBtn.setAttribute('aria-disabled', 'false');
        stopBtn.setAttribute('aria-busy', 'false');
        stopBtn.textContent = 'Stop Daemon';
      }
      if (actionBox) {
        const tracksTxt = (daemon && daemon.state && Array.isArray(daemon.state.tracks) && daemon.state.tracks.length)
          ? daemon.state.tracks.join(', ')
          : 'astro, sentinel';
        actionBox.className = 'daemon-action-status is-running';
        actionBox.innerHTML =
          '<span class="live-dot" aria-hidden="true"></span>' +
          '<span><strong>Active</strong> &mdash; PID ' + esc(pid || '?') + ' (' + esc(tracksTxt) + '). Click <strong>Stop Daemon</strong> to shut down cleanly.</span>';
      }
    } else {
      if (pill) {
        pill.className = 'live-pill stopped-clear';
        pill.innerHTML = '<span class="stopped-dot" aria-hidden="true"></span>STOPPED';
      }
      if (startBtn) {
        startBtn.setAttribute('aria-disabled', 'false');
        startBtn.setAttribute('aria-busy', 'false');
        startBtn.classList.remove('is-active-state');
        startBtn.textContent = 'Start 24/7 Daemon';
      }
      if (stopBtn) {
        stopBtn.setAttribute('aria-disabled', 'true');
        stopBtn.setAttribute('aria-busy', 'false');
        stopBtn.textContent = 'Stopped';
      }
      if (actionBox) {
        actionBox.className = 'daemon-action-status is-stopped';
        actionBox.innerHTML =
          '<span class="stopped-dot" aria-hidden="true"></span>' +
          '<span><strong>Stopped</strong> &mdash; 24/7 daemon is not running. Click <strong>Start 24/7 Daemon</strong> to begin hunting.</span>';
      }
    }
  }

  function renderComputeProfile(profile, forceApply) {
    if (!profile || typeof profile !== 'object') return;
    cliState.lastComputeProfile = profile;
    const txt = $('swarmComputeText');
    if (txt) {
      const freeGb = fmtNum(profile.free_ram_gb, 1);
      const totGb = fmtNum(profile.total_ram_gb, 0);
      const cpus = profile.cpu_count != null ? profile.cpu_count : '?';
      const recB = profile.recommended_astro_batch || 4;
      const recW = profile.recommended_astro_workers || 4;
      txt.innerHTML =
        '<strong>Auto-Calibrated Hardware:</strong> ' +
        esc(freeGb) + ' GB free / ' + esc(totGb) + ' GB RAM &middot; ' + esc(cpus) +
        ' CPUs &rarr; recommended <strong>' + esc(recB) + ' stars &times; ' + esc(recW) + ' workers</strong>';
    }
    if (forceApply || !cliState.userTouchedCompute) {
      const bEl = $('swarmBatch');
      const wEl = $('swarmWorkers');
      if (bEl && profile.recommended_astro_batch) bEl.value = String(profile.recommended_astro_batch);
      if (wEl && profile.recommended_astro_workers) wEl.value = String(profile.recommended_astro_workers);
      if (forceApply && !cliState.restoringSession) {
        cliState.userTouchedCompute = true;
        persistSessionPatch({ cliControls: snapshotControlValues() });
      }
    }
  }

  function ensureClockTicker() {
    if (cliState.clockTimer) return;
    cliState.clockTimer = setInterval(tickLiveClocks, 1000);
  }

  /* ── 24/7 Swarm Status, Control & Live Log Tail ── */
  async function loadSwarmStatus() {
    const r = await apiJson(withRoot('/api/swarm/status'));
    const hdr = $('headerSwarmBadge');
    if (!r.ok || !r.data) {
      if (hdr) {
        hdr.textContent = r.status === 0 ? 'Swarm: reconnecting…' : 'Swarm: offline';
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
    const kv = bb.kv || bb.kv_state || {};
    const disk = kv.sentinel_disk_status || {};

    if (d.activity) {
      renderLiveDaemonActivity(d.activity);
    }
    cliState.lastDaemon = daemon;
    renderDaemonControlState(daemon, d.activity || null);
    if (d.compute_profile) {
      renderComputeProfile(d.compute_profile, false);
    }

    const running = Boolean(daemon.running);
    const audited = Number(astro.candidates_audited || 0);
    const promoted = Number(astro.candidates_promoted || 0);
    const novel = Number(astro.novel_promoted || 0);
    const nextSec = astro.next_tess_sector != null ? astro.next_tess_sector : '?';
    const latestProm = Array.isArray(d.latest_promoted) ? d.latest_promoted : [];
    cliState.latestPromoted = latestProm;

    // Persistent flashing-green discovery alerts across header, Candidates tab, KPI tile & Swarm log card
    const alertBtn = $('headerDiscoveryAlert');
    if (alertBtn) {
      if (promoted > 0) {
        alertBtn.style.display = 'inline-flex';
        const label = novel > 0
          ? ('FOUND: ' + novel + ' NOVEL (' + promoted + ' PROMOTED)')
          : ('FOUND: ' + promoted + ' PROMOTED');
        alertBtn.innerHTML = '<span class="found-beacon-dot" aria-hidden="true"></span>' + esc(label);
      } else {
        alertBtn.style.display = 'none';
      }
    }

    const tabBadge = $('candTabBadge');
    if (tabBadge) {
      if (promoted > 0) {
        tabBadge.style.display = 'inline-flex';
        tabBadge.innerHTML = '<span class="found-beacon-dot" aria-hidden="true" style="inline-size:7px;block-size:7px"></span>' + esc(promoted);
      } else {
        tabBadge.style.display = 'none';
      }
    }

    const promTile = $('kpiPromotedTile');
    if (promTile) {
      promTile.classList.toggle('discovery-found-flash', promoted > 0);
    }

    const discBanner = $('swarmDiscoveryBanner');
    const discText = $('swarmDiscoveryText');
    if (discBanner && discText) {
      if (promoted > 0) {
        discBanner.style.display = 'flex';
        const topNovel = latestProm.find((c) => String(c.novelty_status || '') === 'NOVEL_CANDIDATE') || latestProm[0];
        const headline = novel > 0
          ? ('DISCOVERY FOUND: ' + novel + ' NOVEL candidate' + (novel === 1 ? '' : 's') + ' (' + promoted + ' total promoted)')
          : ('DISCOVERY FOUND: ' + promoted + ' promoted exoplanet candidate' + (promoted === 1 ? '' : 's'));
        const detail = topNovel
          ? ('Latest: ' + (topNovel.target_name || ('TIC ' + topNovel.tic_id)) +
             ' (TIC ' + topNovel.tic_id + ') · P=' + fmtNum(topNovel.period_days, 4) +
             'd · Depth=' + fmtNum(topNovel.depth_ppm, 0) + 'ppm · SNR=' + fmtNum(topNovel.snr, 1) +
             ' · ' + (topNovel.novelty_status || 'PROMOTED'))
          : 'Open Exoplanet Candidates & Deep-Vet to inspect full Gate 0–2 audits.';
        discText.innerHTML = esc(headline) + '<span class="discovery-alert-sub">' + esc(detail) + '</span>';
      } else {
        discBanner.style.display = 'none';
      }
    }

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

    // Periodic synthetic canary calibration status (strictly quarantined from real discoveries)
    const canary = d.canary || kv.sentinel_canary_status || null;
    const cBadge = $('swarmCanaryBadge');
    const cSum = $('swarmCanarySummary');
    const cChips = $('swarmCanaryChips');
    if (cBadge && cSum && cChips) {
      if (canary && typeof canary === 'object') {
        const ok = Boolean(canary.all_passed);
        const passedN = Number(canary.passed_cases || 0);
        const totalN = Number(canary.total_cases || 0);
        const tpr = Math.round(Number(canary.true_positive_rate || 0) * 100);
        const fpr = Math.round(Number(canary.false_positive_rate || 0) * 100);
        cBadge.className = 'live-pill ' + (ok ? 'running' : 'failed');
        cBadge.innerHTML = ok
          ? ('<span class="live-dot" aria-hidden="true"></span>PASS ' + esc(passedN) + '/' + esc(totalN) + ' &bull; TPR ' + esc(tpr) + '% &bull; FPR ' + esc(fpr) + '%')
          : ('DRIFT ALERT ' + esc(passedN) + '/' + esc(totalN) + ' &bull; FPR ' + esc(fpr) + '%');
        const tsStr = canary.timestamp_utc ? String(canary.timestamp_utc).replace('T', ' ').slice(0, 19) + ' UTC' : '-';
        cSum.textContent =
          'Last quarantined calibration: ' + tsStr +
          ' (seed=' + (canary.seed != null ? canary.seed : '?') + ', ' + fmtNum(canary.elapsed_sec, 1) + 's) · Auto-runs every 30 min · Zero writes to real candidates.';
        const cases = Array.isArray(canary.cases) ? canary.cases : [];
        cChips.innerHTML = cases.map((cs) => {
          const grp = cs.control_group === 'positive' ? 'POS' : 'NEG';
          const cls = cs.case_passed ? 'done' : 'scanning';
          const st = cs.case_passed ? 'PASS' : 'FAIL';
          return '<span class="target-chip ' + cls + '" style="' + (cs.case_passed ? '' : 'border-color:var(--err);color:var(--err);background:rgba(244,63,94,.14)') + '">' +
            esc(grp) + ' · ' + esc(String(cs.case_id || '').replace(/^(pos|neg)_/, '')) + ': ' + st + '</span>';
        }).join('');
      } else {
        cBadge.className = 'live-pill stopped';
        cBadge.textContent = 'Scheduled (30m)';
        cChips.innerHTML = '';
      }
    }

    // Multi-computer SQLite clean, dedupe & GitHub fleet sync status
    const syncInfo = d.findings_sync || kv.last_findings_sync_status || null;
    const sBadge = $('swarmSyncBadge');
    const sSum = $('swarmSyncSummary');
    const sChips = $('swarmSyncChips');
    if (sBadge && sSum && sChips) {
      if (syncInfo && typeof syncInfo === 'object') {
        const ok = Boolean(syncInfo.ok);
        const fleet = syncInfo.fleet || {};
        const nNodes = Number(fleet.node_count || 1);
        const nVer = Number(fleet.verified_promoted_count || 0);
        const nAud = Number(fleet.global_audited_tic_count || 0);
        sBadge.className = 'live-pill ' + (ok ? 'running' : 'failed');
        sBadge.innerHTML = ok
          ? ('<span class="live-dot" aria-hidden="true"></span>SYNCED &bull; ' + esc(nNodes) + ' PC' + (nNodes === 1 ? '' : 's') + ' &bull; ' + esc(nAud) + ' TICs')
          : 'SYNC ERROR';
        const tsStr = syncInfo.synced_at_utc ? String(syncInfo.synced_at_utc).replace('T', ' ').slice(0, 19) + ' UTC' : '-';
        const shaShort = syncInfo.commit_sha ? String(syncInfo.commit_sha).slice(0, 7) : '-';
        const ghUrl = syncInfo.github_catalog_url || '';
        const ghHtml = ghUrl
          ? (' &middot; <a href="' + esc(ghUrl) + '" target="_blank" rel="noopener noreferrer" style="color:var(--accent)">View Catalog on GitHub</a>')
          : '';
        sSum.innerHTML =
          'Last sync: <strong>' + esc(tsStr) + '</strong> &middot; Node: <code class="inline">' + esc(syncInfo.node_id || '?') +
          '</code> &middot; Verified: <strong>' + esc(nVer) + '</strong> &middot; Commit: <code class="inline">' + esc(shaShort) + '</code>' + ghHtml;
        const nodesList = Array.isArray(fleet.nodes) ? fleet.nodes : [];
        sChips.innerHTML = nodesList.map((nd) =>
          '<span class="target-chip done">' + esc(nd.node_id || nd.hostname || 'node') +
          ': ' + esc(nd.audited_tic_count || 0) + ' audited · ' + esc(nd.promoted_count || 0) + ' prom</span>'
        ).join('');
      } else {
        sBadge.className = 'live-pill stopped';
        sBadge.textContent = 'Auto (15m)';
        sChips.innerHTML = '';
      }
    }

    // Lean 4 Formal Vetting Engine status
    const leanInfo = d.lean_astro_certifier || null;
    const lBadge = $('swarmLeanBadge');
    const lSum = $('swarmLeanSummary');
    if (lBadge && lSum && leanInfo && typeof leanInfo === 'object') {
      if (leanInfo.fresh && leanInfo.binary_available) {
        lBadge.className = 'live-pill running';
        lBadge.innerHTML = '<span class="live-dot" aria-hidden="true"></span>LEAN 4 CERTIFIED';
        const sha7 = leanInfo.binary_sha256 ? String(leanInfo.binary_sha256).slice(0, 7) : '-';
        lSum.innerHTML =
          'Native <code class="inline">acdso_astro_cert</code> binary verified (zero <code class="inline">sorry</code>) &middot; Toolchain: <code class="inline">' +
          esc(leanInfo.pinned_toolchain || 'v4.36.0') + '</code> &middot; SHA: <code class="inline">' + esc(sha7) + '</code>.';
      } else if (leanInfo.blocked_by_os_policy) {
        lBadge.className = 'live-pill stopped';
        lBadge.textContent = 'OS POLICY BLOCKED (MIRROR)';
        lSum.innerHTML =
          'Windows Application Control blocked <code class="inline">lake.exe</code> (<code class="inline">WinError 4551</code>) on this PC. Running 1-to-1 Lean-proven integer mirror locally while Linux/CI/other PCs run the compiled binary.';
      } else if (leanInfo.lake_available) {
        lBadge.className = 'live-pill stopped';
        lBadge.textContent = 'LAKE READY (BUILD NEEDED)';
        lSum.innerHTML =
          'Lean 4 &amp; <code class="inline">lake</code> detected (<code class="inline">' + esc(leanInfo.pinned_toolchain || 'v4.36.0') +
          '</code>). Click <strong>Provision &amp; Build Lean 4</strong> to compile <code class="inline">acdso_astro_cert</code>.';
      } else {
        lBadge.className = 'live-pill stopped';
        lBadge.textContent = 'NEEDS PROVISION';
        lSum.innerHTML =
          'Lean 4 / <code class="inline">lake</code> not installed on this computer yet. Click <strong>Provision &amp; Build Lean 4</strong> to auto-install user-local (<code class="inline">--no-modify-path</code>) and build <code class="inline">acdso_astro_cert</code>.';
      }
    }
  }

  async function loadSwarmLogs() {
    const pre = $('swarmDaemonLog');
    if (!pre) return;
    const sel = $('swarmLogLines');
    const nLines = sel ? Number(sel.value || 120) : 120;
    const r = await apiJson(withRoot('/api/swarm/logs?lines=' + encodeURIComponent(nLines)));
    if (!r.ok || !r.data) {
      const termMeta = $('swarmTerminalMeta');
      const hasExisting = pre.textContent && !pre.textContent.startsWith('Loading') && !pre.textContent.startsWith('Could not read');
      if (r.status === 0 && hasExisting) {
        if (termMeta) termMeta.textContent = 'swarm_daemon.log · reconnecting…';
        return;
      }
      pre.textContent = 'Could not read swarm_daemon.log: ' + (r.error || 'unknown error');
      return;
    }
    if (r.data.activity) {
      renderLiveDaemonActivity(r.data.activity);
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
      tbody.innerHTML = '<tr><td colspan="16" class="hint">Failed to load candidates: ' + esc(r.error) + '</td></tr>';
      return;
    }
    const items = r.data.candidates || [];
    if (!items.length) {
      tbody.innerHTML = '<tr><td colspan="16" class="hint">No candidates match the current filter.</td></tr>';
      return;
    }
    tbody.innerHTML = items.map((c) => {
      const g0 = '<span class="gate-badge ' + (c.gate0_pass ? 'pass' : 'fail') + '">G0</span>';
      const g1 = '<span class="gate-badge ' + (c.gate1_pass ? 'pass' : 'fail') + '">G1</span>';
      const g2 = '<span class="gate-badge ' + (c.gate2_pass ? 'pass' : 'fail') + '">G2</span>';
      const isNovel = Boolean(c.promoted && String(c.novelty_status || '') === 'NOVEL_CANDIDATE');
      const statusBadge = c.promoted
        ? '<span class="gate-badge found-flash ' + (isNovel ? 'novel' : 'pass') + '"><span class="found-beacon-dot" aria-hidden="true" style="inline-size:7px;block-size:7px;margin-inline-end:4px;vertical-align:middle"></span>PROMOTED &bull; ' + esc(c.novelty_status || 'PASS') + '</span>'
        : '<span class="gate-badge fail">REJECTED</span>';
      const rowCls = c.promoted ? (' class="row-found-flash ' + (isNovel ? 'row-novel' : 'row-promoted') + '"') : '';
      const dispReasons = Array.isArray(c.display_reasons) && c.display_reasons.length
        ? c.display_reasons
        : (c.failure_reasons || []);
      const reason = c.promoted
        ? esc(c.exofop_match || c.novelty_status || 'PASS')
        : esc(dispReasons.slice(0, 3).join(', ') || c.novelty_status || '-');
      const secText = Array.isArray(c.sectors_stitched) && c.sectors_stitched.length
        ? c.sectors_stitched.join(',')
        : (c.sector != null ? String(c.sector) : '-');

      // Highlight depth, stellar radius, RUWE, implied planet radius, and LC/TPF centroid sigma directly in table
      const depthVal = c.depth_ppm != null ? Number(c.depth_ppm) : null;
      const depthHtml = depthVal != null && depthVal > 50000
        ? '<span class="metric-flag err" title="Exceeds 50,000 ppm planetary ceiling">' + esc(fmtNum(depthVal, 0)) + '</span>'
        : esc(fmtNum(depthVal, 0));

      const tmagHtml = esc(fmtNum(c.tmag, 2));

      const rstarVal = c.stellar_radius_rsun != null ? Number(c.stellar_radius_rsun) : null;
      const rstarHtml = rstarVal == null
        ? '<span class="hint">&mdash;</span>'
        : (rstarVal > 2.0
            ? '<span class="metric-flag warn" title="Evolved / giant star (R* > 2.0 Rsun)">' + esc(fmtNum(rstarVal, 2)) + '</span>'
            : esc(fmtNum(rstarVal, 2)));

      const ruweVal = c.gaia_ruwe != null ? Number(c.gaia_ruwe) : null;
      const ruweHtml = ruweVal == null
        ? '<span class="hint">&mdash;</span>'
        : (ruweVal > 2.5
            ? '<span class="metric-flag err" title="Astrometric binary (Gaia RUWE > 2.5)">' + esc(fmtNum(ruweVal, 2)) + '</span>'
            : (ruweVal > 1.4
                ? '<span class="metric-flag warn" title="Elevated Gaia RUWE (> 1.4)">' + esc(fmtNum(ruweVal, 2)) + '</span>'
                : esc(fmtNum(ruweVal, 2))));

      const rpRe = c.implied_rp_rearth != null ? Number(c.implied_rp_rearth) : null;
      const rpRj = c.implied_rp_rjup != null ? Number(c.implied_rp_rjup) : null;
      let rpHtml = '<span class="hint">&mdash;</span>';
      if (rpRj != null && rpRj > 2.2) {
        rpHtml = '<span class="metric-flag err" title="Companion radius > 2.2 Rjup (stellar EB)">' + esc(fmtNum(rpRj, 2)) + ' R<sub>J</sub></span>';
      } else if (rpRe != null && rpRe >= 10.0 && rpRj != null) {
        rpHtml = esc(fmtNum(rpRj, 2)) + ' R<sub>J</sub>';
      } else if (rpRe != null) {
        rpHtml = esc(fmtNum(rpRe, 2)) + ' R<sub>&oplus;</sub>';
      }

      const lcSig = c.centroid_sigma != null ? Number(c.centroid_sigma) : null;
      const tpfSig = c.tpf_centroid_sigma != null ? Number(c.tpf_centroid_sigma) : null;
      const lcPart = lcSig == null
        ? '<span class="hint">&mdash;</span>'
        : (lcSig >= 3.0
            ? '<span class="metric-flag err" title="Light-curve centroid shift >= 3 sigma">' + esc(fmtNum(lcSig, 2)) + '&sigma;</span>'
            : esc(fmtNum(lcSig, 2)) + '&sigma;');
      const tpfPart = tpfSig == null
        ? (c.tpf_skipped_pre_gate_failed
            ? '<span class="hint" title="TPF skipped because Gate 0/1 already rejected this target">skipped</span>'
            : '<span class="metric-flag warn" title="TPF difference-image centroid missing / unverified">missing</span>')
        : (tpfSig >= 3.0 || c.tpf_off_target_centroid_flag
            ? '<span class="metric-flag err" title="TPF difference image off-target NEB">' + esc(fmtNum(tpfSig, 2)) + '&sigma;</span>'
            : '<span class="metric-flag ok" title="TPF difference image verified on-target">' + esc(fmtNum(tpfSig, 2)) + '&sigma;</span>');
      const centHtml = lcPart + ' / ' + tpfPart;

      return '<tr' + rowCls + '>' +
        '<th scope="row">' + esc(c.tic_id) + '</th>' +
        '<td>' + esc(c.target_name || ('TIC ' + c.tic_id)) + '</td>' +
        '<td>' + esc(secText) + '</td>' +
        '<td>' + fmtNum(c.period_days, 4) + '</td>' +
        '<td>' + depthHtml + '</td>' +
        '<td>' + fmtNum(c.snr, 1) + '</td>' +
        '<td>' + esc(c.n_transits != null ? c.n_transits : '-') + '</td>' +
        '<td>' + tmagHtml + '</td>' +
        '<td>' + rstarHtml + '</td>' +
        '<td>' + ruweHtml + '</td>' +
        '<td>' + rpHtml + '</td>' +
        '<td>' + centHtml + '</td>' +
        '<td>' + g0 + g1 + g2 + '</td>' +
        '<td>' + statusBadge + '</td>' +
        '<td>' + reason + '</td>' +
        '<td>' +
          '<button type="button" class="sm inspect-cand-btn" data-cid="' + esc(c.id) + '">Audit</button> ' +
          '<button type="button" class="sm print-cand-btn" data-cid="' + esc(c.id) + '" title="Print Observatory Audit Dossier">Print</button> ' +
          '<button type="button" class="sm deep-vet-row-btn" data-tic="' + esc(c.tic_id) + '">Deep-Vet</button>' +
        '</td>' +
        '</tr>';
    }).join('');

    tbody.querySelectorAll('.inspect-cand-btn').forEach((btn) => {
      btn.addEventListener('click', () => runBtnAction(
        btn,
        () => inspectCandidate(btn.dataset.cid),
        { busyLabel: 'Loading…', doneLabel: 'Opened', okToast: 'Loaded observatory audit for candidate #' + (btn.dataset.cid || '') + '.' }
      ));
    });
    tbody.querySelectorAll('.print-cand-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.dataset.cid;
        if (!cid) return;
        const url = withRoot('/api/print/candidate/' + encodeURIComponent(cid) + '?autoprint=1');
        if (typeof globalScope.open === 'function') globalScope.open(url, '_blank', 'noopener');
        pulseBtn(btn, 'ok', 'Opened', 1000);
        const fb = uiFeedback();
        if (fb) fb.toast('Opened printable Observatory Audit for candidate #' + cid + '.', 'ok', { triggerEl: btn });
      });
    });
    tbody.querySelectorAll('.deep-vet-row-btn').forEach((btn) => {
      btn.addEventListener('click', () => runBtnAction(
        btn,
        () => launchDeepVet(btn.dataset.tic),
        { busyLabel: 'Launching…', doneLabel: 'Launched' }
      ));
    });
  }

  async function inspectCandidate(candidateId) {
    cliState.selectedCandidateId = candidateId;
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
      const vetObj = (c.audit && c.audit.vetting) || {};
      const leanCert = vetObj.lean_formal_certificate || {};
      const leanTxt = leanCert.verification_mode === 'lean4_compiled_binary'
        ? ('Lean 4=' + (leanCert.lean_certified ? 'CERTIFIED' : 'REJECTED'))
        : (leanCert.verification_mode === 'python_mirror_fallback'
            ? 'Lean 4=Mirror Fallback'
            : 'Lean 4=-');
      const tpfSkipped = Boolean(pkt.tpf_skipped_pre_gate_failed) || (
        pkt.tpf_centroid_sigma == null && (!c.gate0_pass || !c.gate1_pass) && !pkt.deep_vetting_warning
      );
      const tpfTxt = pkt.tpf_centroid_sigma != null
        ? ('TPF=' + fmtNum(pkt.tpf_centroid_sigma, 2) + ' sigma')
        : (tpfSkipped ? 'TPF=Skipped (G0/G1 fail)' : 'TPF=MISSING (unverified)');
      const rpTxt = pkt.implied_rp_rearth != null
        ? ('Rp=' + fmtNum(pkt.implied_rp_rearth, 2) + ' Re' + (pkt.implied_rp_rjup != null ? (' (' + fmtNum(pkt.implied_rp_rjup, 2) + ' Rj)') : ''))
        : 'Rp=-';
      const pills = [
        'TIC ' + c.tic_id,
        'P=' + fmtNum(c.period_days, 4) + 'd',
        'Depth=' + fmtNum(c.depth_ppm, 0) + 'ppm',
        'SNR=' + fmtNum(c.snr, 1),
        'Tmag=' + fmtNum(pkt.tmag, 2),
        'R*=' + fmtNum(pkt.stellar_radius_rsun, 2) + ' Rsun',
        'RUWE=' + fmtNum(pkt.gaia_ruwe, 3),
        rpTxt,
        'LC Centroid=' + fmtNum(c.centroid_sigma, 2) + ' sigma',
        tpfTxt,
        leanTxt,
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
          presetsRow.querySelectorAll('.cli-preset-btn').forEach((b) => b.classList.remove('preset-selected'));
          btn.classList.add('preset-selected');
          sel.value = pr.entrypoint;
          if ($('cliArgsInput')) $('cliArgsInput').value = pr.args;
          if ($('cliConsoleCmd')) $('cliConsoleCmd').textContent = 'python ' + pr.entrypoint + (pr.args ? (' ' + pr.args) : '');
          pulseBtn(btn, 'ok', null, 900);
          flashMsg('cliMsg', 'Loaded preset "' + pr.label + '" — click Run CLI Command to execute.', 'ok');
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
    tbody.innerHTML = sessions.map((s) => {
      const hasKeeps = Number(s.keeps_count || 0) > 0;
      return (
        '<tr class="ar-session-row' + (hasKeeps ? ' row-found-flash' : '') + '" data-session-id="' + esc(s.session_id) + '" style="cursor:pointer">' +
        '<th><button type="button" class="sm ar-inspect-btn" data-session-id="' + esc(s.session_id) + '">' + esc(s.session_id) + '</button></th>' +
        '<td>' + esc(s.domain) + '</td>' +
        '<td>' + esc(s.ratchet_mode) + '</td>' +
        '<td>' + fmtNum(s.best_metric, 5) + ' <span class="hint">(' + esc(s.metric_name || '') + ')</span></td>' +
        '<td>' + esc(s.trials_completed || 0) + ' (<span class="' + (hasKeeps ? 'gate-badge found-flash' : '') + '">' + esc(s.keeps_count || 0) + ' kept</span>)</td>' +
        '<td><span class="pill">' + esc(s.status) + '</span></td>' +
        '</tr>'
      );
    }).join('');
    tbody.querySelectorAll('.ar-inspect-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        tbody.querySelectorAll('.ar-inspect-btn').forEach((b) => b.classList.remove('preset-selected'));
        btn.classList.add('preset-selected');
        runBtnAction(
          btn,
          () => loadAutoresearchDetail(btn.dataset.sessionId || ''),
          { busyLabel: 'Loading…', okToast: 'Loaded trial ledger for ' + (btn.dataset.sessionId || 'session') + '.' }
        );
      });
    });
    const wanted = cliState.selectedArSessionId && sessions.some((s) => s.session_id === cliState.selectedArSessionId)
      ? cliState.selectedArSessionId
      : (sessions[0] && sessions[0].session_id);
    if (wanted) {
      loadAutoresearchDetail(wanted);
    }
  }

  async function loadAutoresearchDetail(sessionId) {
    if (!sessionId) return;
    cliState.selectedArSessionId = sessionId;
    if (!cliState.restoringSession) {
      persistSessionPatch({ selectedArSessionId: sessionId });
    }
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
    flashMsg('arMsg', 'Autoresearch running live (job ' + r.data.job_id + '). Trials stream below and update the leaderboard automatically.', 'ok');
    trackCliJob(r.data.job_id, r.data.command, { isAutoresearch: true });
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
    function openPrintWindow(url, btn, label) {
      if (typeof globalScope.open === 'function') globalScope.open(url, '_blank', 'noopener');
      if (btn) pulseBtn(btn, 'ok', 'Opened', 1000);
      const fb = uiFeedback();
      if (fb) fb.toast('Opened printable report: ' + label, 'ok', { triggerEl: btn });
    }

    if ($('globalPrintBtn')) {
      $('globalPrintBtn').addEventListener('click', () => {
        const ws = cliState.activeWorkspace || 'workbench';
        if (ws === 'swarm') {
          openPrintWindow(withRoot('/api/print/swarm?autoprint=1'), $('globalPrintBtn'), '24/7 Observatory Swarm Report');
          return;
        }
        if (ws === 'candidates') {
          const detailVisible = $('candidateDetailBox') && $('candidateDetailBox').style.display !== 'none';
          if (detailVisible && cliState.selectedCandidateId != null) {
            openPrintWindow(
              withRoot('/api/print/candidate/' + encodeURIComponent(cliState.selectedCandidateId) + '?autoprint=1'),
              $('globalPrintBtn'),
              'Candidate #' + cliState.selectedCandidateId + ' Observatory Audit'
            );
            return;
          }
          const q = $('candSearchInput') ? String($('candSearchInput').value || '').trim() : '';
          const url = withRoot(
            '/api/print/candidates?filter=' + encodeURIComponent(cliState.candFilter || 'all') +
            (q ? ('&q=' + encodeURIComponent(q)) : '') + '&autoprint=1'
          );
          openPrintWindow(url, $('globalPrintBtn'), 'Exoplanet Candidates Catalog');
          return;
        }
        if (ws === 'autoresearch') {
          if (cliState.selectedArSessionId) {
            openPrintWindow(
              withRoot('/api/print/autoresearch/' + encodeURIComponent(cliState.selectedArSessionId) + '?autoprint=1'),
              $('globalPrintBtn'),
              'Autoresearch Session ' + cliState.selectedArSessionId
            );
            return;
          }
          if (typeof globalScope.print === 'function') globalScope.print();
          return;
        }
        if (ws === 'cli') {
          openPrintWindow(withRoot('/api/print/minerva?autoprint=1'), $('globalPrintBtn'), 'MINERvA HEP & Physics Report');
          return;
        }
        const wbState = globalScope.state;
        if (wbState && wbState.inspectorPath) {
          openPrintWindow(
            '/api/print/artifact?path=' + encodeURIComponent(wbState.inspectorPath) + '&autoprint=1',
            $('globalPrintBtn'),
            wbState.inspectorPath
          );
          return;
        }
        if (typeof globalScope.print === 'function') {
          pulseBtn($('globalPrintBtn'), 'ok', 'Printing…', 1000);
          globalScope.print();
        }
      });
    }

    ['globalPrintAllBtn', 'workbenchPrintAllBtn'].forEach((btnId) => {
      const el = $(btnId);
      if (el) {
        el.addEventListener('click', () => openPrintWindow(
          withRoot('/api/print/all?autoprint=1'),
          el,
          'Complete ACDSO Physics & Observatory Compendium (All Menus)'
        ));
      }
    });

    if ($('swarmPrintBtn')) {
      $('swarmPrintBtn').addEventListener('click', () => openPrintWindow(
        withRoot('/api/print/swarm?autoprint=1'),
        $('swarmPrintBtn'),
        '24/7 Observatory Swarm Report'
      ));
    }

    if ($('candPrintTableBtn')) {
      $('candPrintTableBtn').addEventListener('click', () => {
        const q = $('candSearchInput') ? String($('candSearchInput').value || '').trim() : '';
        const url = withRoot(
          '/api/print/candidates?filter=' + encodeURIComponent(cliState.candFilter || 'all') +
          (q ? ('&q=' + encodeURIComponent(q)) : '') + '&autoprint=1'
        );
        openPrintWindow(url, $('candPrintTableBtn'), 'Audited Exoplanet Candidates Table');
      });
    }

    if ($('candidateDetailPrintBtn')) {
      $('candidateDetailPrintBtn').addEventListener('click', () => {
        if (cliState.selectedCandidateId == null) {
          pulseBtn($('candidateDetailPrintBtn'), 'err', 'Select star', 1200);
          flashMsg('candMsg', 'Click Audit on a candidate row first.', 'warn');
          return;
        }
        openPrintWindow(
          withRoot('/api/print/candidate/' + encodeURIComponent(cliState.selectedCandidateId) + '?autoprint=1'),
          $('candidateDetailPrintBtn'),
          'Observatory Audit #' + cliState.selectedCandidateId
        );
      });
    }

    if ($('arPrintSessionBtn')) {
      $('arPrintSessionBtn').addEventListener('click', () => {
        if (!cliState.selectedArSessionId) {
          pulseBtn($('arPrintSessionBtn'), 'err', 'Select session', 1200);
          flashMsg('arMsg', 'Select an Autoresearch session from the leaderboard first.', 'warn');
          return;
        }
        openPrintWindow(
          withRoot('/api/print/autoresearch/' + encodeURIComponent(cliState.selectedArSessionId) + '?autoprint=1'),
          $('arPrintSessionBtn'),
          'Autoresearch Session ' + cliState.selectedArSessionId
        );
      });
    }

    if ($('minervaPrintBtn')) {
      $('minervaPrintBtn').addEventListener('click', () => openPrintWindow(
        withRoot('/api/print/minerva?autoprint=1'),
        $('minervaPrintBtn'),
        'MINERvA HEP Track & Physics Reports'
      ));
    }

    if ($('fusionPrintBtn')) {
      $('fusionPrintBtn').addEventListener('click', () => openPrintWindow(
        withRoot('/api/print/fusion?autoprint=1'),
        $('fusionPrintBtn'),
        'Local AI Fusion & Scientific Briefing'
      ));
    }

    if ($('swarmRefreshBtn')) {
      $('swarmRefreshBtn').addEventListener('click', () => runBtnAction(
        $('swarmRefreshBtn'),
        async () => { await Promise.all([loadSwarmStatus(), loadSwarmLogs()]); return { ok: true }; },
        { busyLabel: 'Refreshing…', doneLabel: 'Updated', okToast: 'Swarm status & live log refreshed.' }
      ));
    }
    if ($('swarmLogRefreshBtn')) {
      $('swarmLogRefreshBtn').addEventListener('click', () => runBtnAction(
        $('swarmLogRefreshBtn'),
        async () => { await loadSwarmLogs(); return { ok: true }; },
        { busyLabel: 'Refreshing…', doneLabel: 'Updated', okToast: '24/7 daemon log refreshed.' }
      ));
    }
    if ($('swarmLogLines')) $('swarmLogLines').addEventListener('change', loadSwarmLogs);
    if ($('cliJobStopBtn')) {
      $('cliJobStopBtn').addEventListener('click', () => runBtnAction(
        $('cliJobStopBtn'),
        stopActiveCliJob,
        { busyLabel: 'Stopping…', okToast: 'Stop signal sent to foreground job.' }
      ));
    }
    if ($('cliConsoleStopBtn')) {
      $('cliConsoleStopBtn').addEventListener('click', () => runBtnAction(
        $('cliConsoleStopBtn'),
        stopActiveCliJob,
        { busyLabel: 'Stopping…', okToast: 'Stop signal sent to CLI job.' }
      ));
    }
    if ($('arJobStopBtn')) {
      $('arJobStopBtn').addEventListener('click', () => runBtnAction(
        $('arJobStopBtn'),
        stopActiveCliJob,
        { busyLabel: 'Stopping…', okToast: 'Stop signal sent to Autoresearch run.' }
      ));
    }

    const openFoundCandidates = () => {
      const hasNovel = cliState.latestPromoted.some((c) => String(c.novelty_status || '') === 'NOVEL_CANDIDATE');
      const targetFilter = hasNovel ? 'novel' : 'promoted';
      cliState.candFilter = targetFilter;
      document.querySelectorAll('.cand-filter-btn').forEach((b) => {
        b.classList.toggle('active', (b.dataset.filter || 'all') === targetFilter);
      });
      persistSessionPatch({ candFilter: targetFilter });
      selectWorkspace('candidates', false);
      const topItem = cliState.latestPromoted.find((c) => String(c.novelty_status || '') === 'NOVEL_CANDIDATE') || cliState.latestPromoted[0];
      if (topItem && topItem.id != null) {
        setTimeout(() => inspectCandidate(topItem.id), 250);
      }
    };
    if ($('headerDiscoveryAlert')) $('headerDiscoveryAlert').addEventListener('click', openFoundCandidates);
    if ($('swarmDiscoveryInspectBtn')) $('swarmDiscoveryInspectBtn').addEventListener('click', openFoundCandidates);
    if ($('kpiPromotedTile')) {
      $('kpiPromotedTile').style.cursor = 'pointer';
      $('kpiPromotedTile').addEventListener('click', openFoundCandidates);
    }

    if ($('swarmAutoCalibrateBtn')) {
      $('swarmAutoCalibrateBtn').addEventListener('click', () => runBtnAction(
        $('swarmAutoCalibrateBtn'),
        async () => {
          if (!cliState.lastComputeProfile) await loadSwarmStatus();
          if (cliState.lastComputeProfile) {
            renderComputeProfile(cliState.lastComputeProfile, true);
            flashMsg('swarmMsg', 'Applied hardware-calibrated defaults: ' + (cliState.lastComputeProfile.reason || 'updated'), 'ok');
            return { ok: true };
          }
          return { ok: false, error: 'Could not read hardware compute profile.' };
        },
        { busyLabel: 'Calibrating…', doneLabel: 'Applied' }
      ));
    }

    if ($('swarmStartBtn')) {
      $('swarmStartBtn').addEventListener('click', async () => {
        if ($('swarmStartBtn').getAttribute('aria-disabled') === 'true') {
          if (cliState.lastDaemon && cliState.lastDaemon.running) {
            flashMsg('swarmMsg', '24/7 daemon is already running (PID ' + (cliState.lastDaemon.pid || '?') + '). Stop it first to restart with new settings.', 'ok');
          }
          return;
        }
        cliState.daemonTransition = 'starting';
        cliState.daemonTransitionStartedMs = Date.now();
        renderDaemonControlState(cliState.lastDaemon, cliState.lastActivity);
        flashMsg('swarmMsg', 'Starting 24/7 autonomous discovery swarm...', 'ok');
        const r = await apiJson('/api/swarm/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(collectSwarmPayload()),
        });
        cliState.daemonTransition = null;
        cliState.daemonTransitionStartedMs = 0;
        if (!r.ok) {
          renderDaemonControlState(cliState.lastDaemon, cliState.lastActivity);
          flashMsg('swarmMsg', 'Start failed: ' + r.error, 'err');
          return;
        }
        flashMsg('swarmMsg', (r.data && r.data.message) || 'Daemon started.', 'ok');
        await loadSwarmStatus();
        setTimeout(() => { loadSwarmStatus(); loadSwarmLogs(); }, 900);
      });
    }

    if ($('swarmStopBtn')) {
      $('swarmStopBtn').addEventListener('click', async () => {
        if ($('swarmStopBtn').getAttribute('aria-disabled') === 'true') {
          if (!cliState.daemonTransition) {
            flashMsg('swarmMsg', '24/7 daemon is already stopped.', 'ok');
          }
          return;
        }
        cliState.daemonTransition = 'stopping';
        cliState.daemonTransitionStartedMs = Date.now();
        renderDaemonControlState(cliState.lastDaemon, cliState.lastActivity);
        flashMsg('swarmMsg', 'Sending graceful stop signal to 24/7 daemon (waits up to 15s)...', 'warn');
        const r = await apiJson('/api/swarm/stop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(collectSwarmPayload()),
        });
        cliState.daemonTransition = null;
        cliState.daemonTransitionStartedMs = 0;
        if (!r.ok) {
          renderDaemonControlState(cliState.lastDaemon, cliState.lastActivity);
          flashMsg('swarmMsg', 'Stop failed: ' + r.error, 'err');
          return;
        }
        flashMsg('swarmMsg', (r.data && r.data.message) || 'Daemon stopped.', 'ok');
        await loadSwarmStatus();
        loadSwarmLogs();
      });
    }

    if ($('swarmRunOnceBtn')) {
      $('swarmRunOnceBtn').addEventListener('click', () => runBtnAction(
        $('swarmRunOnceBtn'),
        async () => {
          flashMsg('swarmMsg', 'Launching single foreground discovery cycle (--once)...', 'ok');
          const r = await apiJson('/api/swarm/run-once', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(collectSwarmPayload()),
          });
          if (!r.ok || !r.data) { flashMsg('swarmMsg', 'Run-once failed: ' + (r.error || 'busy'), 'err'); return { ok: false, error: r.error || 'busy' }; }
          flashMsg('swarmMsg', 'Streaming cycle live (job ' + r.data.job_id + ').', 'ok');
          trackCliJob(r.data.job_id, r.data.command);
          return { ok: true };
        },
        { busyLabel: 'Launching…', doneLabel: 'Streaming', silentToast: true }
      ));
    }

    if ($('swarmInstallAutostartBtn')) {
      $('swarmInstallAutostartBtn').addEventListener('click', () => runBtnAction(
        $('swarmInstallAutostartBtn'),
        async () => {
          const body = Object.assign({ action: 'install' }, collectSwarmPayload());
          const r = await apiJson('/api/swarm/autostart', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          flashMsg('swarmMsg', r.ok ? ((r.data && r.data.message) || 'Autostart installed.') : ('Autostart failed: ' + r.error), r.ok ? 'ok' : 'err');
          return { ok: r.ok, error: r.error };
        },
        { busyLabel: 'Installing…', doneLabel: 'Installed', silentToast: true }
      ));
    }

    if ($('swarmRemoveAutostartBtn')) {
      $('swarmRemoveAutostartBtn').addEventListener('click', () => runBtnAction(
        $('swarmRemoveAutostartBtn'),
        async () => {
          const r = await apiJson('/api/swarm/autostart', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'remove' }),
          });
          flashMsg('swarmMsg', r.ok ? ((r.data && r.data.message) || 'Autostart removed.') : ('Remove failed: ' + r.error), r.ok ? 'ok' : 'err');
          return { ok: r.ok, error: r.error };
        },
        { busyLabel: 'Removing…', doneLabel: 'Removed', silentToast: true }
      ));
    }

    if ($('swarmResetBreakersBtn')) {
      $('swarmResetBreakersBtn').addEventListener('click', () => runBtnAction(
        $('swarmResetBreakersBtn'),
        async () => {
          const r = await apiJson('/api/swarm/reset-breaker', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ track: 'all' }),
          });
          flashMsg('swarmMsg', r.ok ? 'All swarm circuit breakers reset to closed.' : ('Reset failed: ' + r.error), r.ok ? 'ok' : 'err');
          await loadSwarmStatus();
          return { ok: r.ok, error: r.error };
        },
        { busyLabel: 'Resetting…', doneLabel: 'Reset', silentToast: true }
      ));
    }

    if ($('swarmRunCanaryBtn')) {
      $('swarmRunCanaryBtn').addEventListener('click', () => runBtnAction(
        $('swarmRunCanaryBtn'),
        async () => {
          flashMsg('swarmMsg', 'Launching quarantined Positive + Negative Synthetic Canary Calibration...', 'ok');
          const body = { seed: Math.floor(Date.now() / 1000) % 100000, workers: 4 };
          const lr = $('swarmLocalRoot') ? String($('swarmLocalRoot').value || '').trim() : '';
          if (lr) body.local_root = lr;
          const r = await apiJson('/api/astro/canary/run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          if (!r.ok || !r.data) {
            flashMsg('swarmMsg', 'Canary launch failed: ' + (r.error || 'busy'), 'err');
            return { ok: false, error: r.error || 'busy' };
          }
          flashMsg('swarmMsg', 'Running 8 synthetic canary controls live (job ' + r.data.job_id + ') — strictly quarantined from real discoveries.', 'ok');
          trackCliJob(r.data.job_id, r.data.command);
          return { ok: true };
        },
        { busyLabel: 'Launching…', doneLabel: 'Running', silentToast: true }
      ));
    }

    async function launchFindingsSync(cleanOnly, btn) {
      return runBtnAction(
        btn,
        async () => {
          const label = cleanOnly ? 'Cleaning & deduping local SQLite blackboard...' : 'Cleaning, deduping & syncing multi-PC findings to GitHub...';
          flashMsg('swarmMsg', label, 'ok');
          const body = { clean_only: Boolean(cleanOnly), push: !cleanOnly };
          const lr = $('swarmLocalRoot') ? String($('swarmLocalRoot').value || '').trim() : '';
          if (lr) body.local_root = lr;
          const r = await apiJson('/api/swarm/sync-findings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          if (!r.ok || !r.data) {
            flashMsg('swarmMsg', 'Findings sync failed: ' + (r.error || 'busy'), 'err');
            return { ok: false, error: r.error || 'busy' };
          }
          flashMsg('swarmMsg', 'Streaming SQLite clean/dedupe/sync (job ' + r.data.job_id + ')...', 'ok');
          trackCliJob(r.data.job_id, r.data.command);
          return { ok: true };
        },
        { busyLabel: cleanOnly ? 'Cleaning…' : 'Syncing…', doneLabel: 'Streaming', silentToast: true }
      );
    }
    if ($('swarmCleanOnlyBtn')) $('swarmCleanOnlyBtn').addEventListener('click', () => launchFindingsSync(true, $('swarmCleanOnlyBtn')));
    if ($('swarmSyncGithubBtn')) $('swarmSyncGithubBtn').addEventListener('click', () => launchFindingsSync(false, $('swarmSyncGithubBtn')));

    if ($('swarmCheckLeanBtn')) {
      $('swarmCheckLeanBtn').addEventListener('click', () => runBtnAction(
        $('swarmCheckLeanBtn'),
        async () => {
          await loadSwarmStatus();
          const badgeTxt = $('swarmLeanBadge') ? $('swarmLeanBadge').textContent : 'checked';
          flashMsg('swarmMsg', 'Lean 4 status checked: ' + badgeTxt, 'ok');
          return { ok: true };
        },
        { busyLabel: 'Checking…', doneLabel: 'Checked', silentToast: true }
      ));
    }

    if ($('swarmProvisionLeanBtn')) {
      $('swarmProvisionLeanBtn').addEventListener('click', () => runBtnAction(
        $('swarmProvisionLeanBtn'),
        async () => {
          flashMsg('swarmMsg', 'Starting Zero-Touch Lean 4 / lake.exe provision & acdso_astro_cert build...', 'ok');
          const r = await apiJson('/api/formal/provision-lean', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({}),
          });
          if (!r.ok || !r.data) {
            flashMsg('swarmMsg', 'Lean 4 provision launch failed: ' + (r.error || 'busy'), 'err');
            return { ok: false, error: r.error || 'busy' };
          }
          flashMsg('swarmMsg', 'Streaming Lean 4 provision/build (job ' + r.data.job_id + ')...', 'ok');
          trackCliJob(r.data.job_id, r.data.command);
          return { ok: true };
        },
        { busyLabel: 'Launching…', doneLabel: 'Building', silentToast: true }
      ));
    }

    if ($('applyFocusBtn')) {
      $('applyFocusBtn').addEventListener('click', () => runBtnAction(
        $('applyFocusBtn'),
        async () => {
          const p = {
            sector_min: Number($('focusSectorMin').value || 72),
            sector_max: Number($('focusSectorMax').value || 110),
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
          flashMsg('swarmMsg', r.ok ? ('Updated live swarm focus: Sectors ' + p.sector_min + '–' + p.sector_max + ', Tmag ≤ ' + p.tmag_max + '.') : ('Directive failed: ' + r.error), r.ok ? 'ok' : 'err');
          await loadSwarmStatus();
          return { ok: r.ok, error: r.error };
        },
        { busyLabel: 'Applying…', doneLabel: 'Saved', silentToast: true }
      ));
    }

    if ($('enqueueTicBtn')) {
      $('enqueueTicBtn').addEventListener('click', () => {
        const rawTic = String($('enqueueTicInput').value || '').trim().toUpperCase().replace(/^TIC\s*/, '');
        const tid = Number(rawTic);
        if (!Number.isInteger(tid) || tid <= 0) {
          pulseBtn($('enqueueTicBtn'), 'err', 'Enter TIC ID', 1300);
          flashMsg('swarmMsg', 'Enter a valid numeric TIC ID to enqueue (e.g. 150428135).', 'err');
          if ($('enqueueTicInput') && typeof $('enqueueTicInput').focus === 'function') $('enqueueTicInput').focus();
          return;
        }
        runBtnAction(
          $('enqueueTicBtn'),
          async () => {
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
            await loadSwarmStatus();
            return { ok: r.ok, error: r.error };
          },
          { busyLabel: 'Queueing…', doneLabel: 'Queued', silentToast: true }
        );
      });
    }

    // Candidates tab handlers
    document.querySelectorAll('.cand-filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.cand-filter-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        cliState.candFilter = btn.dataset.filter || 'all';
        if (!cliState.restoringSession) persistSessionPatch({ candFilter: cliState.candFilter });
        runBtnAction(
          btn,
          async () => { await loadCandidates(); return { ok: true }; },
          { okToast: 'Filtered candidates: ' + (btn.textContent || cliState.candFilter) + '.' }
        );
      });
    });
    if ($('candRefreshBtn')) {
      $('candRefreshBtn').addEventListener('click', () => runBtnAction(
        $('candRefreshBtn'),
        async () => { await loadCandidates(); return { ok: true }; },
        { busyLabel: 'Refreshing…', doneLabel: 'Updated', okToast: 'Exoplanet candidates table refreshed.' }
      ));
    }
    if ($('candSearchInput')) {
      $('candSearchInput').addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); loadCandidates(); }
      });
      $('candSearchInput').addEventListener('input', () => {
        if (!cliState.restoringSession) persistSessionPatch({ candSearch: $('candSearchInput').value });
      });
    }
    if ($('candidateDetailCloseBtn')) {
      $('candidateDetailCloseBtn').addEventListener('click', () => {
        if ($('candidateDetailBox')) $('candidateDetailBox').style.display = 'none';
        const fb = uiFeedback();
        if (fb) fb.toast('Closed observatory audit detail.', 'info', { durationMs: 1800 });
      });
    }
    if ($('deepVetRunBtn')) {
      $('deepVetRunBtn').addEventListener('click', () => {
        const ticVal = String($('deepVetTicInput') ? $('deepVetTicInput').value : '').trim();
        if (!ticVal) {
          pulseBtn($('deepVetRunBtn'), 'err', 'Enter TIC ID', 1300);
          flashMsg('candMsg', 'Enter a TIC ID (for example 150428135 for TOI-700) or click a Quick benchmark button.', 'err');
          if ($('deepVetTicInput') && typeof $('deepVetTicInput').focus === 'function') $('deepVetTicInput').focus();
          return;
        }
        runBtnAction($('deepVetRunBtn'), () => launchDeepVet(null), { busyLabel: 'Launching…', doneLabel: 'Launched', silentToast: true });
      });
    }
    document.querySelectorAll('.deep-vet-preset').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.deep-vet-preset').forEach((b) => b.classList.remove('preset-selected'));
        btn.classList.add('preset-selected');
        if ($('deepVetTicInput')) {
          $('deepVetTicInput').value = btn.dataset.tic || '';
          if (typeof $('deepVetTicInput').focus === 'function') $('deepVetTicInput').focus();
        }
        pulseBtn(btn, 'ok', null, 900);
        flashMsg('candMsg', 'Selected benchmark ' + (btn.textContent || btn.dataset.tic || '') + ' — click Run Deep-Vetting to start.', 'ok');
      });
    });

    // Autoresearch tab handlers
    if ($('arLaunchBtn')) {
      $('arLaunchBtn').addEventListener('click', () => runBtnAction(
        $('arLaunchBtn'),
        launchAutoresearch,
        { busyLabel: 'Launching…', doneLabel: 'Running', silentToast: true }
      ));
    }
    if ($('arEnqueueBtn')) {
      $('arEnqueueBtn').addEventListener('click', () => runBtnAction(
        $('arEnqueueBtn'),
        enqueueAutoresearch,
        { busyLabel: 'Queueing…', doneLabel: 'Queued', silentToast: true }
      ));
    }
    if ($('arRefreshBtn')) {
      $('arRefreshBtn').addEventListener('click', () => runBtnAction(
        $('arRefreshBtn'),
        async () => { await loadAutoresearchSessions(); return { ok: true }; },
        { busyLabel: 'Refreshing…', doneLabel: 'Updated', okToast: 'Autoresearch leaderboard refreshed.' }
      ));
    }

    // MINERvA / Fusion / CLI Console handlers
    if ($('minervaRefreshBtn')) {
      $('minervaRefreshBtn').addEventListener('click', () => runBtnAction(
        $('minervaRefreshBtn'),
        async () => { await loadMinervaInfo(); return { ok: true }; },
        { busyLabel: 'Refreshing…', doneLabel: 'Updated', okToast: 'MINERvA HEP status & milestones refreshed.' }
      ));
    }
    if ($('fusionRefreshBtn')) {
      $('fusionRefreshBtn').addEventListener('click', () => runBtnAction(
        $('fusionRefreshBtn'),
        async () => { await loadFusionInfo(); return { ok: true }; },
        { busyLabel: 'Probing…', doneLabel: 'Probed', okToast: 'Local Ollama / Fusion telemetry updated.' }
      ));
    }
    if ($('cliRunBtn')) {
      $('cliRunBtn').addEventListener('click', () => runBtnAction(
        $('cliRunBtn'),
        async () => {
          const ep = $('cliEntrypointSelect') ? $('cliEntrypointSelect').value : '';
          const args = $('cliArgsInput') ? $('cliArgsInput').value : '';
          const queue = $('cliQueueIfBusy') ? Boolean($('cliQueueIfBusy').checked) : false;
          if (!ep) { flashMsg('cliMsg', 'Select a CLI entrypoint first.', 'err'); return { ok: false, error: 'Select a CLI entrypoint first.' }; }
          flashMsg('cliMsg', 'Running ' + ep + ' ' + args + '...', 'ok');
          const r = await apiJson('/api/cli/run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ entrypoint: ep, args, queue }),
          });
          if (!r.ok || !r.data) {
            flashMsg('cliMsg', 'CLI launch failed: ' + (r.error || 'busy'), 'err');
            return { ok: false, error: r.error || 'busy' };
          }
          flashMsg('cliMsg', 'Streaming CLI output (job ' + r.data.job_id + ').', 'ok');
          trackCliJob(r.data.job_id, r.data.command);
          return { ok: true };
        },
        { busyLabel: 'Launching…', doneLabel: 'Running', silentToast: true }
      ));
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
        const nextMode = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
        applyTheme(nextMode);
        pulseBtn(btn, 'ok', null, 800);
        const fb = uiFeedback();
        if (fb) fb.toast(nextMode === 'light' ? 'Switched to Daylight Studio theme.' : 'Switched to Cosmic Dark theme.', 'info', { durationMs: 2000, triggerEl: btn });
      });
    }
  }

  const PERSISTED_CONTROL_IDS = [
    'swarmTracks', 'swarmLocalRoot', 'swarmBatch', 'swarmWorkers',
    'swarmKeepAwake', 'swarmGitPush', 'swarmLogLines', 'swarmLogAutoFollow',
    'focusSectorMin', 'focusSectorMax', 'focusNextSector', 'focusTmagMax',
    'focusRstarMax', 'focusSkipKnown', 'focusPurgeKnown',
    'deepVetTicInput', 'deepVetMaxSectors',
    'arDomainSelect', 'arRatchetSelect', 'arTrialsInput', 'arBudgetInput',
    'arProposerSelect', 'arSandboxSelect',
    'cliEntrypointSelect', 'cliArgsInput', 'cliQueueIfBusy',
  ];

  function snapshotControlValues() {
    const out = {};
    for (const id of PERSISTED_CONTROL_IDS) {
      const el = $(id);
      if (!el) continue;
      out[id] = el.type === 'checkbox' ? Boolean(el.checked) : el.value;
    }
    return out;
  }

  function applyControlValues(controls) {
    if (!controls || typeof controls !== 'object') return;
    for (const id of PERSISTED_CONTROL_IDS) {
      if (!(id in controls)) continue;
      const el = $(id);
      if (!el) continue;
      const v = controls[id];
      if (el.type === 'checkbox') el.checked = Boolean(v);
      else if (v != null && String(v) !== '') el.value = String(v);
    }
  }

  function bindSessionAutosave() {
    for (const id of PERSISTED_CONTROL_IDS) {
      const el = $(id);
      if (!el) continue;
      const handler = () => {
        if (cliState.restoringSession) return;
        if (id === 'swarmBatch' || id === 'swarmWorkers') {
          cliState.userTouchedCompute = true;
        }
        persistSessionPatch({ cliControls: snapshotControlValues() });
      };
      el.addEventListener('change', handler);
      if (el.tagName === 'INPUT' && el.type !== 'checkbox') {
        el.addEventListener('input', handler);
      }
    }

    // Flush pending session changes when leaving or hiding the page, and re-sync live status on return
    globalScope.addEventListener('pagehide', () => flushServerSession(true));
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'hidden') {
          flushServerSession(true);
        } else if (document.visibilityState === 'visible') {
          loadSwarmStatus();
          if (cliState.activeWorkspace === 'swarm') loadSwarmLogs();
          if (cliState.activeWorkspace === 'autoresearch') loadAutoresearchSessions();
          if (cliState.activeWorkspace === 'candidates') loadCandidates();
          reconnectActiveOrLastJob();
        }
      });
    }
  }

  async function reconnectActiveOrLastJob() {
    const hr = await apiJson('/api/health');
    if (!hr.ok || !hr.data) return;
    const h = hr.data;
    if (h.active_job) {
      const cmd = (h.active_job_info && h.active_job_info.command) || '';
      if (cliState.activeJobId !== h.active_job || !isForegroundJobActive()) {
        trackCliJob(h.active_job, cmd, {
          isAutoresearch: isAutoresearchCommand(cmd),
          skipWorkbenchSync: true,
        });
      }
      return;
    }
    if (!cliState.activeJobId && h.latest_job && h.latest_job.job_id) {
      await hydrateCompletedJob(h.latest_job.job_id);
    }
  }

  async function restoreFullSession() {
    cliState.restoringSession = true;
    let localSess = readLocalSession();
    let serverSess = {};
    try {
      const sr = await apiJson('/api/ui-session');
      if (sr.ok && sr.data && sr.data.session && typeof sr.data.session === 'object') {
        serverSess = sr.data.session;
      }
    } catch (_) {}

    // Prefer whichever snapshot is fresher (server survives cross-port/browser restarts; local has instant edits)
    const serverTs = Number(serverSess._updated_at || 0);
    const localTs = Number(localSess._updated_at || 0);
    const merged = serverTs >= localTs
      ? Object.assign({}, localSess, serverSess)
      : Object.assign({}, serverSess, localSess);

    if (merged.cliControls && (merged.cliControls.swarmBatch != null || merged.cliControls.swarmWorkers != null)) {
      cliState.userTouchedCompute = true;
    }
    applyControlValues(merged.cliControls);

    if (typeof merged.candFilter === 'string' && merged.candFilter) {
      cliState.candFilter = merged.candFilter;
      document.querySelectorAll('.cand-filter-btn').forEach((b) => {
        b.classList.toggle('active', (b.dataset.filter || 'all') === cliState.candFilter);
      });
    }
    if (typeof merged.candSearch === 'string' && $('candSearchInput')) {
      $('candSearchInput').value = merged.candSearch;
    }
    if (typeof merged.selectedArSessionId === 'string' && merged.selectedArSessionId) {
      cliState.selectedArSessionId = merged.selectedArSessionId;
    }

    // URL hash (#tab=...) overrides saved tab if explicitly deep-linked
    let targetTab = typeof merged.activeWorkspace === 'string' ? merged.activeWorkspace : 'workbench';
    try {
      const rawHash = globalScope.location ? String(globalScope.location.hash || '') : '';
      const m = rawHash.match(/tab=([a-z0-9_-]+)/i);
      if (m && VALID_WORKSPACES.has(m[1])) targetTab = m[1];
    } catch (_) {}

    selectWorkspace(targetTab, false);
    cliState.restoringSession = false;

    // Restore CLI entrypoint selection after entrypoints finish loading if on CLI tab
    if (merged.cliControls && merged.cliControls.cliEntrypointSelect && targetTab === 'cli') {
      setTimeout(() => applyControlValues(merged.cliControls), 350);
    }

    await reconnectActiveOrLastJob();
  }

  function initCliParity() {
    initThemeToggle();
    initWorkspaceTabs();
    bindHandlers();
    bindSessionAutosave();
    ensureClockTicker();
    // Lightweight initial header swarm badge check (does not block Workbench startup)
    loadSwarmStatus();
    restoreFullSession();
  }

  globalScope.ACDSOSession = {
    read: readLocalSession,
    patch: persistSessionPatch,
    flush: flushServerSession,
  };

  globalScope.ACDSOCliParity = {
    selectWorkspace,
    loadSwarmStatus,
    loadSwarmLogs,
    renderLiveDaemonActivity,
    loadCandidates,
    launchDeepVet,
    loadAutoresearchSessions,
    loadAutoresearchDetail,
    trackCliJob,
    reconnectActiveOrLastJob,
  };

  initCliParity();
})(typeof globalThis !== 'undefined' ? globalThis : window);
