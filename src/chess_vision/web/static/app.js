/* Chess Vision — Production Front-End
 * ==========================================================================
 * Two canvases: Camera (MJPEG + overlay) and Simulation (flat board).
 * State arrives via WebSocket; every button is one POST.
 * Enhanced with: toast notifications, loading states, keyboard shortcuts,
 * accessibility, connection resilience, and smooth animations.
 * ========================================================================== */
'use strict';

/* --------------------------------------------------------------------------
   Utilities
   -------------------------------------------------------------------------- */
const $ = (ref) => document.getElementById(ref[0] === '#' ? ref.slice(1) : ref);
const $$ = (selector, root = document) => root.querySelector(selector);
const $$$ = (selector, root = document) => [...root.querySelectorAll(selector)];

/** Safe element getter with optional logging */
const $safe = (id, warn = true) => {
  const el = document.getElementById(id);
  if (!el && warn) console.warn(`[$safe] Element #${id} not found`);
  return el;
};

const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
const formatMs = (ms) => {
  const total = Math.max(0, Math.round(ms / 1000));
  const m = Math.floor(total / 60);
  const s = total % 60;
  if (m >= 10) return `${m}:${String(s).padStart(2, '0')}`;
  const tenths = Math.floor((Math.max(0, ms) % 1000) / 100);
  return total < 20 ? `${m}:${String(s).padStart(2, '0')}.${tenths}` : `${m}:${String(s).padStart(2, '0')}`;
};

const debounce = (fn, wait) => {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), wait); };
};

const throttle = (fn, wait) => {
  let last = 0;
  return (...args) => {
    const now = performance.now();
    if (now - last >= wait) { last = now; fn(...args); }
  };
};

/* --------------------------------------------------------------------------
   Toast System
   -------------------------------------------------------------------------- */
const Toast = {
  container: null,
  init() {
    this.container = $('#toast-container');
    if (!this.container) {
      this.container = document.createElement('div');
      this.container.id = 'toast-container';
      this.container.className = 'toast-container';
      this.container.setAttribute('aria-live', 'polite');
      this.container.setAttribute('aria-atomic', 'true');
      document.body.appendChild(this.container);
    }
  },

  show(message, type = 'info', duration = 4000) {
    if (!this.container) this.init();

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
      <span class="toast-icon" aria-hidden="true">${this.icons[type]}</span>
      <span class="toast-message">${this.escapeHtml(message)}</span>
      <button class="toast-close" aria-label="Dismiss">&times;</button>
    `;

    toast.querySelector('.toast-close').addEventListener('click', () => this.remove(toast));
    this.container.appendChild(toast);

    if (duration > 0) {
      setTimeout(() => this.remove(toast), duration);
    }

    return toast;
  },

  remove(toast) {
    toast.style.animation = 'toastOut 200ms ease-in forwards';
    toast.addEventListener('animationend', () => toast.remove(), { once: true });
  },

  success(msg, dur) { return this.show(msg, 'success', dur); },
  warning(msg, dur) { return this.show(msg, 'warning', dur); },
  error(msg, dur) { return this.show(msg, 'error', dur); },
  info(msg, dur) { return this.show(msg, 'info', dur); },

  icons: {
    success: '&#10003;',
    warning: '&#9888;',
    error: '&#10060;',
    info: '&#8505;'
  },

  escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }
};

/* --------------------------------------------------------------------------
   Sound Manager (delegates to sound.js)
   -------------------------------------------------------------------------- */
const SoundManager = {
  init() {
    if (window.Sound) {
      Sound.onChange((muted) => {
        const btn = $('#btn-sound');
        const icon = $('#sound-icon');
        if (btn) {
          btn.classList.toggle('muted', muted);
          btn.setAttribute('aria-pressed', String(!muted));
          btn.title = muted ? 'Sound off (M)' : 'Sound on (M)';
        }
        if (icon) icon.textContent = muted ? '\u{1F507}' : '\u{1F50A}';
      });
      ['pointerdown', 'keydown'].forEach(type =>
        window.addEventListener(type, () => Sound.unlock(), { once: true, passive: true })
      );
    }
  },

  play(name) { window.Sound?.play?.(name); }
};

/* --------------------------------------------------------------------------
   State
   -------------------------------------------------------------------------- */
const state = {
  snapshot: null,
  previousSnapshot: null,
  mode: 'idle',            // idle | picking
  source: 'observed',      // observed | tracked
  drag: null,              // { index }
  pointer: null,
  connected: false,
  adviceStale: false,
  flashUntil: 0,
  pressBusy: false,
  gameStarted: false,
  movesShown: 3,
  lastRender: 0,
  animationId: null,
};

/* --------------------------------------------------------------------------
   Networking
   -------------------------------------------------------------------------- */
async function connect() {
  const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
  const socket = new WebSocket(`${protocol}://${location.host}/ws`);
  let reconnectAttempts = 0;
  const maxReconnectAttempts = 10;

  socket.onopen = () => {
    state.connected = true;
    reconnectAttempts = 0;
    updateConnectionIndicator('live');
    setStatus('Connected', 'success');
  };

  socket.onmessage = (event) => {
    try {
      state.previousSnapshot = state.snapshot;
      state.snapshot = JSON.parse(event.data);

      const prevFen = state.previousSnapshot?.game?.fen;
      const currFen = state.snapshot?.game?.fen;
      if (currFen && prevFen !== currFen) {
        post('/api/analyze', {}).catch(() => {});
      }

      render();
    } catch (e) {
      console.error('Failed to parse snapshot:', e);
    }
  };

  socket.onclose = () => {
    state.connected = false;
    updateConnectionIndicator('down');
    setStatus('Disconnected. Reconnecting…', 'warning');

    if (reconnectAttempts < maxReconnectAttempts) {
      const delay = Math.min(1000 * Math.pow(1.5, reconnectAttempts), 10000);
      reconnectAttempts++;
      setTimeout(connect, delay);
    } else {
      setStatus('Connection lost. Please refresh the page.', 'error');
    }
  };

  socket.onerror = () => socket.close();
}

async function post(path, body) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 10000);

  try {
    const response = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: body === undefined ? null : JSON.stringify(body),
      signal: controller.signal
    });

    clearTimeout(timeout);

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.error || `${path} -> ${response.status}`);
    }

    return response.json();
  } catch (e) {
    clearTimeout(timeout);
    if (e.name === 'AbortError') throw new Error('Request timed out');
    throw e;
  }
}

/* --------------------------------------------------------------------------
   Coordinate Helpers
   -------------------------------------------------------------------------- */
function frameToCanvas(point, canvas, frame) {
  if (!frame?.width || !frame?.height) return null;
  return {
    x: (point[0] / frame.width) * canvas.width,
    y: (point[1] / frame.height) * canvas.height
  };
}

function canvasToFrame(event, canvas, frame) {
  const rect = canvas.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * frame.width;
  const y = ((event.clientY - rect.top) / rect.height) * frame.height;
  return { x, y };
}

/* --------------------------------------------------------------------------
   Camera Canvas Rendering
   -------------------------------------------------------------------------- */
function drawCamera() {
  const canvas = $('#camera');
  const ctx = canvas.getContext('2d');
  const feed = $('#feed');
  const snapshot = state.snapshot;

  // Draw video frame
  if (feed.naturalWidth && feed.complete) {
    if (canvas.width !== feed.naturalWidth || canvas.height !== feed.naturalHeight) {
      canvas.width = feed.naturalWidth;
      canvas.height = feed.naturalHeight;
    }
    try {
      ctx.drawImage(feed, 0, 0, canvas.width, canvas.height);
    } catch (e) {
      // Frame mid-decode, keep previous
    }
  } else {
    ctx.fillStyle = '#0d0f12';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#6b7280';
    ctx.font = '500 16px ui-sans-serif, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Waiting for camera…', canvas.width / 2, canvas.height / 2);
    ctx.textAlign = 'left';
  }

  if (!snapshot || !snapshot.frame?.width) return;

  const frame = snapshot.frame;
  const corners = snapshot.board.corners || [];
  const labels = snapshot.board.corner_labels || [];
  const scale = canvas.width / frame.width;

  // Flash effect
  const remaining = state.flashUntil - performance.now();
  if (remaining > 0) {
    const alpha = (remaining / 420) * 0.35;
    ctx.save();
    ctx.fillStyle = `rgba(255, 255, 255, ${alpha})`;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
  }

  // Grid
  if (snapshot.board.calibrated && snapshot.board.grid) {
    ctx.save();
    ctx.lineWidth = Math.max(1, 1.2 * scale);
    snapshot.board.grid.forEach((line, index) => {
      const isEdge = index < 4 || index >= snapshot.board.grid.length - 4;
      ctx.strokeStyle = isEdge ? 'rgba(120, 190, 255, 0.95)' : 'rgba(255, 255, 255, 0.38)';
      ctx.lineWidth = (isEdge ? 2.2 : 1.1) * scale;
      ctx.beginPath();
      ctx.moveTo(line[0][0] * scale, line[0][1] * scale);
      ctx.lineTo(line[1][0] * scale, line[1][1] * scale);
      ctx.stroke();
    });
    ctx.restore();
  }

  // Corners
  corners.forEach((corner, index) => {
    const point = frameToCanvas(corner, canvas, frame);
    if (!point) return;

    const radius = 9 * scale;
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(10, 12, 16, 0.75)';
    ctx.fill();

    ctx.beginPath();
    ctx.arc(point.x, point.y, radius * 0.6, 0, Math.PI * 2);
    ctx.fillStyle = '#7cc2ff';
    ctx.fill();

    const label = labels[index] || String(index + 1);
    ctx.font = `600 ${13 * scale}px ui-monospace, Menlo, monospace`;
    ctx.fillStyle = '#7cc2ff';
    ctx.fillText(label, point.x + radius + 4 * scale, point.y - radius * 0.4);
  });

  // Picking crosshair
  if (state.mode === 'picking' && state.pointer) {
    ctx.save();
    ctx.strokeStyle = 'rgba(124, 194, 255, 0.8)';
    ctx.lineWidth = 1 * scale;
    ctx.setLineDash([6 * scale, 5 * scale]);
    ctx.beginPath();
    ctx.moveTo(state.pointer.x * scale, 0);
    ctx.lineTo(state.pointer.x * scale, canvas.height);
    ctx.moveTo(0, state.pointer.y * scale);
    ctx.lineTo(canvas.width, state.pointer.y * scale);
    ctx.stroke();
    ctx.restore();
  }
}

/* --------------------------------------------------------------------------
   Simulation Canvas Rendering
   -------------------------------------------------------------------------- */
const GLYPHS = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' };

function parsePlacement(placement) {
  const squares = {};
  const ranks = (placement || '8/8/8/8/8/8/8/8').split(' ')[0].split('/');
  ranks.forEach((rank, rankIndex) => {
    let file = 0;
    for (const token of rank) {
      if (token >= '1' && token <= '8') file += Number(token);
      else { squares[`${'abcdefgh'[file]}${8 - rankIndex}`] = token; file += 1; }
    }
  });
  return squares;
}

function squareToCell(name, blackAtBottom) {
  const file = name.charCodeAt(0) - 97;
  const rank = Number(name[1]) - 1;
  return blackAtBottom ? { col: 7 - file, row: rank } : { col: file, row: 7 - rank };
}

function drawArrow(ctx, from, to, size, color, alpha = 0.88) {
  const head = size * 0.30;
  const angle = Math.atan2(to.y - from.y, to.x - from.x);
  const tip = { x: to.x - Math.cos(angle) * head * 0.55, y: to.y - Math.sin(angle) * head * 0.55 };

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineCap = 'round';
  ctx.lineWidth = size * 0.14;
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(tip.x, tip.y);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(to.x, to.y);
  ctx.lineTo(to.x - Math.cos(angle - 0.42) * head, to.y - Math.sin(angle - 0.42) * head);
  ctx.lineTo(to.x - Math.cos(angle + 0.42) * head, to.y - Math.sin(angle + 0.42) * head);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawSim() {
  const canvas = $('#sim');
  const ctx = canvas.getContext('2d');
  const size = canvas.width;
  const cell = size / 8;
  const snapshot = state.snapshot;

  ctx.clearRect(0, 0, size, size);

  const blackAtBottom = false;
  const placement = snapshot
    ? (state.source === 'tracked' ? snapshot.game.fen : snapshot.game.observed_fen)
    : '8/8/8/8/8/8/8/8';
  const squares = parsePlacement(placement || '8/8/8/8/8/8/8/8');

  // Board squares
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      ctx.fillStyle = (row + col) % 2 === 0 ? '#eef1f6' : '#c6cfdc';
      ctx.fillRect(col * cell, row * cell, cell, cell);
    }
  }

  // Coordinates
  ctx.font = `500 ${cell * 0.17}px ui-sans-serif, sans-serif`;
  ctx.fillStyle = 'rgba(21, 24, 29, 0.45)';
  for (let i = 0; i < 8; i++) {
    const file = blackAtBottom ? 'hgfedcba'[i] : 'abcdefgh'[i];
    const rank = blackAtBottom ? i + 1 : 8 - i;
    ctx.fillText(file, i * cell + cell * 0.08, size - cell * 0.08);
    ctx.fillText(String(rank), size - cell * 0.20, i * cell + cell * 0.25);
  }

  // Pieces
  Object.entries(squares).forEach(([name, token]) => {
    const { col, row } = squareToCell(name, blackAtBottom);
    const cx = col * cell + cell / 2;
    const cy = row * cell + cell / 2;
    const isWhite = token === token.toUpperCase();

    ctx.font = `${cell * 0.78}px "Segoe UI Symbol", "Noto Sans Symbols 2", "DejaVu Sans", serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';

    const glyph = GLYPHS[token.toLowerCase()] || '?';
    ctx.lineWidth = cell * 0.055;
    ctx.strokeStyle = isWhite ? '#1b1f26' : 'rgba(255,255,255,.75)';
    ctx.strokeText(glyph, cx, cy + cell * 0.02);
    ctx.fillStyle = isWhite ? '#ffffff' : '#1b1f26';
    ctx.fillText(glyph, cx, cy + cell * 0.02);
  });
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';

  // Arrows (engine advice)
  const advice = snapshot?.advice;
  const analysed = advice?.board_fen;
  state.adviceStale = Boolean(analysed) && analysed !== (placement || '').split(' ')[0];

  if (analysed) {
    const center = (name) => {
      const { col, row } = squareToCell(name, blackAtBottom);
      return { x: col * cell + cell / 2, y: row * cell + cell / 2 };
    };
    const base = state.adviceStale ? 0.28 : 0.88;
    const count = Math.max(1, state.movesShown || 1);

    // Each side's top N, the best one solid and the alternatives faded, so
    // the ranking is readable without a legend.
    [['white', '#15803d'], ['black', '#c2410c']].forEach(([side, colour]) => {
      (advice?.[side] || []).slice(0, count).forEach((move, rank) => {
        if (!move?.from_square || !move?.to_square) return;
        const alpha = base * (rank === 0 ? 1 : 0.45 / rank);
        drawArrow(ctx, center(move.from_square), center(move.to_square), cell, colour, alpha);
      });
    });
  }
}

/* --------------------------------------------------------------------------
   Audio Cues
   -------------------------------------------------------------------------- */
const AudioCues = {
  previous: null,
  lowWarned: { white: false, black: false },
  tickSecond: null,

  fire(snapshot) {
    const previous = this.previous;
    this.previous = snapshot;
    if (!previous) return;

    const { game, board } = snapshot;
    const ply = plyOf(game.fen);
    const plyBefore = plyOf(previous.game.fen);
    const moved = ply !== null && plyBefore !== null && ply > plyBefore;
    const ended = Boolean(game.outcome) && !previous.game.outcome;

    if (moved) {
      const san = game.last_move || '';
      SoundManager.play(cueForSan(san));
      if (!ended && san.endsWith('+')) setTimeout(() => SoundManager.play('check'), 110);
    }

    if (ended) setTimeout(() => SoundManager.play('gameOver'), moved ? 170 : 0);
    if (board.calibrated && !previous.board.calibrated) SoundManager.play('calibrated');

    // Shutter on press-read
    const readAt = captureAt(snapshot);
    if (readAt && readAt !== captureAt(previous)) {
      state.flashUntil = performance.now() + 420;
      if (!moved) SoundManager.play('shutter');
    }

    if (snapshot.advice?.at && snapshot.advice.at !== (previous.advice?.at)) {
      SoundManager.play('analysis');
    }

    if (snapshot.status.kind === 'warning' && snapshot.status.message !== previous.status.message) {
      SoundManager.play('warning');
    }
  }
};

function plyOf(fen) {
  const parts = String(fen || '').split(' ');
  const fullmove = Number(parts[5]);
  if (!Number.isFinite(fullmove)) return null;
  return (fullmove - 1) * 2 + (parts[1] === 'b' ? 1 : 0);
}

function cueForSan(san) {
  if (!san) return 'move';
  if (san.startsWith('O-O')) return 'castle';
  if (san.includes('x')) return 'capture';
  return 'move';
}

function captureAt(snapshot) {
  const last = snapshot.capture?.last;
  return last?.at ?? null;
}

/* --------------------------------------------------------------------------
   Render Loop
   -------------------------------------------------------------------------- */
function render() {
  const snapshot = state.snapshot;
  if (!snapshot) return;

  // Fire audio cues
  AudioCues.fire(snapshot);

  // Metrics
  $('#m-fps').textContent = snapshot.fps.toFixed(1);
  $('#m-pieces').textContent = snapshot.pieces?.length ?? 0;
  $('#m-engine').textContent = snapshot.settings?.engine ? 'stockfish' : 'heuristic';

  // Calibration tag
  const tag = $('#cal-tag');
  if (snapshot.board.detecting) {
    tag.textContent = 'detecting…';
    tag.className = 'card-badge busy';
  } else if (snapshot.board.calibrated) {
    const labels = snapshot.board.corner_labels || [];
    tag.textContent = labels.length === 4 ? `${labels[3]} nearest` : 'locked';
    tag.className = 'card-badge success';
  } else {
    tag.textContent = `${snapshot.board.corners?.length ?? 0}/4 corners`;
    tag.className = 'card-badge';
  }

  // Press button
  const reading = state.pressBusy || Boolean(snapshot.capture?.capturing);
  const pressBtn = $('#btn-press');
  pressBtn.textContent = reading ? 'Reading…' : 'Read board';
  pressBtn.disabled = reading;

  // Advice
  renderRobot(snapshot.robot);
  renderAdvice('white', 'adv-white');
  renderAdvice('black', 'adv-black');
  renderEvalBar();

  // FEN
  $('#fen').textContent = state.source === 'tracked'
    ? snapshot.game.fen
    : snapshot.game.observed_fen;

  // Status bar
  const meta = [];
  if (snapshot.game.last_move) meta.push(`last: ${snapshot.game.last_move}`);
  if (snapshot.game.check) meta.push('check');
  if (snapshot.game.outcome) meta.push(`result ${snapshot.game.outcome}`);

  const last = snapshot.capture?.last;
  if (last) {
    meta.push(last.committed
      ? `read ${last.san}${last.relaxed ? '?' : ''} from ${last.frames} frames`
      : `read nothing (${last.reason})`);
  }
  meta.push(`conf ${snapshot.settings?.confidence?.toFixed(2) ?? '--'}`);
  $('#status-meta').textContent = meta.join(' · ');

  setStatus(snapshot.status.message, snapshot.status.kind);
}

function renderRobot(robot) {
  if (!robot) return;

  $$$('#robot-toggle .segment').forEach(btn => {
    const active = btn.dataset.robot === (robot.enabled ? 'on' : 'off');
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  });

  const line = $safe('robot-move', false);
  const steps = $safe('robot-steps', false);
  if (!line || !steps) return;

  if (!robot.enabled) {
    line.textContent = 'Off \u2014 both sides are yours.';
    steps.replaceChildren();
    return;
  }

  const last = robot.last;
  line.textContent = last
    ? `Played ${last.san} (${last.evaluation}) \u00b7 ${last.driver} arm`
    : 'Playing black \u2014 waiting for your move.';

  // The simulated arm moves nothing, so these are the motions a real one
  // would have to make. Shown so the hand-off is checkable before hardware.
  steps.replaceChildren(...(last?.steps ?? []).map(text => {
    const li = document.createElement('li');
    li.textContent = text;
    return li;
  }));
}

function renderAdvice(side, elementId) {
  const list = state.snapshot?.advice?.[side];
  const move = list?.[0];
  const moveEl = $(elementId);
  const evalEl = $(`${elementId}-eval`);
  const lineEl = $(`${elementId}-line`);

  if (move) {
    moveEl.textContent = move.san;
    moveEl.style.opacity = state.adviceStale ? '0.5' : '1';
    evalEl.textContent = move.evaluation || '';
    lineEl.textContent = state.adviceStale
      ? `${move.line}  ·  board has changed since`
      : move.line || '';
  } else {
    moveEl.textContent = '—';
    moveEl.style.opacity = '1';
    evalEl.textContent = '';
    lineEl.textContent = '';
  }
}

function renderEvalBar() {
  const move = state.snapshot?.advice?.white?.[0];
  let fraction = 0.5;
  if (move) {
    if (move.mate_in !== null && move.mate_in !== undefined) {
      fraction = move.mate_in > 0 ? 1 : 0;
    } else if (move.score_cp !== null && move.score_cp !== undefined) {
      fraction = 1 / (1 + Math.exp(-move.score_cp / 320));
    }
  }
  $('#evalfill').style.height = `${(fraction * 100).toFixed(1)}%`;
}

function setStatus(message, kind) {
  const textEl = $safe('status-text', false);
  const dotEl = $safe('status-dot', false);
  if (textEl) textEl.textContent = message;
  if (dotEl) dotEl.className = `status-dot ${kind || ''}`;
}

/* --------------------------------------------------------------------------
   Camera Feed
   -------------------------------------------------------------------------- */
function wireFeed() {
  const feed = $('#feed');
  if (!feed) {
    console.warn('[wireFeed] #feed not found in DOM');
    return;
  }

  // An MJPEG connection that drops never recovers on its own, so reopen it.
  const open = () => { feed.src = `/stream.mjpg?t=${Date.now()}`; };
  feed.addEventListener('error', () => setTimeout(open, 1000));
  open();
}

/* --------------------------------------------------------------------------
   Start Dialog
   -------------------------------------------------------------------------- */
const StartDialog = {
  show() {
    const backdrop = $safe('start-backdrop', false);
    const modal = $safe('start-modal', false);
    if (backdrop) backdrop.hidden = false;
    if (modal) {
      modal.hidden = false;
      $safe('btn-start-game', false)?.focus();
    }
  },

  hide() {
    const backdrop = $safe('start-backdrop', false);
    const modal = $safe('start-modal', false);
    if (backdrop) backdrop.hidden = true;
    if (modal) modal.hidden = true;
  },

  get open() {
    return $safe('start-modal', false)?.hidden === false;
  },

  startGame() {
    this.hide();
    state.gameStarted = true;
  },
};

/* --------------------------------------------------------------------------
   Camera Interaction
   -------------------------------------------------------------------------- */
function wireCamera() {
  const canvas = $('#camera');
  if (!canvas) {
    console.warn('[wireCamera] Canvas #camera not found in DOM');
    return;
  }

  canvas.addEventListener('mousedown', async (event) => {
    const snap = state.snapshot;
    if (!snap?.frame?.width) return;

    const point = canvasToFrame(event, canvas, snap.frame);

    if (state.mode === 'picking') {
      try {
        const result = await post('/api/board/corner', point);
        if (result.count >= 4) setMode('idle');
        else $('#camera-hint').textContent = `Click corner ${result.count + 1} of 4 — go clockwise`;
      } catch (e) {
        Toast.error('Failed to add corner: ' + e.message);
      }
      return;
    }

    const radius = Math.max(18, snap.frame.width * 0.02);
    const index = snap.board.corners.findIndex(
      c => Math.hypot(c[0] - point.x, c[1] - point.y) < radius
    );

    if (index >= 0) {
      state.drag = { index };
      canvas.classList.add('grabbing');
    }
  });

  canvas.addEventListener('mousemove', throttle((event) => {
    const snap = state.snapshot;
    if (!snap?.frame?.width) return;
    const point = canvasToFrame(event, canvas, snap.frame);
    state.pointer = point;

    if (state.drag) {
      post('/api/board/corner/move', { index: state.drag.index, ...point, persist: false }).catch(() => {});
    }
  }, 16));

  const endDrag = (event) => {
    if (!state.drag) return;
    const snap = state.snapshot;
    const point = canvasToFrame(event, canvas, snap.frame);
    post('/api/board/corner/move', { index: state.drag.index, ...point, persist: true }).catch(() => {});
    state.drag = null;
    canvas.classList.remove('grabbing');
  };

  canvas.addEventListener('mouseup', endDrag);
  canvas.addEventListener('mouseleave', (event) => {
    state.pointer = null;
    endDrag(event);
  });

  // Touch support
  canvas.addEventListener('touchstart', (e) => {
    if (e.touches.length === 1) {
      const touch = e.touches[0];
      const fakeEvent = { clientX: touch.clientX, clientY: touch.clientY };
      canvas.dispatchEvent(new MouseEvent('mousedown', fakeEvent));
    }
  }, { passive: true });

  canvas.addEventListener('touchmove', (e) => {
    if (e.touches.length === 1) {
      const touch = e.touches[0];
      const fakeEvent = { clientX: touch.clientX, clientY: touch.clientY };
      canvas.dispatchEvent(new MouseEvent('mousemove', fakeEvent));
    }
  }, { passive: true });

  canvas.addEventListener('touchend', (e) => {
    const fakeEvent = { clientX: e.changedTouches[0].clientX, clientY: e.changedTouches[0].clientY };
    canvas.dispatchEvent(new MouseEvent('mouseup', fakeEvent));
  }, { passive: true });
}

/* --------------------------------------------------------------------------
   Controls
   -------------------------------------------------------------------------- */
function setMode(mode) {
  state.mode = mode;
  $('#camera').classList.toggle('picking', mode === 'picking');
  $('#btn-pick').classList.toggle('active', mode === 'picking');
  $('#camera-hint').hidden = mode !== 'picking';
  $('#btn-pick').setAttribute('aria-pressed', mode === 'picking');

  if (mode === 'picking') {
    const placed = state.snapshot?.board.corners?.length ?? 0;
    $('#camera-hint').textContent = `Click corner ${Math.min(placed + 1, 4)} of 4 — go clockwise`;
  }
}

async function withLoading(btn, fn) {
  const originalText = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Working…';
  try {
    await fn();
  } finally {
    btn.disabled = false;
    btn.textContent = originalText;
  }
}

function wireButtons() {
  // Auto-detect
  $('#btn-detect').addEventListener('click', async (event) => {
    await withLoading(event.currentTarget, async () => {
      setStatus('Running SLID → LAPS → CPS…', '');
      try {
        const result = await post('/api/board/auto-detect');
        if (!result.found) {
          Toast.warning('Board not found — click the four corners instead');
          setStatus('Board not found — click the four corners instead', 'warning');
        } else {
          Toast.success('Board detected and locked');
        }
      } catch (e) {
        Toast.error('Detection failed: ' + e.message);
        setStatus('Detection failed', 'error');
      }
    });
  });

  // Pick corners
  $('#btn-pick').addEventListener('click', async () => {
    if (state.mode === 'picking') {
      setMode('idle');
      return;
    }
    try {
      await post('/api/board/clear');
      setMode('picking');
    } catch (e) {
      Toast.error('Failed to clear calibration: ' + e.message);
    }
  });

  // Rotate / Flip
  $('#btn-flip').addEventListener('click', () => post('/api/board/rotate').catch(e => Toast.error(e.message)));
  // Safe addEventListener helper
  function on(id, event, handler) {
    const el = $safe(id, false);
    if (el) el.addEventListener(event, handler);
    else console.warn(`[wireButtons] Element #${id} not found`);
  }

  // Camera controls
  on('btn-detect', 'click', async (event) => {
    await withLoading(event.currentTarget, async () => {
      setStatus('Running SLID → LAPS → CPS…', '');
      try {
        const result = await post('/api/board/auto-detect');
        if (!result.found) {
          Toast.warning('Board not found — click the four corners instead');
          setStatus('Board not found — click the four corners instead', 'warning');
        } else {
          Toast.success('Board detected and locked');
        }
      } catch (e) {
        Toast.error('Detection failed: ' + e.message);
        setStatus('Detection failed', 'error');
      }
    });
  });

  on('btn-pick', 'click', async () => {
    if (state.mode === 'picking') {
      setMode('idle');
      return;
    }
    try {
      await post('/api/board/clear');
      setMode('picking');
    } catch (e) {
      Toast.error('Failed to clear calibration: ' + e.message);
    }
  });

  on('btn-flip', 'click', () => post('/api/board/rotate').catch(e => Toast.error(e.message)));
  on('btn-clear', 'click', async () => {
    setMode('idle');
    try {
      await post('/api/board/clear');
      Toast.info('Calibration cleared');
    } catch (e) {
      Toast.error('Failed to clear: ' + e.message);
    }
  });

  on('btn-press', 'click', async () => {
    state.pressBusy = true;
    render();
    try {
      await post('/api/game/capture', { press: true });
      Toast.success('Move captured');
    } catch (e) {
      Toast.error('Capture failed: ' + e.message);
    } finally {
      state.pressBusy = false;
      render();
    }
  });


  on('btn-start-game', 'click', () => StartDialog.startGame());

  on('btn-newgame', 'click', () => {
    if (confirm('Start a new game? This will reset the board.')) {
      state.gameStarted = false;
      post('/api/game/reset')
        .then(() => StartDialog.show())
        .catch(e => Toast.error(e.message));
    }
  });

  // Confidence slider
  const conf = $safe('conf');
  if (conf) {
    conf.addEventListener('input', () => {
      const valEl = $safe('conf-value');
      if (valEl) valEl.textContent = (conf.value / 100).toFixed(2);
    });
    conf.addEventListener('change', debounce(() => {
      post('/api/settings/confidence', { value: conf.value / 100 }).catch(e => Toast.error(e.message));
    }, 200));
  } else {
    console.warn('[wireButtons] Confidence slider #conf not found');
  }

  // Sound
  const soundBtn = $safe('btn-sound');
  if (soundBtn) {
    SoundManager.init();
    soundBtn.addEventListener('click', () => SoundManager.play('toggle') && Sound.toggle());
  } else {
    console.warn('[wireButtons] Sound button #btn-sound not found');
  }

  // Source toggle
  const sourceBtns = $$$('[data-source]');
  sourceBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      sourceBtns.forEach(b => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      state.source = btn.dataset.source;
      render();
    });
  });

  // How many engine moves to draw
  const moves = $safe('moves');
  if (moves) {
    const show = () => {
      state.movesShown = Number(moves.value);
      const label = $safe('moves-value', false);
      if (label) label.textContent = moves.value;
      drawSim();
    };
    moves.addEventListener('input', show);
    show();
  }

  // Robot opponent
  $$$('#robot-toggle .segment').forEach(btn => {
    btn.addEventListener('click', async () => {
      try {
        await post('/api/robot', { enabled: btn.dataset.robot === 'on' });
      } catch (e) {
        Toast.error('Could not set the robot: ' + e.message);
      }
    });
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (event) => {
    if (event.target.tagName === 'INPUT' || event.target.tagName === 'TEXTAREA') return;

    if (event.key === 'Enter') {
      event.preventDefault();
      if (StartDialog.open) StartDialog.startGame();
      else $safe('btn-press', false)?.click();
      return;
    }

    if (StartDialog.open) return;
    if (event.key === 'a') $('#btn-detect').click();
    if (event.key === 'f') $('#btn-flip').click();
    if (event.key === 'c') $('#btn-pick').click();
    if (event.key === 'm') Sound.toggle();
    if (event.key === 'p') $('#btn-press').click();
    if (event.key === 'Escape') setMode('idle');
  });
}

/* --------------------------------------------------------------------------
   Connection Indicator
   -------------------------------------------------------------------------- */
function updateConnectionIndicator(state) {
  const dot = $safe('m-link', false);
  if (dot) {
    dot.className = 'status-indicator ' + state;
    dot.setAttribute('aria-label', `Connection: ${state}`);
  }
}

/* --------------------------------------------------------------------------
   Boot
   -------------------------------------------------------------------------- */
function boot() {
  try {
    Toast.init();
    SoundManager.init();
    wireFeed();
    wireCamera();
    wireButtons();
    StartDialog.show();
    connect();
    requestAnimationFrame(loop);
  } catch (err) {
    console.error('[boot] Initialization error:', err);
  }
}

function loop() {
  drawCamera();
  drawSim();
  state.animationId = requestAnimationFrame(loop);
}

boot();