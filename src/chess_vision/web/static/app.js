/* Chess Vision -- browser front-end.
 *
 * Two canvases: the camera (MJPEG frames plus a calibration overlay) and the
 * simulation (a flat board drawn from whatever position the server reports).
 * All state arrives on one websocket; every button is one POST.
 */
'use strict';

const $ = (id) => document.getElementById(id);

const ui = {
  feed: $('feed'),
  camera: $('camera'),
  sim: $('sim'),
  cameraHint: $('camera-hint'),
};

const state = {
  snapshot: null,
  mode: 'idle',          // idle | picking
  source: 'observed',    // observed | tracked
  drag: null,            // { index }
  pointer: null,
  connected: false,
  adviceStale: false,    // engine looked at a position the canvas no longer shows
  flashUntil: 0,         // shutter overlay on the camera, after a press read
  pressBusy: false,      // a press-read is in flight from this page
};

/* ------------------------------------------------------------ networking */

function connect() {
  const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
  const socket = new WebSocket(`${protocol}://${location.host}/ws`);

  socket.onopen = () => {
    state.connected = true;
    $('m-link').className = 'dot live';
  };
  socket.onmessage = (event) => {
    state.snapshot = JSON.parse(event.data);
    render();
  };
  socket.onclose = () => {
    state.connected = false;
    $('m-link').className = 'dot down';
    setStatus('Disconnected. Reconnecting…', 'warning');
    setTimeout(connect, 1500);
  };
  socket.onerror = () => socket.close();
}

async function post(path, body) {
  const response = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? null : JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`${path} -> ${response.status}`);
  return response.json();
}

/* --------------------------------------------------------- camera canvas */

function frameToCanvas(point, canvas, frame) {
  if (!frame.width || !frame.height) return null;
  return {
    x: (point[0] / frame.width) * canvas.width,
    y: (point[1] / frame.height) * canvas.height,
  };
}

function canvasToFrame(event, canvas, frame) {
  const rect = canvas.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * frame.width;
  const y = ((event.clientY - rect.top) / rect.height) * frame.height;
  return { x, y };
}

function drawCamera() {
  const canvas = ui.camera;
  const ctx = canvas.getContext('2d');
  const feed = ui.feed;

  if (feed.naturalWidth && feed.complete) {
    if (canvas.width !== feed.naturalWidth || canvas.height !== feed.naturalHeight) {
      canvas.width = feed.naturalWidth;
      canvas.height = feed.naturalHeight;
    }
    try {
      ctx.drawImage(feed, 0, 0, canvas.width, canvas.height);
    } catch (error) {
      /* A frame can be mid-decode; keep whatever is already on the canvas. */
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

  const snapshot = state.snapshot;
  if (!snapshot || !snapshot.frame.width) return;

  const frame = snapshot.frame;
  const corners = snapshot.board.corners;
  const labels = snapshot.board.corner_labels;
  const scale = canvas.width / frame.width;

  // Grid comes from the server so the browser never recomputes the homography.
  if (snapshot.board.calibrated) {
    ctx.save();
    ctx.lineWidth = Math.max(1, 1.2 * scale);
    ctx.strokeStyle = 'rgba(255, 255, 255, .45)';
    snapshot.board.grid.forEach((line, index) => {
      const edge = index < 4 || index >= snapshot.board.grid.length - 4;
      ctx.strokeStyle = edge ? 'rgba(120, 190, 255, .95)' : 'rgba(255, 255, 255, .38)';
      ctx.lineWidth = (edge ? 2.2 : 1.1) * scale;
      ctx.beginPath();
      ctx.moveTo(line[0][0] * scale, line[0][1] * scale);
      ctx.lineTo(line[1][0] * scale, line[1][1] * scale);
      ctx.stroke();
    });
    ctx.restore();
  }

  corners.forEach((corner, index) => {
    const point = frameToCanvas(corner, canvas, frame);
    if (!point) return;
    const radius = 9 * scale;
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(10, 12, 16, .75)';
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

  // The press is the whole move input, so it gets a visible acknowledgement:
  // this frame is the one that was read.
  const remaining = state.flashUntil - performance.now();
  if (remaining > 0) {
    ctx.save();
    ctx.fillStyle = `rgba(255, 255, 255, ${(remaining / 420) * 0.35})`;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
  }

  if (state.mode === 'picking' && state.pointer) {
    ctx.save();
    ctx.strokeStyle = 'rgba(124, 194, 255, .8)';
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

/* ------------------------------------------------------------- sim board */

const GLYPHS = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' };

function parsePlacement(placement) {
  const squares = {};
  const ranks = placement.split(' ')[0].split('/');
  ranks.forEach((rank, rankIndex) => {
    let file = 0;
    for (const token of rank) {
      if (token >= '1' && token <= '8') {
        file += Number(token);
      } else {
        squares[`${'abcdefgh'[file]}${8 - rankIndex}`] = token;
        file += 1;
      }
    }
  });
  return squares;
}

function squareToCell(name, blackAtBottom) {
  const file = name.charCodeAt(0) - 97;
  const rank = Number(name[1]) - 1;
  return blackAtBottom ? { col: 7 - file, row: rank } : { col: file, row: 7 - rank };
}

function drawArrow(ctx, from, to, size, color, alpha) {
  const head = size * 0.30;
  const angle = Math.atan2(to.y - from.y, to.x - from.x);
  const tip = { x: to.x - Math.cos(angle) * head * 0.55, y: to.y - Math.sin(angle) * head * 0.55 };

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineCap = 'round';
  ctx.lineWidth = size * 0.14;
  ctx.globalAlpha = alpha === undefined ? 0.88 : alpha;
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
  const canvas = ui.sim;
  const ctx = canvas.getContext('2d');
  const size = canvas.width;
  const cell = size / 8;
  const snapshot = state.snapshot;

  ctx.clearRect(0, 0, size, size);

  // The simulation is always drawn from White's side. It shows the position,
  // not the camera: how the board happens to be turned under the lens is the
  // mapper's business and would only make this canvas jump around.
  const blackAtBottom = false;
  const placement = snapshot
    ? (state.source === 'tracked' ? snapshot.game.fen : snapshot.game.observed_fen)
    : '8/8/8/8/8/8/8/8';
  const squares = parsePlacement(placement || '8/8/8/8/8/8/8/8');

  for (let row = 0; row < 8; row += 1) {
    for (let col = 0; col < 8; col += 1) {
      ctx.fillStyle = (row + col) % 2 === 0 ? '#eef1f6' : '#c6cfdc';
      ctx.fillRect(col * cell, row * cell, cell, cell);
    }
  }

  // Coordinates along the two outer edges.
  ctx.font = `500 ${cell * 0.17}px ui-sans-serif, sans-serif`;
  ctx.fillStyle = 'rgba(21, 24, 29, .45)';
  for (let i = 0; i < 8; i += 1) {
    const file = blackAtBottom ? 'hgfedcba'[i] : 'abcdefgh'[i];
    const rank = blackAtBottom ? i + 1 : 8 - i;
    ctx.fillText(file, i * cell + cell * 0.08, size - cell * 0.08);
    ctx.fillText(String(rank), size - cell * 0.20, i * cell + cell * 0.25);
  }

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

  // Arrows belong to the position the engine actually looked at. Detection
  // jitters frame to frame, so rather than dropping them the moment the board
  // disagrees, draw them faint and say so beside the move.
  const advice = snapshot ? snapshot.advice : null;
  const analysed = advice && advice.board_fen ? advice.board_fen : null;
  state.adviceStale = Boolean(analysed) && analysed !== (placement || '').split(' ')[0];

  if (analysed) {
    const center = (name) => {
      const { col, row } = squareToCell(name, blackAtBottom);
      return { x: col * cell + cell / 2, y: row * cell + cell / 2 };
    };
    const alpha = state.adviceStale ? 0.28 : 0.88;
    const best = (side) => (advice[side] && advice[side].length ? advice[side][0] : null);
    const white = best('white');
    const black = best('black');
    if (white) {
      drawArrow(ctx, center(white.from_square), center(white.to_square), cell, '#15803d', alpha);
    }
    if (black) {
      drawArrow(ctx, center(black.from_square), center(black.to_square), cell, '#c2410c', alpha);
    }
  }
}

/* ---------------------------------------------------------------- render */

function formatClock(ms) {
  const total = Math.max(0, Math.round(ms / 1000));
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  if (minutes >= 10) return `${minutes}:${String(seconds).padStart(2, '0')}`;
  const tenths = Math.floor((Math.max(0, ms) % 1000) / 100);
  return total < 20
    ? `${minutes}:${String(seconds).padStart(2, '0')}.${tenths}`
    : `${minutes}:${String(seconds).padStart(2, '0')}`;
}

function setStatus(message, kind) {
  $('status-text').textContent = message;
  $('status-dot').className = `status-dot ${kind || ''}`;
}

function renderAdvice(side, elementId) {
  const snapshot = state.snapshot;
  const list = snapshot && snapshot.advice ? snapshot.advice[side] : null;
  const move = list && list.length ? list[0] : null;
  $(elementId).textContent = move ? move.san : '—';
  $(elementId).style.opacity = move && state.adviceStale ? '.5' : '1';
  $(`${elementId}-eval`).textContent = move ? move.evaluation : '';
  $(`${elementId}-line`).textContent = move
    ? (state.adviceStale ? `${move.line}  ·  board has changed since` : move.line)
    : '';
}

function renderEvalBar() {
  const snapshot = state.snapshot;
  const list = snapshot && snapshot.advice ? snapshot.advice.white : null;
  const move = list && list.length ? list[0] : null;
  let fraction = 0.5;
  if (move) {
    if (move.mate_in !== null && move.mate_in !== undefined) {
      fraction = move.mate_in > 0 ? 1 : 0;
    } else if (move.score_cp !== null && move.score_cp !== undefined) {
      fraction = 1 / (1 + Math.exp(-move.score_cp / 320));
    }
  }
  $('evalfill').style.height = `${(fraction * 100).toFixed(1)}%`;
}

/* ------------------------------------------------------------ audio cues
 *
 * The websocket carries state, not events, so every sound is a transition
 * between two consecutive snapshots. The first snapshot only seeds the
 * comparison -- opening the page must not replay the game so far.
 */

const audio = {
  previous: null,
  lowWarned: { white: false, black: false },
  tickSecond: null,
};

/** When the last press-read landed, so the shutter fires once per reading. */
function captureAt(snapshot) {
  const last = snapshot.capture && snapshot.capture.last;
  return last ? last.at : null;
}

/** Half-moves since the start, read off the FEN -- a counter the server already keeps. */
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

function fireCues(snapshot) {
  const previous = audio.previous;
  audio.previous = snapshot;
  if (!previous) return;

  const { game, clock, board } = snapshot;
  const ply = plyOf(game.fen);
  const plyBefore = plyOf(previous.game.fen);
  const moved = ply !== null && plyBefore !== null && ply > plyBefore;
  const restarted = ply !== null && plyBefore !== null && ply < plyBefore;
  const ended = Boolean(game.outcome) && !previous.game.outcome;

  if (restarted) {
    audio.lowWarned.white = false;
    audio.lowWarned.black = false;
  }

  if (moved) {
    const san = game.last_move || '';
    Sound.play(cueForSan(san));
    if (!ended && san.endsWith('+')) setTimeout(() => Sound.play('check'), 110);
  } else if (!restarted
             && (clock.turn !== previous.clock.turn
                 || clock.running !== previous.clock.running)) {
    Sound.play('press');
  }

  if (ended) setTimeout(() => Sound.play('gameOver'), moved ? 170 : 0);
  if (clock.flagged && !previous.clock.flagged) Sound.play('flag');
  if (board.calibrated && !previous.board.calibrated) Sound.play('calibrated');

  // One tick a second through the last ten, and a single warning at thirty.
  const live = clock.turn === 'white' ? clock.white_ms : clock.black_ms;
  if (clock.running && !clock.flagged && live > 0 && live < 10000) {
    const second = Math.ceil(live / 1000);
    if (second !== audio.tickSecond) {
      audio.tickSecond = second;
      Sound.play('tick');
    }
  } else {
    audio.tickSecond = null;
  }

  ['white', 'black'].forEach((side) => {
    const remaining = side === 'white' ? clock.white_ms : clock.black_ms;
    if (remaining > 30000) {
      audio.lowWarned[side] = false;
    } else if (clock.running && clock.turn === side
               && remaining > 10000 && !audio.lowWarned[side]) {
      audio.lowWarned[side] = true;
      Sound.play('lowTime');
    }
  });

  // A press-read is one snapshot-to-snapshot change like any other. The move
  // it commits already sounded above, so the shutter only ever reports *that
  // the board was read* -- including when it read nothing.
  const readAt = captureAt(snapshot);
  if (readAt && readAt !== captureAt(previous)) {
    state.flashUntil = performance.now() + 420;
    if (!moved) Sound.play('shutter');
  }

  const at = snapshot.advice && snapshot.advice.at;
  if (at && at !== (previous.advice && previous.advice.at)) Sound.play('analysis');

  if (snapshot.status.kind === 'warning'
      && snapshot.status.message !== previous.status.message) {
    Sound.play('warning');
  }
}

function render() {
  const snapshot = state.snapshot;
  if (!snapshot) return;

  fireCues(snapshot);

  $('m-fps').textContent = snapshot.fps.toFixed(1);
  $('m-pieces').textContent = snapshot.pieces.length;
  $('m-engine').textContent = snapshot.settings.engine ? 'stockfish' : 'heuristic';

  const tag = $('cal-tag');
  if (snapshot.board.detecting) {
    tag.textContent = 'detecting…';
    tag.className = 'tag busy';
  } else if (snapshot.board.calibrated) {
    const labels = snapshot.board.corner_labels || [];
    tag.textContent = labels.length === 4 ? `${labels[3]} nearest` : 'locked';
    tag.className = 'tag ok';
  } else {
    tag.textContent = `${snapshot.board.corners.length}/4 corners`;
    tag.className = 'tag';
  }

  const clock = snapshot.clock;
  $('time-white').textContent = formatClock(clock.white_ms);
  $('time-black').textContent = formatClock(clock.black_ms);
  ['white', 'black'].forEach((side) => {
    const element = $(`clock-${side}`);
    const ms = side === 'white' ? clock.white_ms : clock.black_ms;
    element.className = 'clock-side'
      + (clock.turn === side && clock.running ? ' active' : '')
      + (clock.flagged === side ? ' flagged' : '')
      + (ms < 30000 ? ' low' : '');
  });
  $('btn-clock').textContent = clock.running ? 'Pause clock' : 'Start clock';

  const reading = state.pressBusy || Boolean(snapshot.capture && snapshot.capture.capturing);
  const press = $('btn-press');
  press.textContent = reading ? 'Reading…' : 'Press & read';
  press.disabled = reading;

  renderAdvice('white', 'adv-white');
  renderAdvice('black', 'adv-black');
  renderEvalBar();

  $('fen').textContent = state.source === 'tracked'
    ? snapshot.game.fen
    : snapshot.game.observed_fen;

  const meta = [];
  if (snapshot.game.last_move) meta.push(`last: ${snapshot.game.last_move}`);
  if (snapshot.game.check) meta.push('check');
  if (snapshot.game.outcome) meta.push(`result ${snapshot.game.outcome}`);
  const last = snapshot.capture && snapshot.capture.last;
  if (last) {
    meta.push(last.committed
      ? `read ${last.san}${last.relaxed ? '?' : ''} from ${last.frames} frames`
      : `read nothing (${last.reason})`);
  }
  meta.push(`conf ${snapshot.settings.confidence.toFixed(2)}`);
  $('status-meta').textContent = meta.join(' · ');

  setStatus(snapshot.status.message, snapshot.status.kind);
}

function loop() {
  drawCamera();
  drawSim();
  requestAnimationFrame(loop);
}

/* -------------------------------------------------------------- controls */

function setMode(mode) {
  state.mode = mode;
  ui.camera.classList.toggle('picking', mode === 'picking');
  $('btn-pick').classList.toggle('active', mode === 'picking');
  ui.cameraHint.hidden = mode !== 'picking';
  if (mode === 'picking') {
    const placed = state.snapshot ? state.snapshot.board.corners.length : 0;
    ui.cameraHint.textContent = `Click corner ${Math.min(placed + 1, 4)} of 4 — go clockwise`;
  }
}

function wireCamera() {
  const canvas = ui.camera;

  canvas.addEventListener('mousedown', async (event) => {
    const snapshot = state.snapshot;
    if (!snapshot || !snapshot.frame.width) return;
    const point = canvasToFrame(event, canvas, snapshot.frame);

    if (state.mode === 'picking') {
      const result = await post('/api/board/corner', point);
      if (result.count >= 4) setMode('idle');
      else ui.cameraHint.textContent = `Click corner ${result.count + 1} of 4 — go clockwise`;
      return;
    }

    const radius = Math.max(18, snapshot.frame.width * 0.02);
    const index = snapshot.board.corners.findIndex(
      (c) => Math.hypot(c[0] - point.x, c[1] - point.y) < radius
    );
    if (index >= 0) {
      state.drag = { index };
      canvas.classList.add('grabbing');
    }
  });

  canvas.addEventListener('mousemove', (event) => {
    const snapshot = state.snapshot;
    if (!snapshot || !snapshot.frame.width) return;
    const point = canvasToFrame(event, canvas, snapshot.frame);
    state.pointer = point;
    if (state.drag) {
      post('/api/board/corner/move', { index: state.drag.index, ...point, persist: false })
        .catch(() => {});
    }
  });

  const endDrag = (event) => {
    if (!state.drag) return;
    const snapshot = state.snapshot;
    const point = canvasToFrame(event, ui.camera, snapshot.frame);
    post('/api/board/corner/move', { index: state.drag.index, ...point, persist: true })
      .catch(() => {});
    state.drag = null;
    ui.camera.classList.remove('grabbing');
  };
  canvas.addEventListener('mouseup', endDrag);
  canvas.addEventListener('mouseleave', (event) => {
    state.pointer = null;
    endDrag(event);
  });
}

function wireButtons() {
  $('btn-detect').addEventListener('click', async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    button.textContent = 'Detecting…';
    setStatus('Running SLID → LAPS → CPS…', '');
    try {
      const result = await post('/api/board/auto-detect');
      if (!result.found) setStatus('Board not found — click the four corners instead.', 'warning');
    } finally {
      button.disabled = false;
      button.textContent = 'Auto-detect board';
    }
  });

  $('btn-pick').addEventListener('click', async () => {
    if (state.mode === 'picking') {
      setMode('idle');
      return;
    }
    await post('/api/board/clear');
    setMode('picking');
  });

  $('btn-flip').addEventListener('click', () => post('/api/board/rotate'));
  $('btn-clear').addEventListener('click', () => {
    setMode('idle');
    post('/api/board/clear');
  });

  $('btn-clock').addEventListener('click', () => {
    const running = state.snapshot && state.snapshot.clock.running;
    post(running ? '/api/clock/pause' : '/api/clock/start');
  });
  // Pressing the clock is also what reads the board, which is the whole
  // point -- the player never aims the camera, they just press as they would
  // on a real chess clock.
  $('btn-press').addEventListener('click', async () => {
    state.pressBusy = true;
    render();
    try {
      await post('/api/game/capture', { press: true });
    } finally {
      state.pressBusy = false;
      render();
    }
  });

  $('btn-clock-reset').addEventListener('click', () => post('/api/clock/reset', {}));

  $('btn-analyze').addEventListener('click', async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    button.textContent = 'Analyzing…';
    try {
      await post('/api/analyze', {});
    } finally {
      button.disabled = false;
      button.textContent = 'Analyze position';
    }
  });

  $('btn-newgame').addEventListener('click', () => post('/api/game/reset'));

  const conf = $('conf');
  conf.addEventListener('input', () => {
    $('conf-value').textContent = (conf.value / 100).toFixed(2);
  });
  conf.addEventListener('change', () =>
    post('/api/settings/confidence', { value: conf.value / 100 })
  );

  const soundButton = $('btn-sound');
  Sound.onChange((muted) => {
    soundButton.classList.toggle('muted', muted);
    soundButton.setAttribute('aria-pressed', String(!muted));
    soundButton.title = muted ? 'Sound off (M)' : 'Sound on (M)';
    $('sound-icon').textContent = muted ? '\u{1F507}' : '\u{1F50A}';
  });
  soundButton.addEventListener('click', () => Sound.toggle());

  document.querySelectorAll('#source-toggle .seg').forEach((button) => {
    button.addEventListener('click', () => {
      document.querySelectorAll('#source-toggle .seg').forEach((b) => b.classList.remove('active'));
      button.classList.add('active');
      state.source = button.dataset.source;
      render();
    });
  });

  window.addEventListener('keydown', (event) => {
    if (event.target.tagName === 'INPUT') return;
    if (event.code === 'Space') { event.preventDefault(); $('btn-analyze').click(); }
    if (event.key === 'a') $('btn-detect').click();
    if (event.key === 'f') $('btn-flip').click();
    if (event.key === 'c') $('btn-pick').click();
    if (event.key === 'm') Sound.toggle();
    if (event.key === 'p') $('btn-press').click();
  });
}

/* ------------------------------------------------------------------ boot */

// Browsers only let audio start from a user gesture; the first one arms it.
['pointerdown', 'keydown'].forEach((type) =>
  window.addEventListener(type, () => Sound.unlock(), { once: true, passive: true })
);

ui.feed.src = '/stream.mjpg';
wireCamera();
wireButtons();
connect();
requestAnimationFrame(loop);
