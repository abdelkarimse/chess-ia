/* Chess Vision -- audio feedback.
 *
 * Every sound is synthesised in the browser: a chessboard clack is a short
 * noise burst through a bandpass filter, a warning is a shaped sine. That
 * keeps the repository free of binary assets and the page free of extra
 * requests, and it lets one knob -- the master gain -- cover every cue.
 *
 * Browsers refuse to start an AudioContext before the user has interacted
 * with the page, so the context is created lazily and resumed on the first
 * gesture; until then every call is a no-op rather than an exception.
 */
'use strict';

const Sound = (() => {
  const STORAGE_KEY = 'chess-vision.muted';

  let context = null;
  let master = null;
  let noise = null;          // one second of white noise, reused by every clack
  let muted = localStorage.getItem(STORAGE_KEY) === '1';
  const listeners = new Set();

  function ensure() {
    if (context) return context;
    const Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) return null;
    context = new Ctor();
    master = context.createGain();
    master.gain.value = 0.9;
    master.connect(context.destination);

    const frames = context.sampleRate;
    noise = context.createBuffer(1, frames, context.sampleRate);
    const data = noise.getChannelData(0);
    for (let i = 0; i < frames; i += 1) data[i] = Math.random() * 2 - 1;
    return context;
  }

  /** Resume the context from inside a user gesture. Safe to call repeatedly. */
  function unlock() {
    const ctx = ensure();
    if (ctx && ctx.state === 'suspended') ctx.resume().catch(() => {});
  }

  function ready() {
    const ctx = ensure();
    return !muted && ctx && ctx.state === 'running' ? ctx : null;
  }

  /* ------------------------------------------------------------ voices */

  /** A wooden knock: filtered noise with a fast exponential decay. */
  function clack(ctx, { at = 0, gain = 0.6, frequency = 900, q = 1.4, decay = 0.09 } = {}) {
    const start = ctx.currentTime + at;
    const source = ctx.createBufferSource();
    source.buffer = noise;
    source.playbackRate.value = 1;

    const band = ctx.createBiquadFilter();
    band.type = 'bandpass';
    band.frequency.value = frequency;
    band.Q.value = q;

    const envelope = ctx.createGain();
    envelope.gain.setValueAtTime(gain, start);
    envelope.gain.exponentialRampToValueAtTime(0.0001, start + decay);

    source.connect(band).connect(envelope).connect(master);
    source.start(start);
    source.stop(start + decay + 0.02);
  }

  /** A shaped tone. `to` bends the pitch, which is what makes a cue feel up or down. */
  function tone(ctx, {
    at = 0, frequency = 440, to = null, gain = 0.22,
    duration = 0.16, type = 'sine', attack = 0.006,
  } = {}) {
    const start = ctx.currentTime + at;
    const oscillator = ctx.createOscillator();
    oscillator.type = type;
    oscillator.frequency.setValueAtTime(frequency, start);
    if (to !== null) oscillator.frequency.exponentialRampToValueAtTime(to, start + duration);

    const envelope = ctx.createGain();
    envelope.gain.setValueAtTime(0.0001, start);
    envelope.gain.exponentialRampToValueAtTime(gain, start + attack);
    envelope.gain.exponentialRampToValueAtTime(0.0001, start + duration);

    oscillator.connect(envelope).connect(master);
    oscillator.start(start);
    oscillator.stop(start + duration + 0.02);
  }

  /* -------------------------------------------------------------- cues */

  const cues = {
    /** A quiet piece landing on a square. */
    move(ctx) {
      clack(ctx, { frequency: 820, gain: 0.55, decay: 0.085 });
      tone(ctx, { frequency: 180, to: 120, gain: 0.07, duration: 0.07, type: 'triangle' });
    },

    /** Heavier and a touch dirtier than a quiet move. */
    capture(ctx) {
      clack(ctx, { frequency: 520, gain: 0.75, q: 0.9, decay: 0.13 });
      clack(ctx, { at: 0.035, frequency: 1500, gain: 0.3, q: 2.2, decay: 0.06 });
      tone(ctx, { frequency: 150, to: 90, gain: 0.1, duration: 0.1, type: 'triangle' });
    },

    /** Rook and king, so two knocks. */
    castle(ctx) {
      clack(ctx, { frequency: 760, gain: 0.5, decay: 0.08 });
      clack(ctx, { at: 0.11, frequency: 640, gain: 0.55, decay: 0.1 });
    },

    /** Two rising notes: something needs attention. */
    check(ctx) {
      tone(ctx, { frequency: 760, gain: 0.2, duration: 0.1, type: 'square' });
      tone(ctx, { at: 0.11, frequency: 1120, gain: 0.2, duration: 0.14, type: 'square' });
    },

    /** The game is over: a falling three-note figure. */
    gameOver(ctx) {
      tone(ctx, { frequency: 660, gain: 0.2, duration: 0.18 });
      tone(ctx, { at: 0.17, frequency: 520, gain: 0.2, duration: 0.18 });
      tone(ctx, { at: 0.34, frequency: 392, gain: 0.24, duration: 0.42 });
    },

    /** The clock button. Mechanical, very short. */
    press(ctx) {
      clack(ctx, { frequency: 2400, gain: 0.35, q: 3.0, decay: 0.035 });
    },

    /** The camera read the board: a shutter, so two clicks very close together. */
    shutter(ctx) {
      clack(ctx, { frequency: 1800, gain: 0.3, q: 2.6, decay: 0.03 });
      clack(ctx, { at: 0.055, frequency: 1200, gain: 0.26, q: 2.0, decay: 0.045 });
    },

    /** One second gone while the clock is low. */
    tick(ctx) {
      clack(ctx, { frequency: 3000, gain: 0.16, q: 4.0, decay: 0.025 });
    },

    /** Under thirty seconds. */
    lowTime(ctx) {
      tone(ctx, { frequency: 880, gain: 0.16, duration: 0.1, type: 'triangle' });
      tone(ctx, { at: 0.13, frequency: 880, gain: 0.16, duration: 0.1, type: 'triangle' });
    },

    /** A flag fell. */
    flag(ctx) {
      tone(ctx, { frequency: 240, to: 110, gain: 0.26, duration: 0.5, type: 'sawtooth' });
      tone(ctx, { at: 0.08, frequency: 180, to: 90, gain: 0.18, duration: 0.5, type: 'square' });
    },

    /** The board is locked: a confident two-note rise. */
    calibrated(ctx) {
      tone(ctx, { frequency: 587, gain: 0.18, duration: 0.12 });
      tone(ctx, { at: 0.1, frequency: 880, gain: 0.2, duration: 0.22 });
    },

    /** The engine came back with an answer. */
    analysis(ctx) {
      tone(ctx, { frequency: 1320, gain: 0.13, duration: 0.1 });
      tone(ctx, { at: 0.07, frequency: 1760, gain: 0.1, duration: 0.14 });
    },

    /** Something did not work. */
    warning(ctx) {
      tone(ctx, { frequency: 420, to: 300, gain: 0.2, duration: 0.22, type: 'sawtooth' });
    },
  };

  function play(name) {
    const ctx = ready();
    if (!ctx) return false;
    const cue = cues[name];
    if (!cue) return false;
    try {
      cue(ctx);
      return true;
    } catch (error) {
      return false;   // an audio glitch must never break the render loop
    }
  }

  /* ------------------------------------------------------------- mute */

  function setMuted(value) {
    muted = Boolean(value);
    localStorage.setItem(STORAGE_KEY, muted ? '1' : '0');
    listeners.forEach((fn) => fn(muted));
    if (!muted) {
      unlock();
      play('press');   // confirm the speaker works, at the lowest possible cost
    }
  }

  return {
    play,
    unlock,
    isMuted: () => muted,
    setMuted,
    toggle: () => setMuted(!muted),
    onChange: (fn) => { listeners.add(fn); fn(muted); },
    names: () => Object.keys(cues),
  };
})();
