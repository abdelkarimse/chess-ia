# Chess Vision

Point a camera at a real chessboard and get a live, playable read of the
position: the board locates itself and keeps checking it is still right, the
pieces are recognised and placed from any angle, the game is followed move by
move, and an engine says what each side should play. No clicking.

One pipeline, one front-end: a browser interface.

```
chess-vision web        # browser UI at http://127.0.0.1:8000  (default)
chess-vision detect photo.jpg --out marked.jpg
```

## The interface

```
┌─ Chess Vision ───────────────── 24.1 fps · 32 pieces · stockfish ─┐
│ CAMERA                      │ SIMULATION        [Detected][Game]  │
│ ┌─────────────────────────┐ │ ┌─────────────────────────────────┐ │
│ │   live frame + 8x8 grid │ │ │ ▌  flat board, best-move arrows │ │
│ │   + piece boxes         │ │ │ ▌                               │ │
│ └─────────────────────────┘ │ └─────────────────────────────────┘ │
│ ┌ BLACK  4:21 ┬ WHITE 5:02 ┐ │  White  e4   +0.35                  │
│ └─────────────┴────────────┘ │  Black  e5   +0.41                  │
│ [Auto-detect][Corners][Flip] │  [Analyze position][New game]       │
└──────────────────────────────┴─────────────────────────────────────┘
  New game.                                              conf 0.38
```

A white, two-pane layout.

**Left — Camera.** The live frame with the detected 8×8 grid drawn over it,
piece boxes labelled with the square they map to, and a two-sided chess clock
with Fischer increment underneath.

The board is found and held automatically — see *Keeping the board* below. The
controls are overrides: *Auto-detect board* forces a fresh search, *Pick 4
corners* lets you place them yourself (which pins the board until you clear
it), *Rotate* turns the board a quarter turn if the automatic guess is wrong.
A corner can be dragged at any time. The calibration is saved to
`board_corners.npz`, and on the next run it is **checked against the camera
before it is trusted** rather than assumed still valid.

**Right — Simulation.** A flat 8×8 canvas showing either the position the
camera currently sees (*Detected*) or the game the tracker has been following
(*Game*), with an evaluation bar, the best move for each side drawn as an arrow,
the principal variation, and the FEN. Arrows are drawn only while the canvas is
showing the exact position the engine analysed.

Keyboard: `space` analyse, `a` auto-detect, `c` pick corners, `f` rotate,
`m` mute.

**Sound.** The websocket carries state rather than events, so every cue is a
transition between two consecutive snapshots: a piece landing, a capture,
castling, check, a clock press, one tick a second through the last ten, a
single warning at thirty, a flag, the board locking on, the engine answering,
and a failure. Opening the page is silent — the first snapshot only seeds the
comparison, it never replays the game so far.

Nothing is loaded from disk: each cue is synthesised in the browser
(`static/sound.js`), a knock being a noise burst through a bandpass filter and
a warning a shaped sine. Browsers refuse to start audio before the user has
interacted with the page, so the context is armed on the first click or
keypress; the speaker button in the top bar mutes, and the choice is
remembered.

## Keeping the board

Finding the board once is not the problem; *staying* right is. A calibration
written yesterday against a camera that has since been nudged reads the wrong
squares silently, and the move tracker will invent moves from it. So the board
is watched rather than set (`board/lock.py`), on its own thread, at two very
different costs:

| | cost | when |
| --- | --- | --- |
| **Validate** `refine.board_fit` scores the quad already in use | ~6 ms | twice a second, always |
| **Detect** the full geometric pipeline | 0.7–2.5 s | only when validation falls away |

`board_fit` warps the quad into a padded canvas and reuses the grid-lock's own
checkerboard-parity score. On synthetic boards, empty and populated, tilt 0.05
to 0.50, a correct quad scores **0.96–0.99**, a 20 px error at most **0.07**,
and a quad slid one whole square at most **0.28** — so the states separate
cleanly:

```
verifying -> a saved calibration is being checked, not trusted
searching -> "Looking for the board..."
locking   -> found one, waiting for consecutive detections to agree
locked    -> "Board locked."
lost      -> "Board moved -- re-locking..."   (grid still drawn, moves paused)
manual    -> you placed the corners; nothing automatic touches them
```

Two safety properties are worth naming. **Move following is gated on `locked`**,
so a bumped camera can no longer inject a phantom move — `lost` keeps drawing
the grid, because a hand crossing the board must not blank the UI, but it stops
committing moves. And **the lock never deletes `board_corners.npz`**; only your
own Clear button does.

Corner updates go through a 2 px deadband. Moving the mapper rebuilds the warp,
which invalidates the tracker's reference image — a stream of sub-pixel
corrections would keep resetting it and move detection would quietly stop.

## Where a piece is standing

A homography maps the board *plane*. Pieces stand above it, so from anywhere
but straight down the bottom of a piece's box is not where its square is. The
old code took the box's bottom-centre, lifted it by a fixed fraction of the box
width, and pushed that one point through the homography.

Instead, the camera pose is recovered from the four corners (`board/pose.py`)
and used to predict, for every (piece type, square) pair, the box that piece
*would* occupy if it stood there. Assignment is then a global one — a
rectangular linear assignment over all 64 squares (`pieces/assign.py`, via
`lap.lapjv`, 0.03 ms) — so two pieces can never claim the same square and a
detection nothing supports is left unassigned instead of overwriting something
real.

Three details carry most of the benefit:

* **No calibration is needed.** A chessboard is a square in perspective and its
  two grid directions are orthogonal, so their vanishing points give the focal
  length from the single view. Where that is degenerate — a board edge parallel
  in the image, so one vanishing point is at infinity — the focal is guessed
  instead, because that is also the direction with no foreshortening to get
  wrong.
* **The base comes from the homography, only the rise from the pose.** The
  plane mapping is exact whatever the focal length, while the pose is pinned
  only at the four corners. Anchoring the predicted box to the exact base cuts
  worst-case apex error from 0.69 squares to 0.20, and to 0.00 whenever the
  focal was recovered rather than guessed.
* **The bottom edge is weighted by how much of the piece is visible.** It is
  the most informative edge right up until a piece in front hides it, and then
  it is actively misleading — the box bottom becomes the occluder's top. The
  weight scales with the visible fraction, which handles both regimes without a
  threshold to tune.

Piece dimensions live in `pieces/shapes.py` in millimetres, scaled by one knob,
`square_mm` (default 57). A FIDE king is 95–102 mm on a 50–65 mm square, so it
stands about **1.7 squares** tall — assuming 1.0 would under-predict the apex by
40%, which is worse than not modelling height at all.

### Which way round is the board?

Orientation used to be one bool, `black_at_bottom`. That cannot express a
camera sitting beside the board, which sees it rotated 90°, and there was no
control that could fix it. It is now a quarter-turn count, 0–3, inferred from
where each army sits once the board is warped flat (`BoardMapper.infer_rotation`).
It returns nothing rather than guessing when the armies are too intermingled to
call — a ten-piece endgame, typically — so a wrong flip never happens silently.

`order_corners` sorts the corners clockwise *on screen*, which for a camera
above the board is the opposite handedness from the board's own. That is a
reflection, and no rotation undoes a reflection: it mirrors the files, so a1
reads as h1. The recovered pose already knows — if the camera comes out below
the playing surface, the winding is flipped — so the corner order is
canonicalised before the rotation is applied.

## Board detection

The detector implements Czyzewski, Laskowski & Wasik, *Chessboard and chess
piece recognition with the support of neural networks*
([arXiv:1708.03898](https://arxiv.org/abs/1708.03898)). It runs the paper's
three sub-processes, iterating on a cropped and re-warped image until the error
rate `E = 1 − A_F/A_0` falls below a threshold:

| Stage | File | What it does |
| --- | --- | --- |
| **SLID** | `board/slid.py` | *Boosting*: four CLAHE variants (low light, overexposure, underexposure, blur) each through Canny. *Grouping*: union-find over the paper's linking function, `γ = ¼(x₁+x₂+y₁+y₂)`, `Δ = t_Δ(a+b)`, `t_Δ = p·ω`, `ω = (π/2)·A^(−1/4)`. *Merging*: one Huber-fitted segment per group. |
| **LAPS** | `board/laps.py` | Every line intersection becomes a 21×21 patch: modified Otsu, then the geometric four-rhomboid test. Patches it cannot resolve fall through to a saddle-point response. |
| **CPS** | `board/cps.py` | Clusters the lattice points, estimates `α = √(A_G)/7`, and maximises the paper's density function `P(F) = (L⁴/A_F²)·W₃(k)·W₅(l)` over candidate frames. |
| **Grid lock** | `board/refine.py` | Snaps the frame onto the exact playing surface. |

Three places depart from a literal reading of the paper, each for a reason the
paper's own figures show:

* **Line families come from vanishing-point RANSAC, not an angle window.** A
  chessboard's diagonals thread plenty of lattice points, and under perspective
  no angle window separates them from grid lines. Lines of one grid direction
  are concurrent; diagonals join neither pencil.
* **Frames are built from the outermost lines of each family.** LAPS accepts
  X-junctions, so it finds the *inner* 7×7 lattice and never the board edge —
  exactly as the paper notes. Maximising `P(F)` alone then collapses the frame
  onto the piece-free middle of a populated board, because `L⁴/A_F²` rewards
  density. Coverage decides first, `P(F)` breaks ties.
* **The grid lock replaces "expand the detected grid outward".** It warps the
  frame into a padded canvas and fits a 9-line comb on three signals: every line
  on gradient energy, every midpoint *off* it (which rules out a comb that skips
  every other grid line), and the 64 cells alternating light and dark while the
  ring of cells just outside does not (which pins the comb to the board edge
  rather than letting it slide onto the decorative rim).

The CNN the paper trains on LATCHESS21 is not shipped — those weights are not
part of this repository. `LatticePointDetector` takes a `classifier` callable if
you have one; without it the saddle-point response stands in.

`board/segmenter.py` is a fallback for when the geometry fails outright: a
YOLO-World box into SAM, then the same grid lock.

### Accuracy

Three benchmarks, none of which needs a camera, model weights or a network.

**`tools/benchmark_assignment.py`** — the one that matters. It renders boards
with a real 3-D camera, hands the *ground-truth* boxes to each mapping method
(so the geometry is isolated from the detector's own errors) and counts correct
squares over 7 elevations × 5 azimuths × 3 rolls × 2 noise levels × 3
positions:

```
 elevation   pieces   old anchor   pose+assign
       75°     1860        99.1%        100.0%
       45°     1860        70.6%        100.0%
       25°     1854        66.5%        100.0%
       12°     1691        48.2%         99.4%

   overall    12833        71.9%         99.9%
```

**`tools/benchmark_board3d.py`** — board corners with *solid* pieces, which
hide the board edges the geometric detector needs. Every quad it produces is
either accurate to within 0.14 squares or scored low enough that the lock
rejects it; the one hard case (a low camera over a full board, 1.27 squares
out) scores 0.008 and is refused rather than locked onto. That case is what the
trained corner model below is for.

**`tools/benchmark_detector.py`** renders boards with known corners — empty and
populated, tilted, rotated, blurred, under harsh light, with dark and pale rims
— and measures the corner error. No camera or model weights needed:

```
$ python tools/benchmark_detector.py
flat empty         ok  err=    2.9px max=    4.1   0.66s  slid-laps-cps
flat full          ok  err=    3.0px max=    4.4   2.45s  slid-laps-cps
steep full         ok  err=    4.7px max=    7.6   2.15s  slid-laps-cps
...
11/11 within 20px   median=3.6px
```

## Layout

```
src/chess_vision/
  config.py          every tunable constant, as frozen dataclasses
  camera.py          threaded grabber; replays a still image if the source is one
  pipeline.py        the one background loop; owns everything, exposes a snapshot dict
  cli.py             web | detect
  board/
    slid.py laps.py cps.py    the three stages of arXiv:1708.03898
    refine.py                 grid lock onto the playable 8x8, and board_fit
    lock.py                   finds the board and keeps checking it
    pose.py                   camera pose from the four corners
    detector.py               the iterative driver
    segmenter.py              YOLO-World + SAM fallback
    mapper.py                 homography, pixel <-> square, calibration file
    geometry.py               shared primitives
  pieces/
    detector.py        YOLO inference, base-point anchoring, de-duplication
    assign.py          predicted piece boxes -> one global square assignment
    shapes.py          how big the pieces actually are, in millimetres
    labels.py          model class names -> python-chess pieces
  game/
    tracker.py         EMA smoothing of per-square observations
    moves.py           legal-move matching, repairing a position vision can see
    engine.py          Stockfish via UCI, with a material-count fallback
    clock.py           two-sided clock with increment
  web/
    server.py          FastAPI: MJPEG stream, state websocket, command endpoints
    static/            index.html, style.css, app.js
tests/
  test_mapper_rotation.py     the 4-way rotation table, pinned
tools/
  _scene.py                   synthetic boards with a real 3-D camera
  benchmark_detector.py
  benchmark_assignment.py
  benchmark_board3d.py
```

`VisionPipeline` is the only object either front-end talks to. It runs one
thread: grab a frame, detect pieces, map them to squares, smooth, follow the
game, render the annotated frame. Everything else reads `pipeline.snapshot()`,
which is already JSON-shaped.

## Running it

Requires a YOLO piece model at `models/best.pt` (or `best.pt`). Stockfish is
found on `PATH` if installed; without it the advisor falls back to a material
count.

```bash
uv sync
uv run chess-vision web --source http://192.168.1.50:4747/video
uv run chess-vision web --source 0            # a webcam
uv run chess-vision web --source photo.jpg    # replay a still, for testing
```

Set the camera, model, thresholds, clock and port in `src/chess_vision/config.py`,
or override the common ones on the command line (`--source`, `--model`,
`--conf`, `--host`, `--port`).

### HTTP API

| Method | Path | |
| --- | --- | --- |
| `GET` | `/` | the interface |
| `GET` | `/stream.mjpg` | annotated camera stream |
| `GET` | `/snapshot.jpg` | one high-quality frame |
| `GET` | `/api/state` | full state as JSON |
| `WS` | `/ws` | the same, pushed at 8 Hz |
| `POST` | `/api/board/auto-detect` | run the detector on the current frame |
| `POST` | `/api/board/corner` · `/corner/move` · `/corners` · `/clear` · `/rotate` | calibration |
| `POST` | `/api/analyze` | engine advice for both sides |
| `POST` | `/api/game/reset` · `/auto-move` | game control |
| `POST` | `/api/clock/start` · `/pause` · `/press` · `/reset` | clock |
| `POST` | `/api/settings/confidence` | detection threshold |

Interactive docs at `/api/docs`.
