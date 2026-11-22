"""Benchmark the board detector against synthetic photos with known corners.

Renders a chessboard, puts it on a desk under uneven light, warps it into
perspective, and checks how close the detector lands to the true playable
corners. No camera, no model weights, no network.

    python tools/benchmark_detector.py [output-directory]

Every case writes <name>.png and <name>_det.png, the latter overlaying the
ground truth in green and the detection in amber.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess_vision.board import ChessboardDetector          # noqa: E402
from chess_vision.board.geometry import order_corners      # noqa: E402

TOLERANCE_PX = 20.0

def make(seed, tilt, rot, rim_bgr, light_amp, pieces, cell=80, rim=70, blur=0):
    rng = np.random.default_rng(seed)
    play = cell*8; size = play + 2*rim
    img = np.full((size,size,3), rim_bgr, np.uint8)
    for r in range(8):
        for c in range(8):
            shade = (238,240,243) if (r+c)%2==0 else (96,124,158)
            img[rim+r*cell:rim+(r+1)*cell, rim+c*cell:rim+(c+1)*cell] = shade
    if pieces:
        rows = list(range(2))+list(range(6,8)) if pieces=="full" else [0,7]
        for r in rows:
            for c in range(8):
                y,x = rim+r*cell+cell//2, rim+c*cell+cell//2
                white = r>=4
                cv2.circle(img,(x,y-10),26,(245,245,245) if white else (28,28,30),-1,cv2.LINE_AA)
                cv2.circle(img,(x,y-10),26,(70,70,70),2,cv2.LINE_AA)
                cv2.ellipse(img,(x,y+16),(28,10),0,0,360,(225,225,225) if white else (20,20,22),-1,cv2.LINE_AA)
    W,H = 1280,900
    scene = np.full((H,W,3),(168,176,186),np.uint8)
    src = np.float32([[0,0],[size,0],[size,size],[0,size]])
    dst = np.float32([[330+tilt*260,90],[950-tilt*260,90],[1120,800],[160,800]])
    cx,cy = dst[:,0].mean(), dst[:,1].mean()
    th = np.deg2rad(rot); Rm = np.float32([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    dst = (dst-[cx,cy]) @ Rm.T + [cx,cy]
    M = cv2.getPerspectiveTransform(src,dst.astype(np.float32))
    warped = cv2.warpPerspective(img,M,(W,H))
    mask = cv2.warpPerspective(np.full((size,size),255,np.uint8),M,(W,H))
    scene[mask>0] = warped[mask>0]
    gy,gx = np.mgrid[0:H,0:W].astype(np.float32)
    light = (1-light_amp*0.5) + light_amp*np.exp(-(((gx-420)**2)/7e5+((gy-250)**2)/5e5))
    scene = np.clip(scene.astype(np.float32)*light[...,None],0,255)
    scene = np.clip(scene+rng.normal(0,4.0,scene.shape),0,255).astype(np.uint8)
    if blur: scene = cv2.GaussianBlur(scene,(blur,blur),0)
    inner = np.float32([[rim,rim],[size-rim,rim],[size-rim,size-rim],[rim,size-rim]])
    truth = cv2.perspectiveTransform(inner.reshape(1,4,2),M)[0]
    return scene, order_corners(truth)

CASES = [
    ("flat empty",        dict(tilt=0.05, rot=0,  rim_bgr=(58,86,125),  light_amp=0.45, pieces=None)),
    ("flat full",         dict(tilt=0.05, rot=0,  rim_bgr=(58,86,125),  light_amp=0.45, pieces="full")),
    ("tilt full",         dict(tilt=0.18, rot=0,  rim_bgr=(58,86,125),  light_amp=0.45, pieces="full")),
    ("steep full",        dict(tilt=0.32, rot=0,  rim_bgr=(58,86,125),  light_amp=0.45, pieces="full")),
    ("rot 8deg full",     dict(tilt=0.15, rot=8,  rim_bgr=(58,86,125),  light_amp=0.45, pieces="full")),
    ("rot -12deg full",   dict(tilt=0.15, rot=-12,rim_bgr=(58,86,125),  light_amp=0.45, pieces="full")),
    ("dark rim full",     dict(tilt=0.15, rot=3,  rim_bgr=(28,30,34),   light_amp=0.45, pieces="full")),
    ("pale rim empty",    dict(tilt=0.15, rot=0,  rim_bgr=(205,210,215),light_amp=0.45, pieces=None)),
    ("harsh light full",  dict(tilt=0.15, rot=0,  rim_bgr=(58,86,125),  light_amp=1.10, pieces="full")),
    ("blurred full",      dict(tilt=0.15, rot=0,  rim_bgr=(58,86,125),  light_amp=0.45, pieces="full", blur=5)),
    ("back ranks only",   dict(tilt=0.20, rot=5,  rim_bgr=(58,86,125),  light_amp=0.45, pieces="back")),
]

out = sys.argv[1] if len(sys.argv) > 1 else "benchmark-out"
Path(out).mkdir(parents=True, exist_ok=True)
det = ChessboardDetector()
errs = []
for i,(name,kw) in enumerate(CASES):
    img, truth = make(100+i, **kw)
    cv2.imwrite(f"{out}/b{i:02d}.png", img)
    r = det.detect(img)
    if not r.found:
        print(f"{name:18s} NOT FOUND"); errs.append(1e9); continue
    e = np.linalg.norm(order_corners(r.quad)-truth, axis=1)
    errs.append(e.mean())
    flag = "ok " if e.mean() < TOLERANCE_PX else "BAD"
    print(f"{name:18s} {flag} err={e.mean():7.1f}px max={e.max():7.1f}  {r.elapsed_s:5.2f}s  {r.method}")
    ann = img.copy()
    cv2.polylines(ann,[np.int32(truth).reshape(-1,1,2)],True,(90,255,90),2,cv2.LINE_AA)
    cv2.polylines(ann,[np.int32(r.quad).reshape(-1,1,2)],True,(60,200,255),3,cv2.LINE_AA)
    cv2.imwrite(f"{out}/b{i:02d}_det.png", ann)
good = sum(1 for e in errs if e < TOLERANCE_PX)
print(f"\n{good}/{len(CASES)} within {TOLERANCE_PX:.0f}px   median={np.median(errs):.1f}px")
sys.exit(0 if good == len(CASES) else 1)
