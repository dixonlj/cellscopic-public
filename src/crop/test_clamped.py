# Unit test: when the image is bigger than the locked window, clamped and locked crops are byte-identical.
# Synthetic images only; no dataset images. For research and education use only — not for diagnosis.
import sys, io, hashlib
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import lib_2d as L
clamp = L.cell_centered_crop_clamped_info

def locked(pil):
    c, located, side, padded = L.cell_centered_crop_info(pil, crop_mode="locked_reflect")
    return c, located, side, padded

def synth(H, W, cells, seed=0, bg=(235, 225, 230)):
    rng = np.random.default_rng(seed)
    a = np.zeros((H, W, 3), np.uint8); a[:] = bg
    a = np.clip(a.astype(int) + rng.integers(-6, 7, a.shape), 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    for (cx, cy, r, col) in cells:
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        a[m] = col
        n = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r * 0.45) ** 2
        a[n] = (70, 30, 110)
    return Image.fromarray(a)

def h(im): return hashlib.sha256(np.asarray(im).tobytes()).hexdigest()

cases = []
# big images with a small centred cell: window fits inside
for i, (H, W, r) in enumerate([(800, 800, 60), (600, 900, 80), (1024, 768, 100), (500, 500, 50), (700, 700, 120)]):
    cases.append(("big_centered", synth(H, W, [(W // 2, H // 2, r, (120, 60, 150))], seed=i)))
# big images with an off-centre cell but window still inside
cases.append(("big_offcenter_inside", synth(900, 900, [(380, 420, 70, (120, 60, 150))], seed=9)))
# big image, no cell at all (fallback)
a = np.zeros((640, 640, 3), np.uint8); a[:] = (235, 225, 230); cases.append(("big_blank_uniform", Image.fromarray(a)))

assert L.DEFAULT_CROP_MODE == "clamped"
for _, im in cases:
    assert h(L.cell_centered_crop(im)[0]) == h(L.cell_centered_crop_clamped(im)[0])
try:
    L.cell_centered_crop(cases[0][1], crop_mode="unknown")
except ValueError:
    pass
else:
    raise AssertionError("unknown crop mode did not raise an error")

same = 0; checked = 0; fails = []
for name, im in cases:
    lc, ll, ls, lp = locked(im)
    cc, cl, cs, clamped, shifted, lwp = clamp(im)
    checked += 1
    ok = h(lc) == h(cc) and ll == cl
    same += ok
    print(f"{name} {im.size} locked_padded={lp} clamped={clamped} shifted={shifted} identical={ok}")
    if not ok: fails.append(name)
assert not fails, fails
print(f"IDENTICAL when window fits: {same}/{checked}")

# small single-cell images where the locked crop pads: clamped must not pad and must stay square inside
small = [("small_centered", synth(400, 400, [(200, 200, 150, (120, 60, 150))], seed=5)),
         ("small_edge", synth(380, 420, [(120, 200, 140, (120, 60, 150))], seed=6)),
         ("small_corner", synth(340, 340, [(90, 90, 80, (120, 60, 150))], seed=7))]
for name, im in small:
    lc, ll, ls, lp = locked(im)
    cc, cl, cs, clamped, shifted, lwp = clamp(im)
    W_, H_ = im.size
    print(f"{name} {im.size} locked_side={ls} locked_padded={lp} clamped_side={cs} clamped={clamped} shifted={shifted} locked_would_pad={lwp} identical={h(lc)==h(cc)} out={cc.size}")
    assert cc.size == (256, 256) and cs <= min(im.size)
print("UNIT TEST PASSED")
# Credit: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0.
# For research and education use only — not for diagnosis.
