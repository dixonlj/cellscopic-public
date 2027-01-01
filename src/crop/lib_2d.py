# Current Model 2d inference path (since Dec 31, 2026). Default crop: clamped.
# For research and education use only — not for diagnosis.
import io, os, sys, hashlib
import numpy as np, cv2, torch, torch.nn as nn
from PIL import Image
from torchvision import transforms
Image.MAX_IMAGE_PIXELS = None
CLASS_NAMES = ["neutrophil_segmented", "neutrophil_band", "lymphocyte", "monocyte", "eosinophil", "basophil",
               "immature_granulocyte", "erythroblast", "blast", "reactive_lymphocyte"]
ABN = [6, 7, 8, 9]; BLAST = 8
ABN_CUT, BLAST_CUT = 0.585, 0.135
IMG = 224
CK_NAME, CK_SHA = "cellscopic_phase2d_dinobloom_b.pth", "ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""): h.update(c)
    return h.hexdigest()

class CellNet(nn.Module):
    def __init__(self, backbone, feat_dim, n_classes):
        super().__init__(); self.backbone = backbone
        self.head = nn.Sequential(nn.LayerNorm(feat_dim * 2), nn.Dropout(0.1), nn.Linear(feat_dim * 2, n_classes))
    def features(self, x):
        f = self.backbone.forward_features(x); npre = getattr(self.backbone, "num_prefix_tokens", 1)
        return torch.cat([f[:, 0], f[:, npre:].mean(1)], dim=1)
    def forward(self, x):
        return self.head(self.features(x))

def load_2d(inp=os.environ.get("CELLSCOPIC_MODEL_DIR", "/kaggle/input")):
    import timm
    from pathlib import Path
    hits = list(Path(inp).rglob(CK_NAME)); assert len(hits) == 1, f"expected one {CK_NAME}, found {hits}"
    got = sha256(hits[0]); assert got == CK_SHA, f"2d checkpoint hash mismatch {got}"
    ck = torch.load(hits[0], map_location="cpu", weights_only=False)
    assert list(ck["classes"]) == CLASS_NAMES
    bb = timm.create_model("vit_base_patch14_dinov2", pretrained=False, img_size=int(ck.get("img_size", IMG)), num_classes=0)
    m = CellNet(bb, bb.num_features, len(CLASS_NAMES)); m.load_state_dict(ck["state_dict"], strict=True); m.eval()
    stain = (np.asarray(ck["stain_mu"], np.float32), np.asarray(ck["stain_sd"], np.float32))
    print("2d CHECKPOINT VERIFIED", CK_SHA, "stain", stain[0].round(1), stain[1].round(1), flush=True)
    return m, stain

NORM = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
geom_eval = transforms.Compose([transforms.Resize(IMG), transforms.CenterCrop(IMG), transforms.ToTensor(), NORM])

def reinhard(pil, mu_ref, sd_ref):
    lab = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2LAB).astype(np.float32)
    mu, sd = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    lab = np.clip((lab - mu) / sd * sd_ref + mu_ref, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))

def to_tensor(pil, stain):
    return geom_eval(reinhard(pil.convert("RGB"), *stain))

def locate_cell(arr):
    r, g, b = [arr[..., i].astype(np.float32) for i in range(3)]
    score = (255.0 - g) + 0.5 * np.clip((r + b) / 2.0 - g, 0, None)
    score = cv2.GaussianBlur(score, (0, 0), 2)
    u8 = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, th = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    H, W = u8.shape; best, best_key = None, None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.008 * H * W: continue
        (x, y), rad = cv2.minEnclosingCircle(c)
        dist = ((x - W / 2) ** 2 + (y - H / 2) ** 2) ** 0.5
        key = (dist < 0.40 * min(H, W), area, -dist)
        if best_key is None or key > best_key: best_key, best = key, (float(x), float(y), float(max(rad, 8.0)))
    return best

def cell_centered_crop_locked_reflect_info(pil, out=256, margin=1.35):
    """Identical pixels to the locked cell_centered_crop; also reports side and whether reflect padding was used."""
    arr = np.array(pil.convert("RGB")); H, W = arr.shape[:2]; loc = locate_cell(arr); padded = False
    if loc is None:
        side = int(min(H, W) * 0.92); x0 = (W - side) // 2; y0 = (H - side) // 2
        crop = arr[y0:y0 + side, x0:x0 + side]
    else:
        cx, cy, rad = loc; side = int(max(2 * rad * margin, 32))
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); x1, y1 = x0 + side, y0 + side
        pl, pt, pr, pb = max(0, -x0), max(0, -y0), max(0, x1 - W), max(0, y1 - H)
        if pl or pt or pr or pb:
            padded = True
            ap = cv2.copyMakeBorder(arr, pt, pb, pl, pr, cv2.BORDER_REFLECT)
            crop = ap[y0 + pt:y0 + pt + side, x0 + pl:x0 + pl + side]
        else:
            crop = arr[y0:y1, x0:x1]
    return Image.fromarray(crop).resize((out, out), Image.Resampling.BILINEAR), loc is not None, int(side), padded

def open_rgb_bytes(b):
    with Image.open(io.BytesIO(b)) as im:
        mode, size, fmt = im.mode, im.size, im.format
        im = im.convert("RGB")
        if max(im.size) > 700: im.thumbnail((600, 600), Image.Resampling.BILINEAR)   # same as phase2d
        return im, mode, size, fmt

def jpeg92(pil):
    buf = io.BytesIO(); pil.save(buf, "JPEG", quality=92); buf.seek(0)
    with Image.open(buf) as c2: return c2.convert("RGB")

def flag_rule(P):
    pab = P[:, ABN].sum(1); pb = P[:, BLAST]
    return (pab >= ABN_CUT) | (pb >= BLAST_CUT), pb >= BLAST_CUT
# Clamped crop for Model 2d. This is the default crop for all images since Dec 31, 2026.
# For research and education use only — not for diagnosis.

def cell_centered_crop_clamped_info(pil, out=256, margin=1.35):
    """Single-cell-image mode.

    Computes the window exactly as the locked cell_centered_crop. If the side is bigger than the
    image's shorter side, the side is capped at the shorter side. The window is then shifted so it
    lies fully inside the image, as close as possible to centred on the located cell. Never pads.
    Resizes to 256 as before. If no cell is located, uses the locked fallback (centred square of
    0.92 x the shorter side), which is already inside the image and never padded.
    Returns (crop, located, side_used, clamped, shifted, locked_would_pad).
    When the locked window lies fully inside the image, the result is byte-identical to the locked crop.
    """
    arr = np.array(pil.convert("RGB")); H, W = arr.shape[:2]; loc = locate_cell(arr)
    if loc is None:
        side = int(min(H, W) * 0.92); x0 = (W - side) // 2; y0 = (H - side) // 2
        crop = arr[y0:y0 + side, x0:x0 + side]
        return Image.fromarray(crop).resize((out, out), Image.Resampling.BILINEAR), False, int(side), False, False, False
    cx, cy, rad = loc; side = int(max(2 * rad * margin, 32))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); x1, y1 = x0 + side, y0 + side
    locked_would_pad = bool(x0 < 0 or y0 < 0 or x1 > W or y1 > H)
    short = min(H, W)
    clamped = side > short
    side_used = short if clamped else side
    nx0 = int(round(cx - side_used / 2)); ny0 = int(round(cy - side_used / 2))
    nx0 = min(max(nx0, 0), W - side_used); ny0 = min(max(ny0, 0), H - side_used)
    shifted = bool(clamped or nx0 != x0 or ny0 != y0)
    crop = arr[ny0:ny0 + side_used, nx0:nx0 + side_used]
    assert crop.shape[0] == side_used and crop.shape[1] == side_used
    return Image.fromarray(crop).resize((out, out), Image.Resampling.BILINEAR), True, int(side_used), bool(clamped), shifted, locked_would_pad

def cell_centered_crop_clamped(pil, out=256, margin=1.35):
    c, located, *_ = cell_centered_crop_clamped_info(pil, out, margin)
    return c, located

# Default crop decision: DECISION_clamped_default.md
DEFAULT_CROP_MODE = "clamped"
CROP_MODES = ("clamped", "locked_reflect")

def cell_centered_crop_info(pil, out=256, margin=1.35, *, crop_mode=DEFAULT_CROP_MODE):
    """Return (crop, located, side_used, padded). Use crop_mode="locked_reflect" for the old crop."""
    if crop_mode == "clamped":
        crop, located, side, _, _, _ = cell_centered_crop_clamped_info(pil, out, margin)
        return crop, located, side, False
    if crop_mode == "locked_reflect":
        return cell_centered_crop_locked_reflect_info(pil, out, margin)
    raise ValueError(f"Unknown crop_mode {crop_mode!r}; expected one of {CROP_MODES}")

def cell_centered_crop(pil, out=256, margin=1.35, *, crop_mode=DEFAULT_CROP_MODE):
    """Return (PIL crop, located flag), as the later Model 2d inference kernels do."""
    crop, located, _, _ = cell_centered_crop_info(pil, out, margin, crop_mode=crop_mode)
    return crop, located

def preprocess_bytes(b, stain, *, crop_mode=DEFAULT_CROP_MODE):
    """Decode as before, crop, JPEG q92, Reinhard stain normalization, Resize 224 + CenterCrop."""
    im, _, _, _ = open_rgb_bytes(b)
    crop, _ = cell_centered_crop(im, crop_mode=crop_mode)
    return to_tensor(jpeg92(crop), stain)

# Credit: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0.
# For research and education use only — not for diagnosis.
