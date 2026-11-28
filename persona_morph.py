import argparse
import json
import os
import struct
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import trimesh

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(ROOT_DIR, "assets")
IMAGE_PATH = os.path.join(ASSET_DIR, "input.jpeg")
MODEL_PATH = os.path.join(ROOT_DIR, "face_landmarker.task")
CANONICAL_OBJ = os.path.join(ASSET_DIR, "canonical_face_model.obj")
WEIGHTS_PATH = os.path.join(ROOT_DIR, "persona_morph_net.pt")
OUT_DIR = os.path.join(ROOT_DIR, "animation_out")

TRAIT_NAMES = ["jaw_width", "cheek_fullness", "brow_prominence", "chin_length"]

# Outline of the MediaPipe face mesh, in order, starting at the top of the forehead.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
NECK_CUT = 13     # landmark where hair/ears stop (13 = mouth line, 2 = base of nose)
HEAD_RINGS = 8    # smoothness of the hair/ear area
HEAD_DEPTH = 0.8  # how far hair/ears curve backwards (0 = flat)
VIEW_FIT = 0.8    # head size in the 3D viewer: lower = smaller, higher = bigger
FACE_POINTS = 468  # the first vertices are the face; hair/ear vertices follow


def center_and_scale_uniform(verts: np.ndarray) -> np.ndarray:
    centered = verts - verts.mean(axis=0)
    max_radius = np.max(np.linalg.norm(centered, axis=1))
    if max_radius > 0:
        centered /= max_radius
    return centered


def face_rotation(lm_verts: np.ndarray, canonical_verts: np.ndarray) -> np.ndarray:
    """Rotation that turns the detected face to look straight ahead (shape is unchanged)."""
    lm_c = center_and_scale_uniform(lm_verts)
    can_c = center_and_scale_uniform(canonical_verts)
    u, _, vt = np.linalg.svd(lm_c.T @ can_c)
    d = np.sign(np.linalg.det(u @ vt))
    return (u @ np.diag([1.0, 1.0, d]) @ vt).astype(np.float32)


def segment_head(image_rgb: np.ndarray, px: np.ndarray) -> np.ndarray:
    """
    Cut out face + hair + ears with GrabCut. Everything below the mouth line that is
    outside the face outline is removed, so the neck is never included.
    Returns a uint8 mask (1 = head).
    """
    h, w = image_rgb.shape[:2]
    oval = px[FACE_OVAL]
    center = oval.mean(axis=0)
    face_w, face_h = np.ptp(oval, axis=0)

    down = px[152] - px[10]
    down /= np.linalg.norm(down)
    yy, xx = np.mgrid[0:h, 0:w]
    height_pos = (xx - px[NECK_CUT, 0]) * down[0] + (yy - px[NECK_CUT, 1]) * down[1]
    below_cut = height_pos > 0

    face = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(face, cv2.convexHull(oval.astype(np.int32)), 1)

    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    left, top = np.maximum(oval.min(axis=0) - [0.45 * face_w, 0.70 * face_h], 0).astype(int)
    right = int(min(oval[:, 0].max() + 0.45 * face_w, w))
    gc[top:h, left:right] = cv2.GC_PR_BGD
    grow = np.where(oval[:, 1:2] < center[1], [1.28, 1.50], [1.28, 1.05])
    likely = center + (oval - center) * grow
    cv2.fillPoly(gc, [likely.astype(np.int32)], int(cv2.GC_PR_FGD))
    core = center + (oval - center) * 0.85
    cv2.fillPoly(gc, [core.astype(np.int32)], int(cv2.GC_FGD))

    # Leave neck and shoulders out of the colour model, and work small for speed.
    bottom = int(np.clip(px[NECK_CUT, 1] + 0.05 * face_h, 1, h))
    scale = min(1.0, 600.0 / max(bottom, w))
    small = cv2.resize(image_rgb[:bottom], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_gc = cv2.resize(gc[:bottom], (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.setRNGSeed(0)
    cv2.grabCut(small, small_gc, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)

    found = np.isin(small_gc, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[:bottom] = cv2.resize(found, (w, bottom), interpolation=cv2.INTER_NEAREST)
    mask[below_cut] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask |= face
    _, labels = cv2.connectedComponents(mask)
    nose = np.clip(px[1].astype(int), 0, [w - 1, h - 1])
    return (labels == labels[nose[1], nose[0]]).astype(np.uint8)


def fill_outside_head(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace background/neck pixels with the nearest head colour, so no light edges show."""
    inner = cv2.erode(mask, np.ones((5, 5), np.uint8))
    _, labels = cv2.distanceTransformWithLabels(
        (inner == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros(labels.max() + 1, dtype=np.int64)
    lookup[labels[inner > 0]] = np.flatnonzero(inner)
    return image_rgb.reshape(-1, 3)[lookup[labels]]


def add_hair_and_ears(verts_px: np.ndarray, faces: np.ndarray, px: np.ndarray, mask: np.ndarray):
    """
    Grow rings of triangles from the face outline out to the edge of the head mask,
    curving backwards. verts_px is (468, 3) in pixel units with +Y up.
    New vertices are appended, so the original 468 indices do not change.
    """
    h, w = mask.shape
    n_oval, sub = len(FACE_OVAL), 3
    fr = (np.arange(sub) / sub)[None, :, None]

    def densify(a):
        return (a[:, None, :] * (1 - fr) + np.roll(a, -1, axis=0)[:, None, :] * fr).reshape(-1, a.shape[1])

    edge_2d = densify(px[FACE_OVAL])
    edge_3d = densify(verts_px[FACE_OVAL])
    n = len(edge_2d)
    center = px[1]
    face_w = np.ptp(px[FACE_OVAL][:, 0])

    dirs = edge_2d - center
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
    reach = np.zeros(n)
    for i in range(n):
        misses = 0
        for step in range(1, int(0.8 * face_w)):
            x, y = np.round(edge_2d[i] + dirs[i] * step).astype(int)
            if 0 <= x < w and 0 <= y < h and mask[y, x]:
                reach[i], misses = step, 0
            else:
                misses += 1
                if misses > 3:
                    break

    down = px[152] - px[10]
    below_cut = (edge_2d - px[NECK_CUT]) @ down > 0
    stacked = np.stack([np.roll(reach, k) for k in (-2, -1, 0, 1, 2)])
    smooth = np.median(stacked, axis=0)
    smooth = 0.25 * np.roll(smooth, 1) + 0.5 * smooth + 0.25 * np.roll(smooth, -1)
    reach = np.where(below_cut, 0.0, smooth * 0.97)

    rings = []
    for r in range(1, HEAD_RINGS + 1):
        t = r / HEAD_RINGS
        ring = edge_3d.copy()
        ring[:, 0] += dirs[:, 0] * reach * t
        ring[:, 1] -= dirs[:, 1] * reach * t  # image Y points down, mesh Y points up
        ring[:, 2] -= HEAD_DEPTH * reach * t ** 2
        rings.append(ring)
    all_verts = np.vstack([verts_px] + rings).astype(np.float32)
    ring_px = [edge_2d + dirs * (reach * r / HEAD_RINGS)[:, None] for r in range(1, HEAD_RINGS + 1)]
    all_px = np.vstack([px] + ring_px).astype(np.float32)

    base = len(verts_px)
    new_faces = []
    # Stitch the 36 outline vertices to the first (3x denser) ring.
    for i in range(n_oval):
        a, b = FACE_OVAL[i], FACE_OVAL[(i + 1) % n_oval]
        d = [base + (sub * i + k) % n for k in range(sub + 1)]
        new_faces += [[a, d[0], d[1]], [a, d[1], d[2]], [a, d[2], b], [b, d[2], d[3]]]
    for r in range(HEAD_RINGS - 1):
        for i in range(n):
            a, b = base + r * n + i, base + r * n + (i + 1) % n
            new_faces += [[a, a + n, b + n], [a, b + n, b]]
    new_faces = np.array(new_faces, dtype=np.int64)

    def signed_area(tris):
        p0, p1, p2 = (all_verts[tris[:, k], :2] for k in range(3))
        e1, e2 = p1 - p0, p2 - p0
        return e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]

    area = signed_area(new_faces)
    new_faces, area = new_faces[np.abs(area) > 0.5], area[np.abs(area) > 0.5]  # drop flat ones
    wrong = np.sign(area) != np.sign(signed_area(faces).sum())
    new_faces[wrong] = new_faces[wrong][:, [0, 2, 1]]  # same facing direction as the face

    all_faces = np.vstack([faces, new_faces])
    used = np.zeros(len(all_verts), dtype=bool)
    used[:base] = True
    used[all_faces] = True
    remap = np.cumsum(used) - 1
    return all_verts[used], remap[all_faces], all_px[used]


def load_base_mesh_data(image_path: str, model_path: str, canonical_obj: str):
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read '{image_path}'.")
    h, w, _ = image_bgr.shape
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        num_faces=1,
    )
    with vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    if not result.face_landmarks:
        raise RuntimeError(f"No face detected in '{image_path}'.")

    lms = result.face_landmarks[0]

    # Only the topology (triangles) is taken from the canonical OBJ.
    canonical_verts = []
    faces = []
    with open(canonical_obj, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "v" and len(parts) >= 4:
                canonical_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                v_idx = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
                for i in range(1, len(v_idx) - 1):
                    faces.append([v_idx[0], v_idx[i], v_idx[i + 1]])

    canonical_verts = np.array(canonical_verts, dtype=np.float32)
    num_verts = len(canonical_verts)  # 468; the extra iris landmarks are dropped
    if num_verts == 0 or len(lms) < num_verts:
        raise RuntimeError(f"'{canonical_obj}' has {num_verts} vertices but {len(lms)} landmarks were found.")
    lms = lms[:num_verts]

    # Shape: the detected face itself, in pixel units. +X right, +Y up, +Z toward viewer
    face_verts = np.array([[lm.x * w, (1.0 - lm.y) * h, -lm.z * w] for lm in lms], dtype=np.float32)
    px = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)

    faces = np.array(faces, dtype=np.int64)
    valid = np.all((faces >= 0) & (faces < num_verts), axis=1)
    faces = faces[valid]

    # Add hair and ears around the face (no neck).
    head_mask = segment_head(image_rgb, px)
    verts, faces, px_all = add_hair_and_ears(face_verts, faces, px, head_mask)

    # Straighten and normalise using the face only, so the morph regions stay in place.
    face_center = face_verts.mean(axis=0)
    face_radius = np.linalg.norm(face_verts - face_center, axis=1).max()
    rotation = face_rotation(face_verts, canonical_verts)
    base_verts = (((verts - face_center) @ rotation) / face_radius).astype(np.float32)

    # Fit the viewer: put the middle of the whole head at the origin and size it to the view.
    low, high = base_verts.min(axis=0), base_verts.max(axis=0)
    base_verts -= (low + high) / 2
    base_verts *= VIEW_FIT / max(float((high - low)[:2].max()) / 2, 1e-6)

    # Texture: crop the photo to the head.
    x0, y0 = np.clip(np.floor(px_all.min(axis=0)), 0, [w - 1, h - 1]).astype(int)
    x1, y1 = np.clip(np.ceil(px_all.max(axis=0)), [x0 + 1, y0 + 1], [w, h]).astype(int)
    clean_rgb = fill_outside_head(image_rgb, head_mask)
    texture_rgb = np.ascontiguousarray(clean_rgb[y0:y1, x0:x1])

    # UVs: each vertex samples its own photo pixel. trimesh's UV origin is bottom-left.
    vert_uvs = np.empty((len(base_verts), 2), dtype=np.float32)
    vert_uvs[:, 0] = (px_all[:, 0] - x0) / (x1 - x0)
    vert_uvs[:, 1] = 1.0 - (px_all[:, 1] - y0) / (y1 - y0)
    vert_uvs = np.clip(vert_uvs, 0.0, 1.0)

    return base_verts, faces, vert_uvs, texture_rgb


def build_smooth_supervision_offsets(verts_t: torch.Tensor, traits_t: torch.Tensor) -> torch.Tensor:
    """
    Create smooth facial target displacements for training PersonaMorphNet.
    verts_t: (N, 3), traits_t: (B, 4) -> returns (B, N, 3)
    """
    x = verts_t[:, 0]
    y = verts_t[:, 1]

    # 1. jaw_width: widens/narrows lower-mid face (y in [-0.55, 0.05]) laterally along X
    jaw_mask = torch.exp(-((y + 0.25) / 0.28) ** 2) * (torch.abs(x) / (torch.abs(x).max() + 1e-6))
    dx_jaw = torch.sign(x) * jaw_mask * 0.065

    # 2. cheek_fullness: pushes cheek region outward in X and slightly forward in Z
    cheek_mask = torch.exp(-((y + 0.02) / 0.22) ** 2) * torch.exp(-((torch.abs(x) - 0.28) / 0.22) ** 2)
    dx_cheek = torch.sign(x) * cheek_mask * 0.045
    dz_cheek = cheek_mask * 0.030

    # 3. brow_prominence: shifts upper brow/forehead (y in [0.15, 0.55]) forward in Z and slightly up in Y
    brow_mask = torch.exp(-((y - 0.30) / 0.18) ** 2) * torch.exp(-((x) / 0.45) ** 2)
    dz_brow = brow_mask * 0.045
    dy_brow = brow_mask * 0.015

    # 4. chin_length: stretches/compacts lower chin region (y < -0.35) along Y
    chin_mask = torch.sigmoid((-y - 0.35) * 10.0) * torch.exp(-((x) / 0.35) ** 2)
    dy_chin = -chin_mask * 0.055

    # Stack into basis tensor: (4, N, 3)
    b0 = torch.stack([dx_jaw, torch.zeros_like(x), torch.zeros_like(x)], dim=-1)
    b1 = torch.stack([dx_cheek, torch.zeros_like(x), dz_cheek], dim=-1)
    b2 = torch.stack([torch.zeros_like(x), dy_brow, dz_brow], dim=-1)
    b3 = torch.stack([torch.zeros_like(x), dy_chin, torch.zeros_like(x)], dim=-1)
    basis = torch.stack([b0, b1, b2, b3], dim=0)  # (4, N, 3)

    return torch.einsum("bp,pnc->bnc", traits_t, basis)


def build_laplacian_matrix(num_verts: int, faces: np.ndarray, device: torch.device) -> torch.Tensor:
    adj = torch.zeros((num_verts, num_verts), dtype=torch.float32, device=device)
    for a, b, c in faces:
        adj[a, b] = 1.0
        adj[b, a] = 1.0
        adj[b, c] = 1.0
        adj[c, b] = 1.0
        adj[a, c] = 1.0
        adj[c, a] = 1.0
    deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
    norm_adj = adj / deg
    return torch.eye(num_verts, dtype=torch.float32, device=device) - norm_adj


def face_frame(verts_t: torch.Tensor):
    """Center and radius of the face alone, so sliders act on the same regions at any head size."""
    face = verts_t[:FACE_POINTS]
    center = face.mean(dim=0)
    radius = (face - center).norm(dim=1).max().clamp(min=1e-6)
    return center, radius


class PersonaMorphNet(nn.Module):
    """Neural field predicting smooth 3D vertex offsets from vertex (x,y,z) and persona traits."""

    def __init__(self, trait_dim: int = 4, hidden_dim: int = 128):
        super().__init__()
        in_dim = 3 + trait_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.max_offset_scale = 0.15

    def forward(self, base_verts: torch.Tensor, traits: torch.Tensor) -> torch.Tensor:
        if traits.ndim == 1:
            traits = traits.unsqueeze(0)
        batch_size = traits.shape[0]
        num_verts = base_verts.shape[0]

        center, radius = face_frame(base_verts)
        base_verts = (base_verts - center) / radius

        v_exp = base_verts.unsqueeze(0).expand(batch_size, num_verts, 3)
        t_exp = traits.unsqueeze(1).expand(batch_size, num_verts, traits.shape[-1])
        x_in = torch.cat([v_exp, t_exp], dim=-1)
        raw_out = self.net(x_in)
        return torch.tanh(raw_out) * self.max_offset_scale * radius


def train_model(base_verts: np.ndarray, faces: np.ndarray, device: torch.device, epochs: int = 250):
    verts_t = torch.tensor(base_verts, dtype=torch.float32, device=device)
    lap = build_laplacian_matrix(len(base_verts), faces, device=device)

    model = PersonaMorphNet(trait_dim=len(TRAIT_NAMES), hidden_dim=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    model.train()
    for step in range(epochs):
        traits = torch.empty((32, len(TRAIT_NAMES)), dtype=torch.float32, device=device).uniform_(-1.0, 1.0)
        if step % 5 == 0:
            traits[:4] = 0.0

        center, radius = face_frame(verts_t)
        target_delta = build_smooth_supervision_offsets((verts_t - center) / radius, traits) * radius
        pred_delta = model(verts_t, traits)

        recon_loss = nn.functional.mse_loss(pred_delta, target_delta)
        lap_delta = torch.matmul(lap.unsqueeze(0), pred_delta)
        smooth_loss = (lap_delta ** 2).mean()
        reg_loss = (pred_delta ** 2).mean()

        loss = recon_loss + 2.0 * smooth_loss + 0.05 * reg_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    torch.save({"state_dict": model.state_dict(), "traits": TRAIT_NAMES}, WEIGHTS_PATH)
    print(f"Trained PersonaMorphNet for {epochs} steps on {device} -> saved '{WEIGHTS_PATH}'")
    return model


def load_or_train_model(base_verts: np.ndarray, faces: np.ndarray, device: torch.device, retrain: bool = False):
    model = PersonaMorphNet(trait_dim=len(TRAIT_NAMES), hidden_dim=128).to(device)
    if os.path.exists(WEIGHTS_PATH) and not retrain:
        ckpt = torch.load(WEIGHTS_PATH, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model
    return train_model(base_verts, faces, device=device, epochs=250)


def apply_persona_morph(base_verts: np.ndarray, trait_values: dict, retrain: bool = False) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_or_train_model(base_verts, np.zeros((0, 3), dtype=np.int64), device=device, retrain=retrain)
    vec = torch.tensor(
        [float(np.clip(trait_values.get(name, 0.0), -1.0, 1.0)) for name in TRAIT_NAMES],
        dtype=torch.float32,
        device=device,
    )
    verts_t = torch.tensor(base_verts, dtype=torch.float32, device=device)
    with torch.no_grad():
        delta = model(verts_t, vec).squeeze(0).cpu().numpy()
    return base_verts + delta


def make_glb_unlit(glb_path: str) -> None:
    """
    Show the photo in its true colours in the 3D viewer. Viewer lighting is switched
    off for this model, which removes the dark and blocky look. Edits the file in place.
    """
    with open(glb_path, "rb") as f:
        data = f.read()
    json_len = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + json_len])
    binary = data[20 + json_len:]  # geometry and texture, copied unchanged

    for material in gltf.get("materials", []):
        pbr = material.setdefault("pbrMetallicRoughness", {})
        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]  # no grey tint
        material.setdefault("extensions", {})["KHR_materials_unlit"] = {}
        material["doubleSided"] = True
    used = gltf.setdefault("extensionsUsed", [])
    if "KHR_materials_unlit" not in used:
        used.append("KHR_materials_unlit")

    body = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    body += b" " * (-len(body) % 4)
    with open(glb_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 20 + len(body) + len(binary)))
        f.write(struct.pack("<I4s", len(body), b"JSON") + body + binary)


def main():
    parser = argparse.ArgumentParser(description="Train and test PyTorch ML persona face morphing.")
    parser.add_argument("--retrain", action="store_true", help="Force retraining PersonaMorphNet.")
    parser.add_argument("--jaw-width", type=float, default=0.4)
    parser.add_argument("--cheek-fullness", type=float, default=0.5)
    parser.add_argument("--brow-prominence", type=float, default=0.3)
    parser.add_argument("--chin-length", type=float, default=-0.2)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_verts, faces, vert_uvs, texture_rgb = load_base_mesh_data(IMAGE_PATH, MODEL_PATH, CANONICAL_OBJ)

    model = load_or_train_model(base_verts, faces, device=device, retrain=args.retrain)
    traits = {
        "jaw_width": args.jaw_width,
        "cheek_fullness": args.cheek_fullness,
        "brow_prominence": args.brow_prominence,
        "chin_length": args.chin_length,
    }
    vec = torch.tensor([traits[k] for k in TRAIT_NAMES], dtype=torch.float32, device=device)
    verts_t = torch.tensor(base_verts, dtype=torch.float32, device=device)

    with torch.no_grad():
        delta = model(verts_t, vec).squeeze(0).cpu().numpy()

    morphed_verts = base_verts + delta
    out_glb = os.path.join(OUT_DIR, "personalized_morphed.glb")
    # Explicit material: trimesh's default one tints the texture grey (dark face).
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(texture_rgb),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    visual = trimesh.visual.TextureVisuals(uv=vert_uvs, material=material)
    mesh = trimesh.Trimesh(vertices=morphed_verts, faces=faces, visual=visual, process=False)
    mesh.export(out_glb, include_normals=True)  # normals give smooth, non-faceted shading
    make_glb_unlit(out_glb)

    print("Persona traits applied:", traits)
    print(f"Max vertex displacement magnitude: {np.linalg.norm(delta, axis=1).max():.4f}")
    print(f"Exported morphed mesh: {out_glb}")


if __name__ == "__main__":
    main()