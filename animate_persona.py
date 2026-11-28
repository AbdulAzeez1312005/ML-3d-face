import argparse
import math
import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import trimesh

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(ROOT_DIR, "assets")
IMAGE_PATH = os.path.join(ASSET_DIR, "input.jpeg")
MODEL_PATH = os.path.join(ROOT_DIR, "face_landmarker.task")
CANONICAL_OBJ = os.path.join(ASSET_DIR, "canonical_face_model.obj")
OUT_DIR = os.path.join(ROOT_DIR, "animation_out")

# Persona mood presets (normalized 0.0 to 1.0 weights)
MOOD_PRESETS = {
    "neutral": {
        "smile": 0.05,
        "brow_up": 0.05,
        "blink": 0.0,
        "head_pitch": 0.0,
        "head_yaw": 0.0,
    },
    "friendly": {
        "smile": 0.65,
        "brow_up": 0.25,
        "blink": 0.0,
        "head_pitch": 0.03,
        "head_yaw": 0.04,
    },
    "thoughtful": {
        "smile": 0.12,
        "brow_up": 0.45,
        "blink": 0.0,
        "head_pitch": -0.05,
        "head_yaw": -0.10,
    },
    "encouraging": {
        "smile": 0.50,
        "brow_up": 0.35,
        "blink": 0.0,
        "head_pitch": 0.04,
        "head_yaw": 0.0,
    },
}

# Key MediaPipe landmark indices for intuitive regional deformation
MOUTH_UPPER = [13, 14, 312, 311, 310, 415, 82, 81, 80, 191]
MOUTH_LOWER = [14, 17, 314, 405, 321, 375, 291, 61, 146, 91, 181, 84]
MOUTH_CORNERS = [61, 291, 78, 308]
BROW_INNER = [107, 66, 105, 63, 70, 336, 296, 334, 293, 300, 9, 151]
UPPER_EYELID = [159, 158, 157, 173, 386, 385, 384, 398]
LOWER_EYELID = [145, 144, 163, 7, 374, 373, 390, 249]


def load_base_vertices(image_path: str, model_path: str, canonical_obj: str):
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read '{image_path}'.")
    h, w, _ = image_bgr.shape
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        num_faces=1,
    )
    with vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    if not result.face_landmarks:
        raise RuntimeError(f"No face detected in '{image_path}'.")

    lms = result.face_landmarks[0]
    verts = np.array([[lm.x * w, (1.0 - lm.y) * h, -lm.z * w] for lm in lms], dtype=np.float32)
    verts -= verts.mean(axis=0)
    span = np.max(np.linalg.norm(verts, axis=1))
    if span > 0:
        verts /= span

    # Load faces from canonical_face_model.obj
    faces = []
    with open(canonical_obj, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts and parts[0] == "f" and len(parts) >= 4:
                v_idx = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
                for i in range(1, len(v_idx) - 1):
                    faces.append([v_idx[0], v_idx[i], v_idx[i + 1]])

    faces = np.array(faces, dtype=np.int64)
    valid = np.all((faces >= 0) & (faces < len(verts)), axis=1)
    return verts, faces[valid], image_bgr


def filter_indices(indices, max_len):
    return [i for i in indices if 0 <= i < max_len]


def apply_expression_and_speech(base_verts: np.ndarray, jaw_open: float, smile: float, brow_up: float, blink: float, head_pitch: float, head_yaw: float):
    v = base_verts.copy()
    n = len(v)

    # Mouth center reference
    mouth_pts = v[filter_indices(MOUTH_UPPER + MOUTH_LOWER, n)]
    mouth_center = mouth_pts.mean(axis=0) if len(mouth_pts) > 0 else np.zeros(3)

    # 1. Jaw / mouth opening (vertical separation + slight back/down pull)
    for idx in filter_indices(MOUTH_LOWER, n):
        v[idx, 1] -= 0.045 * jaw_open
        v[idx, 2] -= 0.012 * jaw_open
    for idx in filter_indices(MOUTH_UPPER, n):
        v[idx, 1] += 0.012 * jaw_open

    # 2. Smile (lift corners outward/upward)
    for idx in filter_indices(MOUTH_CORNERS, n):
        dx = v[idx, 0] - mouth_center[0]
        v[idx, 0] += math.copysign(0.020 * smile, dx if abs(dx) > 1e-4 else 1.0)
        v[idx, 1] += 0.025 * smile

    # 3. Eyebrows (raise inner/mid brow)
    for idx in filter_indices(BROW_INNER, n):
        v[idx, 1] += 0.025 * brow_up

    # 4. Eye blink (pull upper eyelid down toward lower eyelid)
    up_ids = filter_indices(UPPER_EYELID, n)
    lo_ids = filter_indices(LOWER_EYELID, n)
    for i, u_idx in enumerate(up_ids):
        if i < len(lo_ids):
            l_idx = lo_ids[i]
            v[u_idx, 1] = (1.0 - blink) * v[u_idx, 1] + blink * v[l_idx, 1]

    # 5. Subtle head pose rotation (pitch around X, yaw around Y)
    rx = head_pitch
    ry = head_yaw
    rot_x = np.array([
        [1, 0, 0],
        [0, math.cos(rx), -math.sin(rx)],
        [0, math.sin(rx), math.cos(rx)],
    ], dtype=np.float32)
    rot_y = np.array([
        [math.cos(ry), 0, math.sin(ry)],
        [0, 1, 0],
        [-math.sin(ry), 0, math.cos(ry)],
    ], dtype=np.float32)

    v = (v @ rot_x.T) @ rot_y.T
    return v


def project_to_canvas(verts: np.ndarray, faces: np.ndarray, canvas_size: int = 512, mood: str = "friendly", jaw_open: float = 0.0, t: float = 0.0):
    canvas = np.full((canvas_size, canvas_size, 3), 20, dtype=np.uint8)

    # Orthographic projection with slight depth shading
    scale = canvas_size * 0.42
    cx, cy = canvas_size // 2, canvas_size // 2
    pts_2d = np.column_stack([
        cx + verts[:, 0] * scale,
        cy - verts[:, 1] * scale,
    ]).astype(np.int32)

    # Draw triangles sorted back-to-front by average Z
    z_depths = verts[faces, 2].mean(axis=1)
    order = np.argsort(z_depths)

    for f_idx in order[::2]:  # stride for fast real-time preview rendering
        tri = pts_2d[faces[f_idx]]
        z_norm = np.clip((z_depths[f_idx] + 0.5), 0.2, 1.0)
        shade = int(70 + 130 * z_norm)
        color = (shade, int(shade * 0.85), int(shade * 0.7))
        cv2.polylines(canvas, [tri], isClosed=True, color=color, thickness=1)

    # Draw status overlay
    cv2.putText(canvas, f"Mood: {mood}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 230, 190), 2)
    cv2.putText(canvas, f"Time: {t:.2f}s", (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # Draw jaw_open meter bar
    bar_w = int(np.clip(jaw_open, 0.0, 1.0) * 180)
    cv2.putText(canvas, "Speech / Jaw", (16, canvas_size - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    cv2.rectangle(canvas, (16, canvas_size - 30), (196, canvas_size - 14), (60, 60, 60), -1)
    cv2.rectangle(canvas, (16, canvas_size - 30), (16 + bar_w, canvas_size - 14), (80, 200, 255), -1)

    return canvas


def main():
    parser = argparse.ArgumentParser(description="Animate 3D face persona expressions and speech motion.")
    parser.add_argument("--mood", choices=list(MOOD_PRESETS.keys()), default="friendly")
    parser.add_argument("--duration", type=float, default=4.0, help="Animation duration in seconds")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--save-glb-keyframe", action="store_true", help="Export peak expression frame as animated_peak.glb")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    base_verts, faces, _ = load_base_vertices(IMAGE_PATH, MODEL_PATH, CANONICAL_OBJ)
    preset = MOOD_PRESETS[args.mood]

    total_frames = int(args.duration * args.fps)
    out_video = os.path.join(OUT_DIR, f"persona_{args.mood}.mp4")
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (512, 512))

    peak_verts = None
    peak_jaw = -1.0

    for frame_i in range(total_frames):
        t = frame_i / args.fps

        # Natural periodic blink every ~2.8s
        blink_cycle = t % 2.8
        blink = 0.0
        if blink_cycle < 0.16:
            blink = math.sin((blink_cycle / 0.16) * math.pi)

        # Syllable-like speech cadence (modulated envelope so it pauses and speaks)
        envelope = max(0.0, math.sin(t * 2.1) * 0.7 + 0.35)
        syllable = abs(math.sin(t * 9.5)) * math.cos(t * 3.7) ** 2
        jaw_open = float(np.clip(envelope * (0.25 + 0.75 * syllable), 0.0, 1.0))

        # Subtle conversational head bob & sway
        head_pitch = preset["head_pitch"] + 0.03 * math.sin(t * 3.2)
        head_yaw = preset["head_yaw"] + 0.05 * math.sin(t * 1.7)

        verts = apply_expression_and_speech(
            base_verts=base_verts,
            jaw_open=jaw_open,
            smile=preset["smile"],
            brow_up=preset["brow_up"],
            blink=blink,
            head_pitch=head_pitch,
            head_yaw=head_yaw,
        )

        if jaw_open > peak_jaw:
            peak_jaw = jaw_open
            peak_verts = verts.copy()

        frame_img = project_to_canvas(verts, faces, 512, args.mood, jaw_open, t)
        writer.write(frame_img)

    writer.release()
    print(f"Saved animation preview video: {out_video}")

    if args.save_glb_keyframe and peak_verts is not None:
        peak_path = os.path.join(OUT_DIR, f"persona_{args.mood}_peak.glb")
        trimesh.Trimesh(vertices=peak_verts, faces=faces, process=False).export(peak_path)
        print(f"Saved peak expression mesh: {peak_path}")


if __name__ == "__main__":
    main()