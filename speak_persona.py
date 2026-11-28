import argparse
import asyncio
import math
import os
import shutil
import subprocess
import wave
import cv2
import edge_tts
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from persona_morph import apply_persona_morph

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(ROOT_DIR, "assets")
IMAGE_PATH = os.path.join(ASSET_DIR, "input.jpeg")
MODEL_PATH = os.path.join(ROOT_DIR, "face_landmarker.task")
CANONICAL_OBJ = os.path.join(ASSET_DIR, "canonical_face_model.obj")
OUT_DIR = os.path.join(ROOT_DIR, "animation_out")

MOOD_PRESETS = {
    "neutral": {"smile": 0.05, "brow_up": 0.05, "head_pitch": 0.0, "head_yaw": 0.0},
    "friendly": {"smile": 0.65, "brow_up": 0.25, "head_pitch": 0.03, "head_yaw": 0.04},
    "thoughtful": {"smile": 0.12, "brow_up": 0.45, "head_pitch": -0.05, "head_yaw": -0.10},
    "encouraging": {"smile": 0.50, "brow_up": 0.35, "head_pitch": 0.04, "head_yaw": 0.0},
}

MOUTH_UPPER = [13, 14, 312, 311, 310, 415, 82, 81, 80, 191]
MOUTH_LOWER = [14, 17, 314, 405, 321, 375, 291, 61, 146, 91, 181, 84]
MOUTH_CORNERS = [61, 291, 78, 308]
BROW_INNER = [107, 66, 105, 63, 70, 336, 296, 334, 293, 300, 9, 151]
UPPER_EYELID = [159, 158, 157, 173, 386, 385, 384, 398]
LOWER_EYELID = [145, 144, 163, 7, 374, 373, 390, 249]


def get_ffmpeg_binary():
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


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
        output_face_blendshapes=False,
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
    return verts, faces[valid]


async def synthesize_tts(text: str, voice: str, out_mp3: str):
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(out_mp3)


def convert_to_wav(input_audio: str, out_wav: str, target_sr: int = 16000):
    ffmpeg_bin = get_ffmpeg_binary()
    if ffmpeg_bin:
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", input_audio, "-ac", "1", "-ar", str(target_sr), out_wav],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_wav
    if input_audio.lower().endswith(".wav"):
        return input_audio
    raise RuntimeError(
        f"'{input_audio}' is not a .wav file and no ffmpeg binary was available to convert it. "
        "Pass a 16kHz mono .wav via --wav or install imageio-ffmpeg."
    )


def compute_jaw_envelope(wav_path: str, fps: int, smoothing_win: int = 5):
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    duration = len(samples) / float(sr) if sr > 0 else 0.0
    num_video_frames = max(1, int(math.ceil(duration * fps)))
    samples_per_frame = max(1, int(round(sr / float(fps))))

    rms_vals = []
    for i in range(num_video_frames):
        start = i * samples_per_frame
        end = min(len(samples), start + samples_per_frame)
        chunk = samples[start:end]
        rms = float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) > 0 else 0.0
        rms_vals.append(rms)

    env = np.array(rms_vals, dtype=np.float32)
    if len(env) == 0:
        return np.zeros(1, dtype=np.float32), duration

    p95 = float(np.percentile(env, 95))
    if p95 > 1e-6:
        env = np.clip(env / (p95 * 1.05), 0.0, 1.0)
    else:
        env = np.zeros_like(env)

    env = np.power(env, 0.75)
    if smoothing_win > 1 and len(env) >= smoothing_win:
        kernel = np.ones(smoothing_win, dtype=np.float32) / smoothing_win
        env = np.convolve(np.pad(env, smoothing_win // 2, mode="edge"), kernel, mode="valid")[: len(env)]

    return np.clip(env, 0.0, 1.0), duration


def filter_indices(indices, max_len):
    return [i for i in indices if 0 <= i < max_len]


def apply_expression_and_speech(
    base_verts: np.ndarray,
    jaw_open: float,
    smile: float,
    brow_up: float,
    blink: float,
    head_pitch: float,
    head_yaw: float,
):
    v = base_verts.copy()
    n = len(v)

    mouth_pts = v[filter_indices(MOUTH_UPPER + MOUTH_LOWER, n)]
    mouth_center = mouth_pts.mean(axis=0) if len(mouth_pts) > 0 else np.zeros(3)

    for idx in filter_indices(MOUTH_LOWER, n):
        v[idx, 1] -= 0.050 * jaw_open
        v[idx, 2] -= 0.014 * jaw_open
    for idx in filter_indices(MOUTH_UPPER, n):
        v[idx, 1] += 0.014 * jaw_open

    for idx in filter_indices(MOUTH_CORNERS, n):
        dx = v[idx, 0] - mouth_center[0]
        v[idx, 0] += math.copysign(0.020 * smile - 0.006 * jaw_open, dx if abs(dx) > 1e-4 else 1.0)
        v[idx, 1] += 0.025 * smile

    effective_brow = float(np.clip(brow_up + 0.12 * jaw_open, 0.0, 1.0))
    for idx in filter_indices(BROW_INNER, n):
        v[idx, 1] += 0.025 * effective_brow

    up_ids = filter_indices(UPPER_EYELID, n)
    lo_ids = filter_indices(LOWER_EYELID, n)
    for i, u_idx in enumerate(up_ids):
        if i < len(lo_ids):
            l_idx = lo_ids[i]
            v[u_idx, 1] = (1.0 - blink) * v[u_idx, 1] + blink * v[l_idx, 1]

    rx = head_pitch + 0.025 * jaw_open * math.sin(head_pitch * 40.0 + jaw_open * 3.14)
    ry = head_yaw
    rot_x = np.array(
        [[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]],
        dtype=np.float32,
    )
    rot_y = np.array(
        [[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]],
        dtype=np.float32,
    )
    return (v @ rot_x.T) @ rot_y.T


def project_to_canvas(
    verts: np.ndarray,
    faces: np.ndarray,
    mood: str,
    jaw_open: float,
    t: float,
    canvas_size: int = 512,
):
    canvas = np.full((canvas_size, canvas_size, 3), 20, dtype=np.uint8)
    scale = canvas_size * 0.42
    cx, cy = canvas_size // 2, canvas_size // 2
    pts_2d = np.column_stack([cx + verts[:, 0] * scale, cy - verts[:, 1] * scale]).astype(np.int32)

    z_depths = verts[faces, 2].mean(axis=1)
    order = np.argsort(z_depths)

    for f_idx in order[::2]:
        tri = pts_2d[faces[f_idx]]
        z_norm = np.clip((z_depths[f_idx] + 0.5), 0.2, 1.0)
        shade = int(70 + 130 * z_norm)
        color = (shade, int(shade * 0.85), int(shade * 0.7))
        cv2.polylines(canvas, [tri], isClosed=True, color=color, thickness=1)

    cv2.putText(canvas, f"Mood: {mood}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 230, 190), 2)
    cv2.putText(canvas, f"Time: {t:.2f}s", (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    bar_w = int(np.clip(jaw_open, 0.0, 1.0) * 180)
    cv2.putText(canvas, "Voice Energy / Jaw", (16, canvas_size - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    cv2.rectangle(canvas, (16, canvas_size - 30), (196, canvas_size - 14), (60, 60, 60), -1)
    cv2.rectangle(canvas, (16, canvas_size - 30), (16 + bar_w, canvas_size - 14), (80, 200, 255), -1)
    return canvas


def mux_audio_video(silent_mp4: str, audio_path: str, out_mp4: str):
    ffmpeg_bin = get_ffmpeg_binary()
    if not ffmpeg_bin:
        print("Note: no ffmpeg binary found; kept silent video at:", silent_mp4)
        print("Audio saved at:", audio_path)
        return

    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            silent_mp4,
            "-i",
            audio_path,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-c:a",
            "aac",
            "-shortest",
            out_mp4,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Saved audio-muxed video: {out_mp4}")


def main():
    parser = argparse.ArgumentParser(description="Drive 3D face speech motion from TTS text or a WAV file.")
    parser.add_argument("--text", type=str, default=None, help="Text for edge-tts to speak.")
    parser.add_argument("--voice", type=str, default="en-IN-PrabhatNeural", help="edge-tts voice name.")
    parser.add_argument("--wav", type=str, default=None, help="Path to existing .wav/.mp3 audio file.")
    parser.add_argument("--mood", choices=list(MOOD_PRESETS.keys()), default="friendly")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--out-name", type=str, default="speaking_persona")
    parser.add_argument("--jaw-width", type=float, default=0.0)
    parser.add_argument("--cheek-fullness", type=float, default=0.0)
    parser.add_argument("--brow-prominence", type=float, default=0.0)
    parser.add_argument("--chin-length", type=float, default=0.0)
    args = parser.parse_args()

    if not args.text and not args.wav:
        args.text = "Hey there! Your personalized 3D AI face is now speaking with real voice energy."

    os.makedirs(OUT_DIR, exist_ok=True)
    raw_audio_path = args.wav
    if args.text:
        tts_mp3 = os.path.join(OUT_DIR, f"{args.out_name}.mp3")
        asyncio.run(synthesize_tts(args.text, args.voice, tts_mp3))
        raw_audio_path = tts_mp3

    wav_path = os.path.join(OUT_DIR, f"{args.out_name}_16k.wav")
    wav_path = convert_to_wav(raw_audio_path, wav_path, target_sr=16000)

    jaw_env, duration = compute_jaw_envelope(wav_path, fps=args.fps, smoothing_win=5)
    base_verts, faces = load_base_vertices(IMAGE_PATH, MODEL_PATH, CANONICAL_OBJ)

    persona_traits = {
        "jaw_width": args.jaw_width,
        "cheek_fullness": args.cheek_fullness,
        "brow_prominence": args.brow_prominence,
        "chin_length": args.chin_length,
    }
    if any(abs(v) > 1e-6 for v in persona_traits.values()):
        base_verts = apply_persona_morph(base_verts, persona_traits)

    preset = MOOD_PRESETS[args.mood]

    silent_mp4 = os.path.join(OUT_DIR, f"{args.out_name}_silent.mp4")
    final_mp4 = os.path.join(OUT_DIR, f"{args.out_name}.mp4")
    writer = cv2.VideoWriter(silent_mp4, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (512, 512))

    for frame_i, jaw_open in enumerate(jaw_env):
        t = frame_i / args.fps
        blink_cycle = t % 2.8
        blink = math.sin((blink_cycle / 0.16) * math.pi) if blink_cycle < 0.16 else 0.0

        head_pitch = preset["head_pitch"] + 0.025 * math.sin(t * 2.7)
        head_yaw = preset["head_yaw"] + 0.045 * math.sin(t * 1.5)

        verts = apply_expression_and_speech(
            base_verts=base_verts,
            jaw_open=float(jaw_open),
            smile=preset["smile"],
            brow_up=preset["brow_up"],
            blink=float(blink),
            head_pitch=head_pitch,
            head_yaw=head_yaw,
        )
        writer.write(project_to_canvas(verts, faces, args.mood, float(jaw_open), t, canvas_size=512))

    writer.release()
    print(f"Generated {len(jaw_env)} frames ({duration:.2f}s) -> {silent_mp4}")
    mux_audio_video(silent_mp4, raw_audio_path, final_mp4)


if __name__ == "__main__":
    main()