import math
import os
import uuid
import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
import trimesh

from persona_morph import apply_persona_morph, load_base_mesh_data, make_glb_unlit
from speak_persona import (
    CANONICAL_OBJ,
    IMAGE_PATH,
    MODEL_PATH,
    MOOD_PRESETS,
    OUT_DIR,
    apply_expression_and_speech,
    compute_jaw_envelope,
    convert_to_wav,
    load_base_vertices,
    mux_audio_video,
    project_to_canvas,
    synthesize_tts,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT_DIR, "static")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

app = FastAPI(title="AI 3D Face Personalization Studio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/outputs", StaticFiles(directory=OUT_DIR), name="outputs")


class RenderRequest(BaseModel):
    text: str = Field(default="Hello! I am your personalized 3D AI face in live web mode.")
    voice: str = Field(default="en-IN-PrabhatNeural")
    mood: str = Field(default="friendly")
    fps: int = Field(default=24, ge=12, le=30)
    jaw_width: float = Field(default=0.0, ge=-1.0, le=1.0)
    cheek_fullness: float = Field(default=0.0, ge=-1.0, le=1.0)
    brow_prominence: float = Field(default=0.0, ge=-1.0, le=1.0)
    chin_length: float = Field(default=0.0, ge=-1.0, le=1.0)


@app.get("/")
def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.post("/api/render")
async def render_persona(req: RenderRequest):
    if req.mood not in MOOD_PRESETS:
        raise HTTPException(status_code=400, detail=f"Invalid mood '{req.mood}'.")

    job_id = uuid.uuid4().hex[:8]
    base_name = f"web_{job_id}"

    # 1. Load base mesh & texture, apply PyTorch ML persona morph if non-zero
    base_verts, faces, vert_uvs, image_rgb = load_base_mesh_data(IMAGE_PATH, MODEL_PATH, CANONICAL_OBJ)
    traits = {
        "jaw_width": req.jaw_width,
        "cheek_fullness": req.cheek_fullness,
        "brow_prominence": req.brow_prominence,
        "chin_length": req.chin_length,
    }
    if any(abs(v) > 1e-6 for v in traits.values()):
        morphed_verts = apply_persona_morph(base_verts, traits)
    else:
        morphed_verts = base_verts

    # Export textured .glb for interactive 3D inspection
    glb_filename = f"{base_name}.glb"
    glb_path = os.path.join(OUT_DIR, glb_filename)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(image_rgb),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    visual = trimesh.visual.TextureVisuals(uv=vert_uvs, material=material)
    mesh = trimesh.Trimesh(vertices=morphed_verts, faces=faces, visual=visual, process=False)
    mesh.export(glb_path, include_normals=True)
    make_glb_unlit(glb_path)

    # 2. Synthesize speech & compute jaw envelope
    tts_mp3 = os.path.join(OUT_DIR, f"{base_name}.mp3")
    await synthesize_tts(req.text, req.voice, tts_mp3)

    wav_16k = os.path.join(OUT_DIR, f"{base_name}_16k.wav")
    wav_path = convert_to_wav(tts_mp3, wav_16k, target_sr=16000)
    jaw_env, duration = compute_jaw_envelope(wav_path, fps=req.fps, smoothing_win=5)

    # 3. Render animation frames + mux audio
    anim_verts_base, anim_faces = load_base_vertices(IMAGE_PATH, MODEL_PATH, CANONICAL_OBJ)
    if any(abs(v) > 1e-6 for v in traits.values()):
        anim_verts_base = apply_persona_morph(anim_verts_base, traits)

    preset = MOOD_PRESETS[req.mood]
    silent_mp4 = os.path.join(OUT_DIR, f"{base_name}_silent.mp4")
    final_mp4_name = f"{base_name}.mp4"
    final_mp4_path = os.path.join(OUT_DIR, final_mp4_name)

    writer = cv2.VideoWriter(silent_mp4, cv2.VideoWriter_fourcc(*"mp4v"), req.fps, (512, 512))
    for frame_i, jaw_open in enumerate(jaw_env):
        t = frame_i / req.fps
        blink_cycle = t % 2.8
        blink = math.sin((blink_cycle / 0.16) * math.pi) if blink_cycle < 0.16 else 0.0
        head_pitch = preset["head_pitch"] + 0.025 * math.sin(t * 2.7)
        head_yaw = preset["head_yaw"] + 0.045 * math.sin(t * 1.5)

        verts = apply_expression_and_speech(
            base_verts=anim_verts_base,
            jaw_open=float(jaw_open),
            smile=preset["smile"],
            brow_up=preset["brow_up"],
            blink=float(blink),
            head_pitch=head_pitch,
            head_yaw=head_yaw,
        )
        writer.write(project_to_canvas(verts, anim_faces, req.mood, float(jaw_open), t, canvas_size=512))
    writer.release()

    mux_audio_video(silent_mp4, tts_mp3, final_mp4_path)

    return {
        "job_id": job_id,
        "duration": round(duration, 2),
        "glb_url": f"/outputs/{glb_filename}",
        "video_url": f"/outputs/{final_mp4_name}",
    }