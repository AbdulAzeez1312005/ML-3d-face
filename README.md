# 3D AI Face Personalization Studio (`ai-3d-face`)

An end-to-end AI-powered 3D talking head and facial personalization web studio. Given a single portrait image, the pipeline reconstructs a 3D textured face mesh, applies customizable geometric morphs, synthesizes neural text-to-speech audio, and renders real-time lip-synced facial animation in an interactive Three.js viewer.

## Demo

![3D Face Studio demo](assets/demo-ai-3d-face.jpeg)

## Key Features

* **Single-Photo 3D Face Reconstruction:** Extracts 468 MediaPipe facial landmarks and maps them onto a canonical 3D face mesh with UV texture projection.

* **Parametric Facial Morphing:** Customize **Jaw Width**, **Cheek Fullness**, **Brow Prominence**, and **Chin Length** via a PyTorch neural morphing pipeline (`persona_morph.py`).

* **Neural Text-to-Speech & Moods:** Generates expressive voiceovers (e.g., `en-IN-PrabhatNeural`) with selectable persona moods (*Friendly*, *Confident*, *Calm*, *Excited*).

* **Real-Time 3D Talking Head Viewer:**

  * Interactive Three.js `.glb` viewer with `OrbitControls` (drag to orbit, scroll to zoom).

  * Real-time Web Audio API spectral analysis driving jaw opening, lip rounding/stretching, eyebrow emphasis, natural eye blinks, and subtle head cadence.

  * Procedural inner-mouth geometry (teeth and tongue) that dynamically appears during speech.

## Project Structure

```
ai-3d-face/
├── web_app.py                 # FastAPI backend & static asset server (/api/render, /outputs)
├── persona_morph.py           # PyTorch facial landmark & parametric mesh morphing
├── build_textured_face.py     # UV texture mapping and .obj / .glb mesh assembly
├── extract_face.py            # MediaPipe 468-landmark extraction utility
├── animate_persona.py         # Facial expression & speech keyframe animation
├── speak_persona.py           # Neural TTS synthesis and audio-video muxing
├── face_landmarker.task       # MediaPipe FaceLandmarker model bundle
├── persona_morph_net.pt       # Trained PyTorch weights for facial feature morphing
├── assets/
│   ├── input.jpeg               # Source portrait image
│   ├── canonical_face_model.obj # Base canonical 3D face topology
│   └── demo-ai-3d-face.jpeg     # Demo screenshot
├── static/
│   └── index.html             # Frontend UI + Three.js real-time 3D talking head rig
├── debug_previews/            # Intermediate mesh, material, and landmark preview artifacts
└── animation_out/             # Generated runtime outputs (.glb and .mp4 files)
```

## Prerequisites & Setup

* **OS:** Windows / Linux / macOS

* **Python Environment:** Anaconda / Miniconda (`face3d` environment)

* **Key Dependencies:** `fastapi`, `uvicorn`, `torch`, `opencv-python` (`cv2`), `mediapipe`, `numpy`, `edge-tts`, `trimesh`

### Activate the Environment

```bash
conda activate face3d
```

## Running the Application

1. Navigate to the project directory:

   ```bash
   cd C:\Users\abdul\ai-3d-face
   ```

2. Start the FastAPI server with Uvicorn:

   ```bash
   uvicorn web_app:app --reload
   ```

3. Open your browser and visit:

   ```
   http://127.0.0.1:8000
   ```

4. Choose a **Persona Mood**, enter your **Voice** and **Spoken Line**, adjust the facial feature sliders as desired, and click **Generate 3D & Speech**.

## Maintenance

* **Clearing Old Renders:** All generated `.glb` and `.mp4` files are saved inside `animation_out/`. You can safely delete the files inside `animation_out/` at any time to free up space—just keep the empty folder in place.

* **Version Control:** `.gitignore` is configured to exclude `__pycache__/`, `animation_out/`, and temporary cache files.
