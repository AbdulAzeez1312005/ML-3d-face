import os

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image
import trimesh

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(ROOT_DIR, "assets")
DEBUG_DIR = os.path.join(ROOT_DIR, "debug_previews")
IMAGE_PATH = os.path.join(ASSET_DIR, "input.jpeg")
MODEL_PATH = os.path.join(ROOT_DIR, "face_landmarker.task")
CANONICAL_OBJ = os.path.join(ASSET_DIR, "canonical_face_model.obj")
OUTPUT_GLB = os.path.join(DEBUG_DIR, "personalized_face.glb")
OUTPUT_OBJ = os.path.join(DEBUG_DIR, "personalized_face.obj")


def load_canonical_topology(obj_path: str):
    """Parse vertex indices, UV coordinates, and face definitions from canonical_face_model.obj."""
    canonical_verts = []
    uv_coords = []
    faces = []
    face_uvs = []

    with open(obj_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            prefix = parts[0]
            if prefix == "v" and len(parts) >= 4:
                canonical_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif prefix == "vt" and len(parts) >= 3:
                # Flip V for standard image/GLB texture orientation
                uv_coords.append([float(parts[1]), 1.0 - float(parts[2])])
            elif prefix == "f" and len(parts) >= 4:
                v_idx = []
                vt_idx = []
                for token in parts[1:]:
                    # Formats can be v, v/vt, v/vt/vn, or v//vn
                    tokens = token.split("/")
                    v_idx.append(int(tokens[0]) - 1)
                    if len(tokens) > 1 and tokens[1]:
                        vt_idx.append(int(tokens[1]) - 1)
                if len(v_idx) == 3:
                    faces.append(v_idx)
                    if len(vt_idx) == 3:
                        face_uvs.append(vt_idx)
                elif len(v_idx) > 3:
                    # Fan-triangulate quads/polygons if present
                    for i in range(1, len(v_idx) - 1):
                        faces.append([v_idx[0], v_idx[i], v_idx[i + 1]])
                        if len(vt_idx) == len(v_idx):
                            face_uvs.append([vt_idx[0], vt_idx[i], vt_idx[i + 1]])

    return (
        np.array(canonical_verts, dtype=np.float32),
        np.array(uv_coords, dtype=np.float32),
        np.array(faces, dtype=np.int64),
        np.array(face_uvs, dtype=np.int64) if len(face_uvs) == len(faces) else None,
    )


def detect_face_landmarks(image_path: str, model_path: str):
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
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )

    with vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    if not result.face_landmarks:
        raise RuntimeError(f"No face detected in '{image_path}'.")

    landmarks = result.face_landmarks[0]
    # Convert normalized landmarks into a 3D coordinate system (+X right, +Y up, +Z toward viewer)
    verts = np.array(
        [[lm.x * w, (1.0 - lm.y) * h, -lm.z * w] for lm in landmarks],
        dtype=np.float32,
    )

    # Center around the nose tip / bounding box center and normalize scale
    center = verts.mean(axis=0)
    verts = verts - center
    max_span = np.max(np.linalg.norm(verts, axis=1))
    if max_span > 0:
        verts = verts / max_span

    return verts, image_rgb


def build_per_vertex_uvs(canonical_verts, uv_coords, faces, face_uvs):
    """Map UV coordinates onto each canonical vertex index for clean GLB export."""
    num_verts = len(canonical_verts)
    vert_uvs = np.zeros((num_verts, 2), dtype=np.float32)
    assigned = np.zeros(num_verts, dtype=bool)

    if face_uvs is not None and len(uv_coords) > 0:
        for tri_v, tri_uv in zip(faces, face_uvs):
            for v_i, uv_i in zip(tri_v, tri_uv):
                if v_i < num_verts and uv_i < len(uv_coords) and not assigned[v_i]:
                    vert_uvs[v_i] = uv_coords[uv_i]
                    assigned[v_i] = True

    return vert_uvs


def main():
    os.makedirs(DEBUG_DIR, exist_ok=True)
    canonical_verts, uv_coords, faces, face_uvs = load_canonical_topology(CANONICAL_OBJ)
    detected_verts, image_rgb = detect_face_landmarks(IMAGE_PATH, MODEL_PATH)

    num_common = min(len(canonical_verts), len(detected_verts))
    final_verts = canonical_verts.copy()
    final_verts[:num_common] = detected_verts[:num_common]

    # Filter faces to valid vertex indices
    valid_mask = np.all((faces >= 0) & (faces < len(final_verts)), axis=1)
    valid_faces = faces[valid_mask]

    vert_uvs = build_per_vertex_uvs(canonical_verts, uv_coords, valid_faces, face_uvs)
    texture_img = Image.fromarray(image_rgb)

    visual = trimesh.visual.TextureVisuals(uv=vert_uvs, image=texture_img)
    mesh = trimesh.Trimesh(
        vertices=final_verts,
        faces=valid_faces,
        visual=visual,
        process=False,
    )

    mesh.export(OUTPUT_GLB)
    mesh.export(OUTPUT_OBJ)

    print(f"Canonical vertices: {len(canonical_verts)} | Detected landmarks: {len(detected_verts)}")
    print(f"Exported textured mesh to '{OUTPUT_GLB}' and '{OUTPUT_OBJ}'")
    print(f"Mesh bounds (normalized): min={mesh.bounds[0].round(3)}, max={mesh.bounds[1].round(3)}")


if __name__ == "__main__":
    main()