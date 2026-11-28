import os

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from scipy.spatial import Delaunay
import trimesh

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(ROOT_DIR, "assets")
DEBUG_DIR = os.path.join(ROOT_DIR, "debug_previews")
IMAGE_PATH = os.path.join(ASSET_DIR, "input.jpeg")
MODEL_PATH = os.path.join(ROOT_DIR, "face_landmarker.task")
OUTPUT_OBJ = os.path.join(DEBUG_DIR, "face_mesh.obj")
OUTPUT_COLORED_OBJ = os.path.join(DEBUG_DIR, "face_mesh_colored.obj")
OUTPUT_PREVIEW = os.path.join(DEBUG_DIR, "landmarks_preview.jpg")


def main():
    os.makedirs(DEBUG_DIR, exist_ok=True)
    image_bgr = cv2.imread(IMAGE_PATH)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read '{IMAGE_PATH}'. Check the file name and path.")

    h, w, _ = image_bgr.shape
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )

    with vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    if not result.face_landmarks:
        raise RuntimeError(f"No face detected in {IMAGE_PATH}. Try a clearer, well-lit front-facing photo.")

    landmarks = result.face_landmarks[0]

    # Convert normalized landmarks to 3D coordinates (flip Y for standard 3D +Y up)
    vertices = np.array(
        [[lm.x * w, (1.0 - lm.y) * h, -lm.z * w] for lm in landmarks],
        dtype=np.float32,
    )

    # Sample RGB colors from the input photo at each landmark's pixel position
    vertex_colors = []
    for lm in landmarks:
        px = min(max(int(lm.x * w), 0), w - 1)
        py = min(max(int(lm.y * h), 0), h - 1)
        r, g, b = image_rgb[py, px]
        vertex_colors.append([r, g, b, 255])
    vertex_colors = np.array(vertex_colors, dtype=np.uint8)

    # Triangulate 2D XY projection of the landmarks to build mesh faces
    tri = Delaunay(vertices[:, :2])
    mesh = trimesh.Trimesh(vertices=vertices, faces=tri.simplices, process=False)
    mesh.export(OUTPUT_OBJ)

    colored_mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=tri.simplices,
        vertex_colors=vertex_colors,
        process=False,
    )
    colored_mesh.export(OUTPUT_COLORED_OBJ)

    # Draw landmark dots on a preview image to verify alignment
    preview = image_bgr.copy()
    for lm in landmarks:
        cx = min(max(int(lm.x * w), 0), w - 1)
        cy = min(max(int(lm.y * h), 0), h - 1)
        cv2.circle(preview, (cx, cy), 1, (0, 255, 0), -1)
    cv2.imwrite(OUTPUT_PREVIEW, preview)

    print(f"Detected {len(landmarks)} 3D landmarks.")
    print(f"Saved: {OUTPUT_OBJ}, {OUTPUT_COLORED_OBJ}, and {OUTPUT_PREVIEW}")

    if result.face_blendshapes:
        shapes = sorted(
            result.face_blendshapes[0],
            key=lambda s: s.score,
            reverse=True,
        )[:8]
        print("\nTop active expression blendshapes:")
        for s in shapes:
            print(f"  - {s.category_name}: {s.score:.3f}")


if __name__ == "__main__":
    main()