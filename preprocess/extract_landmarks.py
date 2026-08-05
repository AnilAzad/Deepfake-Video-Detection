# preprocess/extract_landmarks.py
import cv2, os, argparse, numpy as np
from tqdm import tqdm
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

def sample_indices(num_frames, target=40):
    """Uniformly sample frame indices."""
    if num_frames <= target:
        return list(range(num_frames))
    step = num_frames / target
    return [int(i * step) for i in range(target)]

def extract_from_video(video_path, frames_per_video=40):
    """Extract facial landmarks from selected frames of a video."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        return []

    indices = sample_indices(total, frames_per_video)
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.3
    )

    landmarks_list = []
    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        if i in indices:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(img_rgb)
            if not results.multi_face_landmarks:
                landmarks_list.append(None)
            else:
                lm = results.multi_face_landmarks[0]
                pts = np.array([(p.x, p.y, p.z) for p in lm.landmark], dtype=np.float32)
                landmarks_list.append(pts)

    cap.release()
    face_mesh.close()
    return landmarks_list

def process_dir(videos_root, out_root, frames_per_video=40):
    """Process all videos in a directory and extract facial landmarks."""
    os.makedirs(out_root, exist_ok=True)
    video_files = [
        os.path.join(videos_root, f)
        for f in sorted(os.listdir(videos_root))
        if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
    ]

    print(f"Processing {len(video_files)} videos from {videos_root}...")
    for vid_path in tqdm(video_files):
        vid_name = os.path.splitext(os.path.basename(vid_path))[0]
        out_dir = os.path.join(out_root, vid_name)
        if os.path.exists(os.path.join(out_dir, "landmarks.npz")):
            continue

        os.makedirs(out_dir, exist_ok=True)
        landmarks = extract_from_video(vid_path, frames_per_video)
        if len(landmarks) == 0:
            print(f"⚠️ Skipped {vid_name} (no readable frames)")
            continue

        # Save landmark data
        np.savez_compressed(
            os.path.join(out_dir, "landmarks.npz"),
            *[arr if arr is not None else np.array([]) for arr in landmarks]
        )
        # Save meta info
        with open(os.path.join(out_dir, "meta.txt"), "w") as f:
            f.write(vid_path)

    print(f"✅ Landmarks saved in {out_root}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_dir", required=True, help="Directory with input videos")
    parser.add_argument("--out_dir", required=True, help="Output directory for landmarks")
    parser.add_argument("--frames", type=int, default=40, help="Frames sampled per video")
    args = parser.parse_args()

    process_dir(args.videos_dir, args.out_dir, frames_per_video=args.frames)
