import streamlit as st
import tempfile, os, numpy as np, cv2, torch
from mediapipe import solutions as mp_solutions
from models.gnn_model import GNNClassifier
from preprocess.build_graphs import build_graph_from_frames

# ------------------------------------------------------------
# App Setup
# ------------------------------------------------------------
st.set_page_config(page_title="DeepFake Detector (GNN Landmark)", layout="centered")
st.title("🧠 DeepFake Detector — GNN on Facial Landmarks")
st.write("Upload a short video, and the model will detect whether it is **Real** or **Fake** using facial landmarks and a Graph Neural Network (GNN).")

device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "checkpoints/gnn_best.pt"

# ------------------------------------------------------------
# Load model (cached)
# ------------------------------------------------------------
@st.cache_resource
def load_model(path=MODEL_PATH):
    model = GNNClassifier(in_dim=7, hidden_dims=[128, 128, 256], num_classes=2, dropout=0.2)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model

model = load_model()

# ------------------------------------------------------------
# File Upload
# ------------------------------------------------------------
uploaded_video = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv"])

if uploaded_video:
    temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_video.write(uploaded_video.read())
    temp_video.flush()
    st.video(temp_video.name)

    # ------------------------------------------------------------
    # Step 1: Extract facial landmarks using MediaPipe FaceMesh
    # ------------------------------------------------------------
    cap = cv2.VideoCapture(temp_video.name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_n = min(20, total_frames)
    frame_idxs = np.linspace(0, total_frames - 1, sample_n, dtype=int)

    mp_face_mesh = mp_solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.3
    )

    frames_landmarks = []
    for i in frame_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, frame = cap.read()
        if not ret:
            frames_landmarks.append(None)
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            frames_landmarks.append(None)
        else:
            pts = np.array([(p.x, p.y, p.z) for p in res.multi_face_landmarks[0].landmark])
            frames_landmarks.append(pts)
    cap.release()
    mp_face_mesh.close()

    # ------------------------------------------------------------
    # Step 2: Build graph from landmarks
    # ------------------------------------------------------------
    X, edge_index = build_graph_from_frames(frames_landmarks, temporal_connect=1)
    if X is None:
        st.error("⚠️ No face detected in any frame. Please try another video.")
    else:
        x = torch.from_numpy(X).float().to(device)
        edge_index_t = torch.from_numpy(edge_index).long().to(device)
        batch = torch.zeros(x.size(0), dtype=torch.long).to(device)

        # ------------------------------------------------------------
        # Step 3: Model Inference
        # ------------------------------------------------------------
        with torch.no_grad():
            logits = model(x, edge_index_t, batch=batch)
            prob_fake = torch.softmax(logits, dim=1)[0, 1].item()

        st.subheader("🔍 Prediction Result")
        st.metric("Predicted Fake Probability", f"{prob_fake:.3f}")

        if prob_fake > 0.5:
            st.error("🚨 Model Prediction: **FAKE VIDEO DETECTED**")
        else:
            st.success("✅ Model Prediction: **REAL VIDEO**")

    # Optional cleanup
    os.remove(temp_video.name)
