# preprocess/build_graphs.py
import os, numpy as np, argparse
from mediapipe.python.solutions.face_mesh_connections import FACEMESH_TESSELATION
from tqdm import tqdm
import torch

def load_landmarks_npz(folder):
    """Load list of facial landmark arrays from a saved .npz file."""
    arr = np.load(os.path.join(folder, "landmarks.npz"))
    frames = []
    for k in arr.files:
        v = arr[k]
        if v.size == 0:
            frames.append(None)
        else:
            frames.append(v)  # shape (468,3)
    return frames


def build_graph_from_frames(frames, temporal_connect=1):
    """
    frames: list of landmark arrays or None, length T
    returns: node_features (N,F=7), edge_index (2,E)
    Each node = one facial landmark at one time step.
    """
    T = len(frames)
    L = 468  # MediaPipe landmarks
    node_map, nodes = {}, []
    for t in range(T):
        lm = frames[t]
        if lm is None:
            continue
        for i in range(len(lm)):
            node_map[(t, i)] = len(nodes)
            nodes.append((t, i))
    if not nodes:
        return None, None

    # ----- Node features -----
    X = []
    for (t, i) in nodes:
        x, y, z = frames[t][i]
        dx = dy = dz = 0.0
        if t > 0 and frames[t - 1] is not None:
            px, py, pz = frames[t - 1][i]
            dx, dy, dz = x - px, y - py, z - pz
        centroid = np.nanmean(frames[t][:, :2], axis=0)
        dist = np.linalg.norm(np.array([x, y]) - centroid)
        X.append([x, y, z, dx, dy, dz, dist])
    X = np.array(X, np.float32)

    # ----- Build edges -----
    edge_src, edge_dst = [], []
    frame_nodes = {}
    for idx, (t, i) in enumerate(nodes):
        frame_nodes.setdefault(t, {})[i] = idx

    # Spatial edges within a frame
    for t, lm_edges in frame_nodes.items():
        for a, b in FACEMESH_TESSELATION:
            if a in lm_edges and b in lm_edges:
                edge_src += [lm_edges[a], lm_edges[b]]
                edge_dst += [lm_edges[b], lm_edges[a]]

    # Temporal edges between frames
    for t in range(T - temporal_connect):
        if frames[t] is None or frames[t + 1] is None:
            continue
        for i in range(L):
            a = node_map.get((t, i))
            b = node_map.get((t + 1, i))
            if a is not None and b is not None:
                edge_src += [a, b]
                edge_dst += [b, a]

    edge_index = np.array([edge_src, edge_dst], np.int64)
    return X, edge_index


def process_all(preproc_root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    folders = sorted(os.listdir(preproc_root))
    for vid_folder in tqdm(folders, desc=f"Building graphs in {preproc_root}"):
        vpath = os.path.join(preproc_root, vid_folder)
        if not os.path.isdir(vpath):
            continue
        npz_path = os.path.join(vpath, "landmarks.npz")
        if not os.path.exists(npz_path):
            continue
        X, edge_index = build_graph_from_frames(load_landmarks_npz(vpath))
        if X is None:
            continue
        np.savez_compressed(
            os.path.join(out_dir, f"{vid_folder}.npz"),
            X=X,
            edge_index=edge_index
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preproc_root", required=True, help="Path to preprocessed landmarks directory")
    parser.add_argument("--out_dir", required=True, help="Output directory for graph files")
    args = parser.parse_args()

    process_all(args.preproc_root, args.out_dir)
