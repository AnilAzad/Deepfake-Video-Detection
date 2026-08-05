# 🧠 Deepfake Video Detection Using Graph Neural Networks (GNN)

Deepfake videos pose a growing threat by enabling realistic yet fake manipulations of faces.  
Traditional CNN/RNN-based detection models struggle to capture subtle geometric inconsistencies in facial movements and landmark relationships.

This project introduces a **Graph Neural Network (GNN)**–based approach for Deepfake Detection using **facial landmark graphs** extracted from videos.  
Each video is converted into a graph with nodes (landmarks) and edges (landmark connections), and the GNN learns structural differences between real and fake videos.

---

## 📌 Features

### ✔️ End-to-End Deepfake Detection Pipeline
- Facial landmark extraction  
- Graph construction (`X` + `edge_index`)  
- Automatic `.npz` dataset handling  
- Manifest auto-generation and repair  

### ✔️ Custom GNN Architecture
- Sparse Graph Convolution  
- Per-graph Global Attention Pooling  
- LayerNorm + Residual connections  
- Multi-layer classifier  

---

## 🗂️ Project Directory Structure

```
DEEPFAKE-GNN/
│
├── preprocess/
│   └── extract_landmarks.py       # Extracts face landmarks using MediaPipe
│
├── Data/
│   ├── real/                      # 1000 real videos              
│   └── fake/                      # 1000 fake videos
│
├── graphs/                        # Generated .npz graph files
│   ├── real/
│   └── fake/
│
├── utils/
│   └── dataset_utils.py           # GraphVideoDataset + normalization
│
├── models/
│   └── gnn_model.py               # GNN architecture
│
├── train.py                       # Full training pipeline (FPS-friendly)
├── manifest.csv                   # Auto-rebuilt dataset index
├── checkpoints/                   # Saved models (gnn_best.pt)
│
└── README.md                      # Documentation
└── requirements.txt
```

---

## ⚙️ Installation

### 1. Create Virtual Environment
```bash
python3 -m venv mp10_env
source mp10_env/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt

```
### 3. Extract landmarks for real and fake videos:
```bash
python preprocess/extract_landmarks.py --videos_dir data/real --out_dir preproc/real --frames 40
python preprocess/extract_landmarks.py --videos_dir data/fake --out_dir preproc/fake --frames 40

```

### 4. Build graphs

```bash
python preprocess/build_graphs.py --preproc_root preproc/real --out_dir graphs/real --add_temporal_feature
python preprocess/build_graphs.py --preproc_root preproc/fake --out_dir graphs/fake --add_temporal_feature

```
---

## 📥 Dataset Format

Folder structure:

```
graphs/
    real/
        000.npz
        001.npz
    fake/
        000.npz
        001.npz
```
### 5. Create manifest.csv

```bash
python rebuild_manifest.py

```
The script will automatically rebuild `manifest.csv` if missing or corrupted.

---

### 6. Training the Model

```bash
python train.py --graphs_dir graphs --manifest manifest.csv --epochs 40 --batch 8 --ckpt checkpoints/gnn_best.pt
```

During training, you will see:

- Train loss  
- Train accuracy  
- Validation AUC  
- Best model automatically saved  

---

## 🎯 Output

Trained model is saved at:

```
checkpoints/gnn_best.pt
```

---
### 7. Evaluate


```bash
python evaluate.py --graphs_dir graphs --manifest manifest.csv --ckpt checkpoints/gnn_best.pt
```

### 8. Run App

```bash
streamlit run app.py

```

---

## 👤 Author

NAME: ANIL KUMAR AZAD (225CS1013)

Department: Computer Science and Engineering
Program: M.Tech – Product Development Lab

