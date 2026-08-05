import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class GraphVideoDataset(Dataset):
    def __init__(self, graphs_dir, manifest_csv):
        self.graphs_dir = graphs_dir
        self.df = pd.read_csv(manifest_csv)

        # Support both old and new manifest formats
        if "video_id" in self.df.columns:
            self.id_col = "video_id"
        elif "graph_id" in self.df.columns:
            self.id_col = "graph_id"
        else:
            raise ValueError("Manifest must contain either 'video_id' or 'graph_id' column.")

        self.ids = self.df[self.id_col].tolist()
        self.paths = self.df["graph_path"].tolist()
        self.labels = self.df["label"].tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = os.path.join(self.graphs_dir, self.paths[idx])
        data = np.load(path)
        x = torch.tensor(data["X"], dtype=torch.float)
        edge_index = torch.tensor(data["edge_index"], dtype=torch.long)
        label = int(self.labels[idx])
        vid = self.ids[idx]
        return x, edge_index, label, vid
