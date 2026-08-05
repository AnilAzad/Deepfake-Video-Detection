# evaluate.py
import torch, argparse, os
from utils.dataset_utils import GraphVideoDataset
from torch.utils.data import DataLoader
from models.gnn_model import GNNClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
import numpy as np

def collate_batch(batch):
    xs=[]; edges=[]; batch_vec=[]; vids=[]; labels=[]
    offset=0
    for i,(x,edge_index,label,vid) in enumerate(batch):
        xs.append(x); edges.append(edge_index + offset)
        batch_vec.append(torch.full((x.size(0),), i, dtype=torch.long))
        labels.append(label); vids.append(vid)
        offset += x.size(0)
    return torch.cat(xs,0), torch.cat(edges,1), torch.cat(batch_vec,0), torch.tensor(labels), vids

def evaluate(graphs_dir, manifest, ckpt):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = GraphVideoDataset(graphs_dir, manifest)
    loader = DataLoader(ds, batch_size=8, collate_fn=collate_batch)
    model = GNNClassifier().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    all_probs=[]; all_labels=[]
    with torch.no_grad():
        for x, edge_index, batch_vec, labels, vids in loader:
            x = x.to(device); edge_index = edge_index.to(device); batch_vec = batch_vec.to(device)
            logits = model(x, edge_index, batch=batch_vec)
            probs = torch.softmax(logits,1)[:,1].cpu().numpy()
            all_probs.extend(probs.tolist()); all_labels.extend(labels.tolist())
    auc = roc_auc_score(all_labels, all_probs)
    preds = (np.array(all_probs) > 0.5).astype(int)
    print("AUC:", auc)
    print(classification_report(all_labels, preds))
    print("Confusion matrix:\n", confusion_matrix(all_labels, preds))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs_dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--ckpt", required=True)
    args = parser.parse_args()
    evaluate(args.graphs_dir, args.manifest, args.ckpt)
