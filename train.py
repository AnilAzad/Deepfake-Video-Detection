# train.py
import torch, argparse, os, numpy as np, pandas as pd
from torch.utils.data import DataLoader
from utils.dataset_utils import GraphVideoDataset
from models.gnn_model import GNNClassifier
from sklearn.metrics import roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# -------------------------------------------------------------------
# Helper: Automatically rebuild manifest
# -------------------------------------------------------------------
def rebuild_manifest(graphs_root, out_csv="manifest.csv"):
    print("Rebuilding manifest automatically (scanning real/ and fake/ folders)...")
    data = []
    for label_name, label_value in [("real", 0), ("fake", 1)]:
        subdir = os.path.join(graphs_root, label_name)
        if not os.path.exists(subdir):
            print(f"⚠️ Missing folder: {subdir}")
            continue

        for f in sorted(os.listdir(subdir)):
            if f.endswith(".npz"):
                graph_id = os.path.splitext(f)[0]
                graph_path = os.path.join(label_name, f)  # relative path
                data.append({
                    "graph_id": graph_id,
                    "graph_path": graph_path,
                    "label": label_value
                })

    if not data:
        raise RuntimeError("No .npz graph files found under graphs/real or graphs/fake!")

    df = pd.DataFrame(data)
    df.to_csv(out_csv, index=False)
    print(f"Manifest rebuilt successfully with {len(df)} entries → {out_csv}")
    return out_csv

# -------------------------------------------------------------------
# Collate function
# -------------------------------------------------------------------
def collate_batch(batch):
    xs, edges, labels, vids, batch_vec = [], [], [], [], []
    offset = 0
    for i, (x, edge_index, label, vid) in enumerate(batch):
        n = x.size(0)
        xs.append(x)
        edges.append(edge_index + offset)
        batch_vec.append(torch.full((n,), i, dtype=torch.long))
        labels.append(label)
        vids.append(vid)
        offset += n
    x_cat = torch.cat(xs, dim=0)
    edge_cat = torch.cat(edges, dim=1)
    batch_vec = torch.cat(batch_vec, dim=0)
    labels = torch.tensor(labels, dtype=torch.long)
    return x_cat, edge_cat, batch_vec, labels, vids

# -------------------------------------------------------------------
# Training Function
# -------------------------------------------------------------------
def train(args):
    # ---------- Device ----------
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    # ---------- Manifest ----------
    if not os.path.exists(args.manifest):
        print(f"Manifest not found: {args.manifest}")
        args.manifest = rebuild_manifest(args.graphs_dir, "manifest.csv")

    df = pd.read_csv(args.manifest)
    if "graph_path" not in df.columns:
        raise ValueError("Manifest must have columns: graph_id, graph_path, label")

    # verify graph existence
    missing = 0
    for _, row in df.iterrows():
        if not os.path.exists(os.path.join(args.graphs_dir, row["graph_path"])):
            missing += 1
    if missing > 0:
        print(f"Detected {missing} missing graphs. Rebuilding manifest...")
        args.manifest = rebuild_manifest(args.graphs_dir, args.manifest)

    # ---------- Dataset ----------
    ds = GraphVideoDataset(args.graphs_dir, args.manifest)
    id_col = "video_id" if "video_id" in ds.df.columns else "graph_id"
    vids = ds.df[id_col].unique()
    np.random.shuffle(vids)
    split = int(0.8 * len(vids))
    train_vids, val_vids = set(vids[:split]), set(vids[split:])
    train_df = ds.df[ds.df[id_col].isin(train_vids)]
    val_df = ds.df[ds.df[id_col].isin(val_vids)]
    train_df.to_csv("train_manifest.csv", index=False)
    val_df.to_csv("val_manifest.csv", index=False)

    train_ds = GraphVideoDataset(args.graphs_dir, "train_manifest.csv")
    val_ds = GraphVideoDataset(args.graphs_dir, "val_manifest.csv")
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_batch)

    # ---------- Auto-detect input dim ----------
    sample_x, _, _, _, _ = next(iter(train_loader))
    in_dim = sample_x.size(1)
    print(f"Detected input dimension: {in_dim}")

    # ---------- Model ----------
    model = GNNClassifier(in_dim=in_dim, hidden_dims=[128, 128, 256],
                          num_classes=2, dropout=0.2).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_auc = 0.0
    for epoch in range(1, args.epochs + 1):
        # ----- Train -----
        model.train()
        total_loss, total_correct, total_samples = 0, 0, 0
        for x, edge_index, batch_vec, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            x, edge_index, batch_vec, labels = (
                x.to(device), edge_index.to(device),
                batch_vec.to(device), labels.to(device)
            )
            opt.zero_grad()
            logits = model(x, edge_index, batch=batch_vec)
            loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

        train_acc = total_correct / total_samples
        train_loss = total_loss / total_samples
        sched.step()

        # ----- Validation -----
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for x, edge_index, batch_vec, labels, _ in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]"):
                x, edge_index, batch_vec = x.to(device), edge_index.to(device), batch_vec.to(device)
                logits = model(x, edge_index, batch=batch_vec)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                all_probs.extend(probs)
                all_labels.extend(labels.numpy())

        auc = roc_auc_score(all_labels, all_probs)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, val_auc={auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
            torch.save(model.state_dict(), args.ckpt)
            print(f"New best model saved with AUC={best_auc:.4f}")   

    print(f"Training finished! Best Validation AUC = {best_auc:.4f}")

# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs_dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ckpt", default="checkpoints/gnn_best.pt")
    args = parser.parse_args()
    train(args)
