import os
import csv

graph_root = "graphs"
output_file = "manifest.csv"

rows = []
for label_name, label_val in [("real", 0), ("fake", 1)]:
    subdir = os.path.join(graph_root, label_name)
    for fname in sorted(os.listdir(subdir)):
        if fname.endswith(".npz"):
            graph_id = os.path.splitext(fname)[0]
            rel_path = f"{label_name}/{fname}"
            rows.append([graph_id, rel_path, label_val])

with open(output_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["graph_id", "graph_path", "label"])
    writer.writerows(rows)

print(f"Manifest rebuilt: {output_file} with {len(rows)} entries")
