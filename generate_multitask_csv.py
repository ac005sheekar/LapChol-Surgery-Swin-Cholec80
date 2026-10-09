import os
import pandas as pd
from src.config import PHASE2ID

PHASE_ANN_DIR = "data/raw/phase_annotations"
TOOL_ANN_DIR = "data/raw/tool_annotations"
OUTPUT_CSV = "data/processed/multitask_labels.csv"

TOOL_NAMES = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]

rows = []
for ann_file in sorted(os.listdir(PHASE_ANN_DIR)):
    if not ann_file.endswith('-phase.txt'):
        continue
    video_id = ann_file.replace('-phase.txt', '')
    tool_file = os.path.join(TOOL_ANN_DIR, f"{video_id}-tool.txt")
    if not os.path.exists(tool_file):
        print(f"Missing tool file for {video_id}, skipping.")
        continue

    # Read phase labels
    phase_dict = {}
    with open(os.path.join(PHASE_ANN_DIR, ann_file)) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('Frame'):
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                parts = line.split()
            if len(parts) != 2:
                continue
            frame_idx = int(parts[0])
            phase_name = parts[1].strip()
            if phase_name in PHASE2ID:
                phase_dict[frame_idx] = PHASE2ID[phase_name]

    # Read tool labels
    tool_dict = {}
    with open(tool_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('Frame'):
                continue
            parts = line.split('\t')
            if len(parts) != 8:
                parts = line.split()
            if len(parts) != 8:
                continue
            frame_idx = int(parts[0])
            tool_vec = [int(x) for x in parts[1:]]
            tool_dict[frame_idx] = tool_vec

    # Merge on common frames
    common_frames = sorted(set(phase_dict.keys()).intersection(set(tool_dict.keys())))
    for f_idx in common_frames:
        rows.append((video_id, f_idx, phase_dict[f_idx], *tool_dict[f_idx]))

df = pd.DataFrame(rows, columns=['video_id', 'frame_idx', 'phase_label'] + TOOL_NAMES)
df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Multi‑task CSV saved: {OUTPUT_CSV}")
print(f"   Rows: {len(df)}")
print(f"   Unique phases: {df['phase_label'].nunique()}")
print(f"   Tool columns: {TOOL_NAMES}")