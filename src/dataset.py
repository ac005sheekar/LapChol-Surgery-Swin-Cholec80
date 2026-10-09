import os
import pandas as pd
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from src.config import PHASE2ID

# ... keep your existing build_label_csv and Cholec80TrainDataset ...

class Cholec80MultiTaskDataset(Dataset):
    """
    Returns (frames, phase_labels, tool_labels)
    frames: (T, C, H, W)
    phase_labels: (T,) long
    tool_labels: (T, 7) float
    """
    def __init__(self, csv_path, video_dir, video_ids, T, stride,
                 frame_size=224, frame_step=25, clip_stride=1):
        df = pd.read_csv(csv_path)
        self.video_dir = video_dir
        self.T = T
        self.stride = stride
        self.frame_size = frame_size
        self.frame_step = frame_step
        self.clip_stride = clip_stride

        self.df = df[df['video_id'].isin(video_ids)].reset_index(drop=True)
        self.tool_cols = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]

        # Build sample list (video_id, start_img_num)
        self.samples = []
        for vid in video_ids:
            vid_df = self.df[self.df['video_id'] == vid]
            if vid_df.empty:
                continue
            max_orig_frame = vid_df['frame_idx'].max()
            max_img_num = (max_orig_frame // self.frame_step) + 1
            window = (self.T - 1) * self.stride + 1
            for start_img in range(1, max_img_num - window + 2, self.clip_stride):
                self.samples.append((vid, start_img))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_id, start_img = self.samples[idx]
        vid_frame_dir = os.path.join(self.video_dir, video_id)

        frames, phase_labels, tool_labels = [], [], []
        for i in range(self.T):
            img_num = start_img + i * self.stride
            orig_frame = (img_num - 1) * self.frame_step

            # Read image
            img_path = os.path.join(vid_frame_dir, f"{video_id}_{img_num:06d}.png")
            frame = cv2.imread(img_path)
            if frame is None:
                frame = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frames.append(frame)

            # Phase label
            phase_row = self.df[(self.df['video_id'] == video_id) &
                                (self.df['frame_idx'] == orig_frame)]['phase_label']
            if len(phase_row) > 0:
                phase_labels.append(phase_row.values[0])
            else:
                phase_labels.append(-1)

            # Tool labels (7‑dim binary vector)
            tool_row = self.df[(self.df['video_id'] == video_id) &
                               (self.df['frame_idx'] == orig_frame)][self.tool_cols]
            if len(tool_row) > 0:
                tool_vec = tool_row.values[0].astype(np.float32)
            else:
                tool_vec = np.zeros(7, dtype=np.float32)
            tool_labels.append(tool_vec)

        # Convert to tensors
        frames = np.stack(frames, axis=0)  # (T, H, W, C)
        frames = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        frames = (frames - mean) / std

        phase_labels = torch.tensor(phase_labels, dtype=torch.long)
        tool_labels = torch.tensor(np.stack(tool_labels, axis=0), dtype=torch.float)
        return frames, phase_labels, tool_labels