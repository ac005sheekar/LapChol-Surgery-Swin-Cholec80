import argparse
import yaml
import os
import numpy as np
import torch
import cv2
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, jaccard_score, classification_report

from src.model import SwinTemporalTransformer
from src.utils import set_seed, load_checkpoint
from src.config import NUM_PHASES, ID2PHASE


def sliding_window_predict(model, video_dir, video_id, T, stride, frame_size, device, frame_step):
    """
    Process all PNG frames of a video and return per‑frame predictions.
    """
    vid_frame_dir = os.path.join(video_dir, video_id)
    if not os.path.isdir(vid_frame_dir):
        raise FileNotFoundError(f"Directory not found: {vid_frame_dir}")

    # Load and sort all PNG frame paths
    png_files = sorted([f for f in os.listdir(vid_frame_dir) if f.endswith('.png')])
    if not png_files:
        raise FileNotFoundError(f"No PNG files in {vid_frame_dir}")

    # Parse image numbers from filenames (e.g., video01_000001.png -> 1)
    img_nums = [int(f.replace(f"{video_id}_", "").replace(".png", "")) for f in png_files]

    # Pre‑load all frames as tensors (safe for <2000 frames per video)
    frames = []
    for img_num in img_nums:
        img_path = os.path.join(vid_frame_dir, f"{video_id}_{img_num:06d}.png")
        frame = cv2.imread(img_path)
        if frame is None:
            frame = np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame_size, frame_size))
        frames.append(frame)

    frames = np.stack(frames)  # (N, H, W, C)
    frames_tensor = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    frames_tensor = (frames_tensor - mean) / std

    total_frames = len(frames_tensor)
    pred_scores = np.zeros((total_frames, NUM_PHASES))
    counts = np.zeros(total_frames)

    model.eval()
    window = (T - 1) * stride + 1   # window in image steps
    with torch.no_grad():
        for start_img in tqdm(range(1, total_frames - window + 2), desc=f'Evaluating {video_id}'):
            clip_indices = [start_img + i * stride - 1 for i in range(T)]  # 0‑based
            clip = frames_tensor[clip_indices].unsqueeze(0).to(device)  # (1, T, C, H, W)
            with torch.amp.autocast('cuda'):
                logits = model(clip)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()  # (T, NUM_PHASES)
            for i, idx in enumerate(clip_indices):
                pred_scores[idx] += probs[i]
                counts[idx] += 1

    counts[counts == 0] = 1
    avg_probs = pred_scores / counts[:, None]
    predictions = np.argmax(avg_probs, axis=1)
    return predictions


def main(config_path, checkpoint_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() else 'cpu')
    set_seed(cfg['training']['seed'])

    # Load model
    model = SwinTemporalTransformer(
        swin_variant=cfg['model']['swin_variant'],
        num_layers=int(cfg['model']['num_layers']),
        nhead=int(cfg['model']['nhead']),
        dim_feedforward=int(cfg['model']['dim_feedforward']),
        dropout=float(cfg['model']['dropout']),
        pretrained=False
    ).to(device)

    load_checkpoint(checkpoint_path, model)
    print(f"Loaded checkpoint from {checkpoint_path}")

    test_vids = [f"video{str(i).zfill(2)}" for i in cfg['splits']['test_videos']]
    video_dir = cfg['data']['raw_videos']
    frame_step = cfg['data'].get('frame_step', 25)

    # Load ground truth CSV
    import pandas as pd
    df = pd.read_csv(cfg['data']['processed_csv'])

    all_preds = []
    all_labels = []

    for vid in test_vids:
        predictions = sliding_window_predict(
            model, video_dir, vid,
            T=cfg['model']['temporal_length'],
            stride=cfg['training']['frame_stride'],
            frame_size=cfg['training']['frame_size'],
            device=device,
            frame_step=frame_step
        )
        # Get ground truth for this video, matching the 1‑fps PNG frames
        vid_df = df[df['video_id'] == vid].sort_values('frame_idx')
        # The prediction is for each image step (1‑fps). We need labels at those steps.
        # The annotations are at original 25‑fps; we sample every 25th frame.
        max_orig_frame = vid_df['frame_idx'].max()
        img_count = (max_orig_frame // frame_step) + 1
        gt_labels = []
        for img_num in range(1, img_count + 1):
            orig_frame = (img_num - 1) * frame_step
            label_row = vid_df[vid_df['frame_idx'] == orig_frame]['phase_label']
            if len(label_row) > 0:
                gt_labels.append(label_row.values[0])
            else:
                gt_labels.append(-1)
        gt_labels = np.array(gt_labels)

        # Ensure lengths match
        min_len = min(len(predictions), len(gt_labels))
        all_preds.append(predictions[:min_len])
        all_labels.append(gt_labels[:min_len])

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    # Compute metrics
    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    f1_per_class = f1_score(all_labels, all_preds, average=None)
    jaccard = jaccard_score(all_labels, all_preds, average='macro')

    print("\n" + "="*50)
    print("TEST SET RESULTS")
    print("="*50)
    print(f"Accuracy:  {acc:.4f}")
    print(f"F1 (macro): {f1_macro:.4f}")
    print(f"Jaccard (macro): {jaccard:.4f}")
    print("\nPer‑class F1 scores:")
    for i, score in enumerate(f1_per_class):
        print(f"  {ID2PHASE[i]}: {score:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=list(ID2PHASE.values())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth')
    args = parser.parse_args()
    main(args.config, args.checkpoint)