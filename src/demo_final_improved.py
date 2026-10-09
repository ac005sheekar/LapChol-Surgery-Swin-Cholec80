import cv2, torch, numpy as np, yaml, os
from collections import Counter
from ultralytics import YOLO
from src.model_multitask import SwinTemporalMultiTask
from src.utils import load_checkpoint
from src.config import ID2PHASE

# ---------- CONFIG ----------
VIDEO_IDS = ["video61", "video62", "video63"]   # change / add as needed
OUTPUT_PREFIX = "demo_improved_"

T = 12
STRIDE = 8
FRAME_SIZE = 224
FRAME_STEP = 25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SKIP_FRAMES = 100   # skip warm‑up

# ---------- Load YOLO (YOLOv11s, just trained) ----------
yolo_path = 'runs/detect/train-3/weights/best.pt'
print(f"Loading YOLO from {yolo_path}...")
yolo_model = YOLO(yolo_path)

print("Loading phase model...")
with open('configs/default.yaml') as f:
    cfg = yaml.safe_load(f)
phase_model = SwinTemporalMultiTask(
    swin_variant='swin_t', num_layers=2, nhead=8,
    dim_feedforward=2048, dropout=0.1, pretrained=False, num_tools=7
).to(DEVICE)
load_checkpoint('checkpoints/best_model_multitask.pth', phase_model)
phase_model.eval()

video_dir = cfg['data']['raw_videos']
mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
std  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

def predict_phase(current_img_num, tensors):
    needed = (T - 1) * STRIDE + 1
    if current_img_num < needed:
        return None

    indices = [current_img_num - (T - 1 - i) * STRIDE for i in range(T)]
    try:
        # Ensure each tensor is (C,H,W) by squeezing any leading dim
        clip = torch.stack([tensors[i-1].squeeze(0) for i in indices]).unsqueeze(0).to(DEVICE)
    except Exception as e:
        print(f"  Frame {current_img_num}: error building clip: {e}")
        return None

    # Debug: print shape for the first processed frame
    if current_img_num == SKIP_FRAMES + 1:
        print(f"  Debug: tensor shape at idx {indices[0]-1} = {tensors[indices[0]-1].shape}")
        print(f"  Debug: clip shape after stack = {clip.shape}")

    if clip.dim() != 5:
        print(f"  Frame {current_img_num}: clip dim = {clip.dim()} (expected 5)")
        return None

    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            phase_logits, _ = phase_model(clip)
        probs = torch.softmax(phase_logits, dim=-1)
        pred = probs[0, -1].argmax().item()
        conf = probs[0, -1, pred].item()

    # Print first few predictions
    if current_img_num <= SKIP_FRAMES + 5 or current_img_num % 500 == 0:
        print(f"  Frame {current_img_num}: predicted {ID2PHASE[pred]} (conf {conf:.3f})")

    return ID2PHASE[pred], conf

for VIDEO_ID in VIDEO_IDS:
    OUTPUT_VIDEO = f"{OUTPUT_PREFIX}{VIDEO_ID}.mp4"
    frame_dir = os.path.join(video_dir, VIDEO_ID)
    png_files = sorted([f for f in os.listdir(frame_dir) if f.endswith('.png')])
    img_nums = [int(f.replace(f"{VIDEO_ID}_", "").replace(".png", "")) for f in png_files]

    print(f"\nProcessing {VIDEO_ID} ({len(img_nums)} frames)...")
    tensors = []
    for n in img_nums:
        path = f"{frame_dir}/{VIDEO_ID}_{n:06d}.png"
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (FRAME_SIZE, FRAME_SIZE))
        t = torch.from_numpy(img).float().permute(2,0,1) / 255.0   # (3, H, W)
        # Subtract per-channel mean/std – using squeeze to remove the batch dim of mean/std
        t = (t - mean.squeeze(0)) / std.squeeze(0)
        tensors.append(t)   # shape: (3, H, W)

    if len(img_nums) <= SKIP_FRAMES:
        print(f"  Video too short, skipping.")
        continue
    img_nums_trim = img_nums[SKIP_FRAMES:]

    first_frame = cv2.imread(f"{frame_dir}/{VIDEO_ID}_{img_nums_trim[0]:06d}.png")
    H, W = first_frame.shape[:2]
    out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), 25.0, (W, H))

    phase_history = []
    all_pred_phases = set()   # track which phases appear

    for idx, n in enumerate(img_nums_trim, start=SKIP_FRAMES):
        img_path = f"{frame_dir}/{VIDEO_ID}_{n:06d}.png"
        # YOLO detection
        results = yolo_model(img_path, conf=0.25, verbose=False)
        annotated = results[0].plot()

        # Phase prediction
        pi = predict_phase(n, tensors)
        if pi is not None:
            phase_name, conf = pi
            phase_history.append(phase_name)
            if len(phase_history) > 10:
                phase_history.pop(0)
            smoothed = Counter(phase_history).most_common(1)[0][0]
            all_pred_phases.add(smoothed)
            text = f"Phase: {smoothed} ({conf:.2f})"
        else:
            text = "Phase: ???"

        # ---------- Smaller, well‑placed text ----------
        cv2.putText(annotated, text, (10, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 255), 2)                 # yellow, smaller
        cv2.putText(annotated, f"Frame: {n}", (W-250, H-20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255,255,255), 1)                # frame counter, smaller

        out.write(annotated)
        if (idx - SKIP_FRAMES + 1) % 100 == 0:
            print(f"  {VIDEO_ID}: {idx}/{len(img_nums)}")

    out.release()
    print(f"  Saved {OUTPUT_VIDEO}")
    print(f"  Unique phases predicted in {VIDEO_ID}: {sorted(all_pred_phases)}")

print("\nAll improved demos complete.")