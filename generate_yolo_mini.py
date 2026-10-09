import os, cv2, shutil

TOOL_ANN_DIR = "data/raw/tool_annotations"
VIDEO_DIR   = "data/raw/videos"
OUTPUT_DIR  = "data/yolo_dataset"
FRAME_STEP  = 25
SUBSAMPLE   = 50   # only 1 image every 50 → ~35 per video → tiny disk usage

TOOL_NAMES  = ["Grasper","Bipolar","Hook","Scissors","Clipper","Irrigator","SpecimenBag"]
BOX_CENTERS = [
    (0.2,0.2), (0.4,0.2), (0.5,0.5), (0.7,0.3),
    (0.5,0.8), (0.2,0.7), (0.8,0.6)
]
BOX_W, BOX_H = 0.08, 0.08

os.makedirs(f"{OUTPUT_DIR}/images/train", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/labels/train", exist_ok=True)

train_vids = [f"video{str(i).zfill(2)}" for i in range(1, 41)]

for vid in train_vids:
    tfile = f"{TOOL_ANN_DIR}/{vid}-tool.txt"
    if not os.path.exists(tfile): continue

    presence = {}
    with open(tfile) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('Frame'): continue
            parts = line.split('\t')
            if len(parts)!=8: parts = line.split()
            if len(parts)!=8: continue
            presence[int(parts[0])] = [int(x) for x in parts[1:]]

    pngs = sorted([f for f in os.listdir(f"{VIDEO_DIR}/{vid}") if f.endswith('.png')])
    for idx, fname in enumerate(pngs):
        if idx % SUBSAMPLE != 0: continue
        img_num = int(fname.replace(f"{vid}_","").replace(".png",""))
        orig_f  = (img_num - 1) * FRAME_STEP
        key     = (orig_f // 25) * 25
        tools   = presence.get(key, [0]*7)

        img_path = f"{VIDEO_DIR}/{vid}/{fname}"
        img = cv2.imread(img_path)
        if img is None: continue
        H, W = img.shape[:2]

        # Write YOLO label
        label_path = f"{OUTPUT_DIR}/labels/train/{vid}_{img_num:06d}.txt"
        with open(label_path, 'w') as lf:
            for tid, on in enumerate(tools):
                if on:
                    lf.write(f"{tid} {BOX_CENTERS[tid][0]:.6f} {BOX_CENTERS[tid][1]:.6f} {BOX_W:.6f} {BOX_H:.6f}\n")

        # Copy image (only ~35 per video → negligible space)
        dst = f"{OUTPUT_DIR}/images/train/{fname}"
        if not os.path.exists(dst):
            shutil.copy2(img_path, dst)

    print(f"Processed {vid}")

print("Mini dataset ready.")