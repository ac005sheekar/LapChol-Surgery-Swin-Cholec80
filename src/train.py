import argparse
import yaml
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

from src.dataset import Cholec80TrainDataset, build_label_csv
from src.model import SwinTemporalTransformer
from src.utils import set_seed, AverageMeter, save_checkpoint
from src.config import NUM_PHASES


def train_epoch(model, loader, criterion, optimizer, scheduler, device, epoch, scaler):
    model.train()
    losses = AverageMeter()
    loop = tqdm(loader, desc=f'Train E{epoch}')
    for frames, labels in loop:
        frames, labels = frames.to(device), labels.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            logits = model(frames)
            loss = criterion(logits.reshape(-1, NUM_PHASES), labels.reshape(-1))

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()   # OneCycle steps per batch

        losses.update(loss.item(), frames.size(0))
        loop.set_postfix(loss=losses.avg, lr=optimizer.param_groups[0]['lr'])
    return losses.avg


def validate(model, loader, criterion, device):
    model.eval()
    losses = AverageMeter()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for frames, labels in tqdm(loader, desc='Validation'):
            frames, labels = frames.to(device), labels.to(device)
            with torch.amp.autocast('cuda'):
                logits = model(frames)
                loss = criterion(logits.reshape(-1, NUM_PHASES), labels.reshape(-1))
            losses.update(loss.item(), frames.size(0))
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())
    all_preds = np.concatenate(all_preds).flatten()
    all_labels = np.concatenate(all_labels).flatten()
    acc = (all_preds == all_labels).mean()
    return losses.avg, acc


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() else 'cpu')
    set_seed(cfg['training']['seed'])

    # Step 1: CSV
    os.makedirs("data/processed", exist_ok=True)
    csv_path = cfg['data']['processed_csv']
    if not os.path.exists(csv_path):
        print("Building frame_labels.csv from raw annotations...")
        build_label_csv(cfg['data']['raw_annotations'], csv_path)
    else:
        print("Label CSV found, skipping build.")

    # Step 2: Datasets
    train_vids = [f"video{str(i).zfill(2)}" for i in cfg['splits']['train_videos']]
    val_vids   = [f"video{str(i).zfill(2)}" for i in cfg['splits']['val_videos']]

    frame_step = cfg['data'].get('frame_step', 25)
    clip_stride = cfg['data'].get('clip_stride', 1)

    train_dataset = Cholec80TrainDataset(
        csv_path=csv_path,
        video_dir=cfg['data']['raw_videos'],
        video_ids=train_vids,
        T=cfg['model']['temporal_length'],
        stride=cfg['training']['frame_stride'],
        frame_size=cfg['training']['frame_size'],
        frame_step=frame_step,
        clip_stride=clip_stride
    )
    val_dataset = Cholec80TrainDataset(
        csv_path=csv_path,
        video_dir=cfg['data']['raw_videos'],
        video_ids=val_vids,
        T=cfg['model']['temporal_length'],
        stride=cfg['training']['frame_stride'],
        frame_size=cfg['training']['frame_size'],
        frame_step=frame_step,
        clip_stride=clip_stride
    )

    train_loader = DataLoader(train_dataset,
                              batch_size=int(cfg['training']['batch_size']),
                              shuffle=True,
                              num_workers=int(cfg['training']['num_workers']),
                              pin_memory=True)
    val_loader = DataLoader(val_dataset,
                            batch_size=int(cfg['training']['batch_size']),
                            shuffle=False,
                            num_workers=int(cfg['training']['num_workers']),
                            pin_memory=True)

    # Step 3: Model
    model = SwinTemporalTransformer(
        swin_variant=cfg['model']['swin_variant'],
        num_layers=int(cfg['model']['num_layers']),
        nhead=int(cfg['model']['nhead']),
        dim_feedforward=int(cfg['model']['dim_feedforward']),
        dropout=float(cfg['model']['dropout']),
        pretrained=cfg['model']['pretrained']
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=float(cfg['training']['learning_rate']),
                                  weight_decay=float(cfg['training']['weight_decay']))

    # OneCycleLR scheduler (stepped per batch)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * int(cfg['training']['epochs'])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(cfg['training']['learning_rate']),
        total_steps=total_steps,
        pct_start=0.1,          # 10% warmup
        anneal_strategy='cos'
    )

    scaler = torch.amp.GradScaler('cuda')

    # Step 4: Training loop
    writer = SummaryWriter(log_dir='logs')
    best_val_acc = 0.0
    patience = 5
    epochs_without_improvement = 0

    for epoch in range(1, int(cfg['training']['epochs']) + 1):
        train_loss = train_epoch(model, train_loader, criterion,
                                 optimizer, scheduler, device, epoch, scaler)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        print(f"Epoch {epoch:02d}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")

        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Acc/val', val_acc, epoch)

        # Checkpointing
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, filename='best_model.pth')
            print(f"  New best model saved (acc={val_acc:.4f})")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        save_checkpoint({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, filename='last_model.pth')

        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered after {epoch} epochs.")
            break

    writer.close()
    print("Training complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    args = parser.parse_args()
    main(args.config)