"""
DINOv2 Fine-tuning with High-Res Upscaling (224x224)
Symbols ko Lanczos interpolation ke zariye 224x224 tak upscale kar ke train karein.
"""
import os, glob, json, cv2, re
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import random

# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
AUG_FOLDER    = 'augmented_db'
SAVE_PATH     = 'dinov_10_finetuned.pth'
LOG_PATH      = 'finetune_log.json'

EPOCHS        = 50
BATCH_SIZE    = 16      # Reduced from 32 because 224x224 images take more memory
LR            = 2e-5
WARMUP_EPOCHS = 3
TEMP          = 0.12    
UNFREEZE_LAST = 4       
TARGET_SIZE   = 224     # NEW: Upscale target size

# ══════════════════════════════════════════════════════════

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 DINOv2 Fine-tuning (High-Res Mode)")
print(f"   Device  : {device}")
print(f"   Epochs  : {EPOCHS}")
print(f"   LR      : {LR}")
print(f"   Target  : {TARGET_SIZE}x{TARGET_SIZE} (Upscaled)\n")

# ══════════════════════════════════════════════════════════
#  DATASET WITH UPSCALING
# ══════════════════════════════════════════════════════════
class SymbolDataset(Dataset):
    """
    Loads images and upscales them to TARGET_SIZE using LANCZOS4
    (High-quality upscaling for symbols/lines).
    """
    def __init__(self, aug_folder):
        self.samples   = []
        self.cls_to_idx = {}
        self.idx_to_cls = {}

        idx_path = os.path.join(aug_folder, '_aug_index.json')
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                aug_index = json.load(f)
            classes = sorted(aug_index.keys())
            for ci, cls in enumerate(classes):
                self.cls_to_idx[cls] = ci
                self.idx_to_cls[ci]  = cls
                for fname in aug_index[cls]:
                    p = os.path.join(aug_folder, fname)
                    if os.path.exists(p):
                        self.samples.append((p, ci))
        else:
            all_imgs = (glob.glob(os.path.join(aug_folder,'*.jpg')) +
                       glob.glob(os.path.join(aug_folder,'*.png')))
            SPLIT_RE = re.compile(
                r'_(original|rot\d+|tilt|flip|thick|thin|blur|sc\d+|sh|sn|noise).*$',
                re.IGNORECASE)
            class_files = {}
            for p in sorted(all_imgs):
                stem = os.path.splitext(os.path.basename(p))[0]
                cls  = SPLIT_RE.sub('', stem).strip('_')
                class_files.setdefault(cls, []).append(p)
            for ci, cls in enumerate(sorted(class_files.keys())):
                self.cls_to_idx[cls] = ci
                self.idx_to_cls[ci]  = cls
                for p in class_files[cls]:
                    self.samples.append((p, ci))

        print(f"✅ Dataset: {len(self.samples)} images, "
              f"{len(self.cls_to_idx)} classes")

        # NOTE: Removed Resize here because we do it manually in __getitem__
        self.transform = transforms.Compose([
            # transforms.Resize(...) # REMOVED
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],
                                  [0.229,0.224,0.225]),
        ])

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            # Create blank if image fails
            img = np.ones((224,224,3), np.uint8)*255
        
        # ══════════════════════════════════════════════
        #  AI-STYLE UPSCALING BLOCK
        # ══════════════════════════════════════════════
        # INTER_LANCZOS4 is best for sharp lines/symbols
        # It acts like a "smart" upscaler without the speed cost
        img_upscaled = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), 
                                 interpolation=cv2.INTER_LANCZOS4)
        
        pil = Image.fromarray(cv2.cvtColor(img_upscaled, cv2.COLOR_BGR2RGB))
        # ══════════════════════════════════════════════

        return self.transform(pil.convert('RGB')), label


# ══════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════
class DINOv2WithHead(nn.Module):
    def __init__(self, model_name='dinov2_vits14', unfreeze_last=4):
        super().__init__()
        print(f"⏳ Loading {model_name}...")
        try:
            self.backbone = torch.hub.load(
                'facebookresearch/dinov2', model_name, verbose=False)
            print(f"✅ Loaded from hub")
        except Exception as e:
            import timm
            self.backbone = timm.create_model(
                'vit_small_patch14_dinov2.lvd142m', pretrained=True)
            print(f"✅ Loaded from timm")

        for p in self.backbone.parameters():
            p.requires_grad = False

        try:
            blocks = self.backbone.blocks
            total  = len(blocks)
            for block in blocks[total - unfreeze_last:]:
                for p in block.parameters():
                    p.requires_grad = True
            print(f"✅ Unfroze last {unfreeze_last}/{total} blocks")
        except AttributeError:
            try:
                blocks = list(self.backbone.children())
                for block in blocks[-unfreeze_last:]:
                    for p in block.parameters():
                        p.requires_grad = True
            except: pass

        try:
            for p in self.backbone.norm.parameters():
                p.requires_grad = True
        except: pass

        self.proj = nn.Sequential(
            nn.Linear(384, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_p   = sum(p.numel() for p in self.parameters())
        print(f"✅ Trainable params: {trainable:,} / {total_p:,} "
              f"({trainable/total_p*100:.1f}%)")

    def forward(self, x):
        try:
            feat = self.backbone(x)
            if isinstance(feat, dict):
                feat = feat.get('x_norm_clstoken', list(feat.values())[0])
        except Exception:
            feat = self.backbone.forward_features(x)
            if isinstance(feat, dict):
                feat = feat.get('x_norm_clstoken',
                       feat.get('cls_token', list(feat.values())[0]))
            if len(feat.shape) == 3:
                feat = feat[:, 0, :]
        emb = self.proj(feat)
        return F.normalize(emb, dim=-1)


# ══════════════════════════════════════════════════════════
#  LOSS
# ══════════════════════════════════════════════════════════
class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temp = temperature
    def forward(self, features, labels):
        N    = features.shape[0]
        sim  = torch.matmul(features, features.T) / self.temp
        labels  = labels.view(-1, 1)
        pos_mask = (labels == labels.T).float()
        self_mask = torch.eye(N, device=features.device)
        pos_mask  = pos_mask - self_mask
        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim        = sim - sim_max.detach()
        exp_sim    = torch.exp(sim)
        denom = (exp_sim * (1 - self_mask)).sum(dim=1, keepdim=True)
        log_prob   = sim - torch.log(denom + 1e-8)
        n_positives = pos_mask.sum(dim=1)
        valid       = n_positives > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, requires_grad=True, device=features.device)
        loss = -(pos_mask * log_prob).sum(dim=1)
        loss = loss[valid] / n_positives[valid]
        return loss.mean()


# ══════════════════════════════════════════════════════════
#  TRAINING LOOP
# ══════════════════════════════════════════════════════════
def train():
    # Pass TARGET_SIZE implicitly via class usage or hardcoded in class
    dataset = SymbolDataset(AUG_FOLDER)
    if len(dataset) == 0:
        print("❌ No images found in", AUG_FOLDER)
        return

    loader  = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=True if len(dataset) >= BATCH_SIZE else False,
        pin_memory=True if device.type=='cuda' else False,
    )

    n_classes = len(dataset.cls_to_idx)
    print(f"\n📊 Training setup:")
    print(f"   Samples/epoch : {len(dataset)}")
    print(f"   Batches/epoch : {len(loader)}")
    print(f"   Classes       : {n_classes}")
    print(f"   Input Size    : {TARGET_SIZE}x{TARGET_SIZE} (Upscaled)\n")

    model    = DINOv2WithHead(unfreeze_last=UNFREEZE_LAST).to(device)
    criterion = SupConLoss(temperature=TEMP)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)

    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return epoch / max(WARMUP_EPOCHS, 1)
        progress = (epoch - WARMUP_EPOCHS) / max(EPOCHS - WARMUP_EPOCHS, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_loss = float('inf')
    log       = []

    print("🏋️  Training started...\n")
    print(f"{'Epoch':>6} {'Loss':>8} {'LR':>10}  {'Status'}")
    print("-"*45)

    for epoch in range(1, EPOCHS+1):
        model.train()
        epoch_losses = []

        for imgs, labels in loader:
            imgs   = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            embs = model(imgs)
            loss = criterion(embs, labels)

            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()

            epoch_losses.append(loss.item())

        scheduler.step()
        avg_loss = np.mean(epoch_losses)
        cur_lr   = optimizer.param_groups[0]['lr']

        status = ''
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss': best_loss,
                'cls_to_idx': dataset.cls_to_idx,
                'idx_to_cls': dataset.idx_to_cls,
            }, SAVE_PATH)
            status = '💾 SAVED (best)'

        log.append({'epoch':epoch, 'loss':round(avg_loss,4), 'lr':cur_lr})
        print(f"  {epoch:>4}  {avg_loss:>8.4f}  {cur_lr:>10.2e}  {status}")

        if avg_loss < 0.01:
            print(f"\n🎯 Converged at epoch {epoch}!")
            break

    with open(LOG_PATH,'w') as f:
        json.dump(log, f, indent=2)

    print(f"\n{'='*50}")
    print(f"🎉 FINE-TUNING COMPLETE!")
    print(f"   Best loss : {best_loss:.4f}")
    print(f"   Saved     : {SAVE_PATH}")

if __name__ == '__main__':
    train()