"""Head ROI 이중분류 모델 학습 스크립트
   - 데이터셋 폴더 구조:
       data/
         train/
           helmet_correct/    *.jpg
           helmet_incorrect/  *.jpg
           no_helmet/         *.jpg
         val/
           ...
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np

from models.head_classifier import HeadDualClassifier
from utils.logger import get_logger


CLASS_TO_LABEL = {
    "no_helmet":        (0, 0),   # (presence, correctness)
    "helmet_incorrect": (1, 0),
    "helmet_correct":   (1, 1),
}


class HeadDataset(Dataset):
    def __init__(self, root: str, train: bool = True):
        self.samples = []
        for cls_name, (pres, corr) in CLASS_TO_LABEL.items():
            d = os.path.join(root, cls_name)
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(d, f), pres, corr))
        if train:
            self.tf = A.Compose([
                A.Resize(112, 112),
                A.RandomCrop(96, 96),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(0.2, 0.2, 0.2, 0.1, p=0.5),
                A.GaussNoise(p=0.3),
                A.MotionBlur(p=0.2),
                A.RandomBrightnessContrast(0.3, 0.3, p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            self.tf = A.Compose([
                A.Resize(96, 96),
                A.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, pres, corr = self.samples[idx]
        img = np.array(Image.open(path).convert("RGB"))
        x = self.tf(image=img)["image"]
        return x, torch.tensor(pres), torch.tensor(corr)


def train(data_root: str = "data", epochs: int = 30, batch: int = 64, lr: float = 3e-4):
    logger = get_logger("Trainer")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds = HeadDataset(os.path.join(data_root, "train"), train=True)
    val_ds = HeadDataset(os.path.join(data_root, "val"), train=False)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=4)

    model = HeadDualClassifier(pretrained=True).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    ce = nn.CrossEntropyLoss()

    best_acc = 0.0
    os.makedirs("weights", exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for x, yp, yc in train_loader:
            x, yp, yc = x.to(device), yp.to(device), yc.to(device)
            out = model(x)
            loss = ce(out["presence"], yp) + ce(out["correctness"], yc)
            optim.zero_grad()
            loss.backward()
            optim.step()
            tot += loss.item()
        sched.step()

        # 검증 (이중 정확도)
        model.eval()
        correct_p = correct_c = n = 0
        with torch.no_grad():
            for x, yp, yc in val_loader:
                x, yp, yc = x.to(device), yp.to(device), yc.to(device)
                out = model(x)
                correct_p += (out["presence"].argmax(1) == yp).sum().item()
                correct_c += (out["correctness"].argmax(1) == yc).sum().item()
                n += x.size(0)
        acc_p = correct_p / max(1, n)
        acc_c = correct_c / max(1, n)
        avg = (acc_p + acc_c) / 2
        logger.info(f"epoch {ep}/{epochs} loss={tot/len(train_loader):.4f} "
                    f"acc_presence={acc_p:.4f} acc_correct={acc_c:.4f}")

        if avg > best_acc:
            best_acc = avg
            torch.save(model.state_dict(), "weights/head_roi_dual.pt")
            logger.info(f"  ↳ best updated (avg_acc={avg:.4f}) - saved")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args()
    train(a.data, a.epochs, a.batch, a.lr)
