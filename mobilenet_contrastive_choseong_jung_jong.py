import argparse, os, glob, random, io
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")

def decompose_hangul(label):
    code = ord(label)
    SBase, LBase, VBase, TBase = 0xAC00, 0x1100, 0x1161, 0x11A7
    LCount, VCount, TCount = 19, 21, 28
    SIndex = code - SBase
    if not (0 <= SIndex < LCount * VCount * TCount):
        return None
    L = SIndex // (VCount * TCount)
    V = (SIndex % (VCount * TCount)) // TCount
    T = SIndex % TCount
    choseong = CHO[L]
    jungseong = JUNG[V]
    jongseong = JONG[T]
    return choseong, jungseong, jongseong

def collect_labels_from_hgu1(paths: List[str]) -> List[str]:
    seen: set[str] = set()
    for fp in paths:
        with open(fp, "rb") as f:
            if f.read(8) != b"HGU1    ":
                continue
            while True:
                header = f.read(6)
                if len(header) < 6:
                    break
                code_bytes, w, h = header[:2], header[2], header[3]
                f.seek(w * h, io.SEEK_CUR)
                try:
                    label = code_bytes.decode("euc-kr")
                    seen.add(label)
                except UnicodeDecodeError:
                    print(f"Cannot decode {code_bytes} in file {fp}")
                    continue
    return sorted(seen)

# マルチタスク用データセット
class HGU1DatasetMulti(Dataset):
    def __init__(self, paths: List[str], cho2idx, jung2idx, jong2idx, label2idx, tf=None):
        self.samples = []
        self.tf = tf or transforms.ToTensor()
        for p in paths:
            with open(p, "rb") as f:
                if f.read(8) != b"HGU1    ":
                    raise ValueError(f"{p} is not HGU1")
                while True:
                    header = f.read(6)
                    if len(header) < 6:
                        break
                    code_bytes, w, h = header[:2], header[2], header[3]
                    img_bytes = f.read(w * h)
                    if len(img_bytes) != w * h:
                        break
                    try:
                        label = code_bytes.decode("euc-kr")
                    except UnicodeDecodeError:
                        # Optionally print or log, or just skip
                        print(f"Cannot decode {code_bytes} in file {p}")
                        continue
                    hangul = decompose_hangul(label)
                    if not hangul or label not in label2idx:
                        continue
                    c, j, t = hangul
                    img = np.frombuffer(img_bytes, np.uint8).reshape(h, w)
                    img = Image.fromarray(img).resize((64, 64))
                    self.samples.append((
                        np.asarray(img),
                        (cho2idx[c], jung2idx[j], jong2idx[t]),
                        label2idx[label]
                    ))
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_np, (c, j, t), label_full = self.samples[idx]
        img = Image.fromarray(img_np)
        return self.tf(img), torch.tensor([c, j, t], dtype=torch.long), label_full

class MobileNetMultiHead(nn.Module):
    def __init__(self, num_cho, num_jung, num_jong, emb_dim=128,
                 weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1):
        super().__init__()
        base = models.mobilenet_v3_small(weights=weights)
        from hangul_verifier.model import grayscale_conv
        base.features[0][0] = grayscale_conv(base.features[0][0])
        self.features = base.features
        self.avgpool = base.avgpool
        in_feats = base.classifier[0].in_features  # 576
        self.embedding = nn.Linear(in_feats, emb_dim, bias=False)
        self.cho_head = nn.Sequential(
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(emb_dim, num_cho)
        )
        self.jung_head = nn.Sequential(
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(emb_dim, num_jung)
        )
        self.jong_head = nn.Sequential(
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(emb_dim, num_jong)
        )
        nn.init.kaiming_normal_(self.embedding.weight, nonlinearity="linear")
        for head in [self.cho_head, self.jung_head, self.jong_head]:
            for m in head:
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="linear")

    def forward(self, x, return_emb=False):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        emb = self.embedding(x)
        cho_logits = self.cho_head(emb)
        jung_logits = self.jung_head(emb)
        jong_logits = self.jong_head(emb)
        if return_emb:
            return (cho_logits, jung_logits, jong_logits), emb
        else:
            return cho_logits, jung_logits, jong_logits

class BatchHardTripletLoss(nn.Module):
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin

    def forward(self, emb, labels):
        dist = torch.cdist(emb, emb, p=2)
        N = labels.size(0)
        device = emb.device
        label_eq = labels[:, None] == labels[None, :]
        eye = torch.eye(N, dtype=torch.bool, device=device)
        pos_mask = label_eq & ~eye
        neg_mask = ~label_eq
        valid = pos_mask.any(1) & neg_mask.any(1)
        if not valid.any():
            return emb.sum() * 0.0
        hardest_pos = (dist * pos_mask.float()).masked_fill(~pos_mask, -1).max(1).values
        hardest_neg = dist.masked_fill(~neg_mask, 1e12).min(1).values
        loss = torch.clamp(hardest_pos - hardest_neg + self.margin, min=0.0)
        return loss[valid].mean()

def train_one_epoch(model, loader, optim, ce_loss_fn, device,
                    triplet_loss_fn=None, t_weight=0.0):
    model.train()
    ce_tot = tri_tot = 0.0
    for x, y, y_full in loader:
        x, y, y_full = x.to(device), y.to(device), y_full.to(device)
        optim.zero_grad()
        (cho_logits, jung_logits, jong_logits), emb = model(x, return_emb=True)
        loss_cho = ce_loss_fn(cho_logits, y[:, 0])
        loss_jung = ce_loss_fn(jung_logits, y[:, 1])
        loss_jong = ce_loss_fn(jong_logits, y[:, 2])
        loss_ce = loss_cho + loss_jung + loss_jong
        loss_tri = triplet_loss_fn(emb, y_full) if triplet_loss_fn else 0.0
        loss = (1 - t_weight) * loss_ce + t_weight * loss_tri
        loss.backward()
        optim.step()
        ce_tot += loss_ce.item() * y.size(0)
        tri_tot += loss_tri.item() * y.size(0) if t_weight > 0 else 0.0
    n = len(loader.dataset)
    return ce_tot / n, tri_tot / n if tri_tot else 0.0

def eval_epoch(model, loader, device):
    model.eval()
    cho_correct = jung_correct = jong_correct = tot = 0
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            cho_pred, jung_pred, jong_pred = model(x)
            cho_pred = cho_pred.argmax(1)
            jung_pred = jung_pred.argmax(1)
            jong_pred = jong_pred.argmax(1)
            cho_correct += (cho_pred == y[:, 0]).sum().item()
            jung_correct += (jung_pred == y[:, 1]).sum().item()
            jong_correct += (jong_pred == y[:, 2]).sum().item()
            tot += y.size(0)
    return (
        cho_correct / tot,
        jung_correct / tot,
        jong_correct / tot,
        (cho_correct + jung_correct + jong_correct) / (tot * 3)
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", nargs="+", default=["./SERI_Train", "./missing_hangul/train"])
    ap.add_argument("--val_dir", nargs="+", default=["./SERI_Test", "./missing_hangul/test"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--emb_dim", type=int, default=128)
    ap.add_argument("--t_weight", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--freeze_epochs", type=int, default=2)
    ap.add_argument("--out", default="mobilenet_multitask_best.pt")
    args = ap.parse_args()

    train_files = []
    for d in args.train_dir:
        train_files.extend(glob.glob(os.path.join(d, "*.hgu1")))
    val_files = []
    for d in args.val_dir:
        val_files.extend(glob.glob(os.path.join(d, "*.hgu1")))

    # ラベルマップ
    all_labels = collect_labels_from_hgu1(train_files + val_files)
    choseongs, jungseongs, jongseongs = set(), set(), set()
    for l in all_labels:
        hangul = decompose_hangul(l)
        if hangul:
            c, j, t = hangul
            choseongs.add(c)
            jungseongs.add(j)
            jongseongs.add(t)
    choseongs = sorted(list(choseongs))
    jungseongs = sorted(list(jungseongs))
    jongseongs = sorted(list(jongseongs))
    cho2idx = {c: i for i, c in enumerate(choseongs)}
    jung2idx = {j: i for i, j in enumerate(jungseongs)}
    jong2idx = {t: i for i, t in enumerate(jongseongs)}
    label2idx = {lbl: i for i, lbl in enumerate(all_labels)}

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    dl_train = DataLoader(
        HGU1DatasetMulti(train_files, cho2idx, jung2idx, jong2idx, label2idx, tf),
        batch_size=args.batch, shuffle=True, num_workers=4
    )
    dl_val = DataLoader(
        HGU1DatasetMulti(val_files, cho2idx, jung2idx, jong2idx, label2idx, tf),
        batch_size=args.batch, shuffle=False, num_workers=4
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MobileNetMultiHead(len(cho2idx), len(jung2idx), len(jong2idx), args.emb_dim).to(device)

    if args.freeze_epochs > 0:
        for p in model.features.parameters():
            p.requires_grad = False

    ce_loss_fn = nn.CrossEntropyLoss()
    triplet_loss_fn = BatchHardTripletLoss(args.margin)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs)

    best = 0.0
    for ep in range(1, args.epochs + 1):
        if ep == args.freeze_epochs + 1:
            for p in model.features.parameters():
                p.requires_grad = True
        ce_loss, tri_loss = train_one_epoch(
            model, dl_train, optim, ce_loss_fn, device,
            triplet_loss_fn, args.t_weight
        )
        cho_acc, jung_acc, jong_acc, mean_acc = eval_epoch(model, dl_val, device)
        sched.step()

        print(f"Epoch {ep}/{args.epochs}  CE {ce_loss:.4f}  TRI {tri_loss:.4f}  "
              f"val cho {cho_acc:.4%}  jung {jung_acc:.4%}  jong {jong_acc:.4%}  mean {mean_acc:.4%}  lr {sched.get_last_lr()[0]:.1e}")
        if mean_acc > best:
            best = mean_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "choseongs": choseongs,
                "jungseongs": jungseongs,
                "jongseongs": jongseongs,
                "labels": all_labels
            }, args.out)
            print(f"  ✔ saved {args.out} @ {best:.4%}")

if __name__ == "__main__":
    main()
