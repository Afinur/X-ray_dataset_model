import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import glob, json, csv, random, math
import cv2, numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import SegformerForSemanticSegmentation

cv2.setNumThreads(0)

# ======================= SETTINGS =======================
DATA = r"E:\neha_masking\dataset"
OUT = r"E:\neha_masking\runs3\finetune_aug"
INIT_FROM = r"E:\neha_masking\runs2\segformer_b2\best.pt"   # শুরু করবে এখান থেকে; None দিলে ImageNet থেকে নতুন ট্রেনিং
BACKBONE = "nvidia/mit-b2"
CROP = 512
BATCH = 4                    # OOM হলে 2
NUM_WORKERS = 0
EPOCHS = 12                  # (INIT_FROM = None হলে 25 করুন)
LR = 3e-5                    # (INIT_FROM = None হলে 6e-5)
HEALTHY_FRAC = 0.15
P_CLAHE = 0.5                # ট্রেনিং-এ CLAHE লাগানোর সম্ভাবনা
THR = 0.5
MIN_PIXELS = 200
NAMES = ["caries", "impacted", "perio"]
SEED = 42
MEAN, STD = 0.485, 0.229

POS_WEIGHT = [10.0, 1.0, 1.0]
CARIES_IMG_BOOST = 3.0
CARIES_CROP_PROB = 0.7

VAL_FOLDERS = ["test3", "test4"]      # নতুন-উৎসের val (ট্রেনিং-এ যাবে না)
TEST_FOLDERS = ["test1", "test2"]     # চূড়ান্ত test (বাছাইয়ে ব্যবহার হবে না)

PATIENCE = 5
MIN_DELTA = 0.001
SAVE_EVERY_EPOCH = True
KEEP_LAST_N = 3
RESUME = True
# ========================================================


def load_items():
    rows = list(csv.DictReader(open(os.path.join(DATA, "manifest.csv"))))

    def mk(r):
        n, s = r["name"], r["split"]
        return dict(name=n,
                    img=os.path.join(DATA, s, "images", n + ".jpg"),
                    msk=os.path.join(DATA, s, "masks", n + ".png"),
                    tag=r["tag"], bits=int(r["class_bits"]),
                    healthy=(r["tag"] == "healthy"))

    train, val, test = [], [], []
    for r in rows:
        it = mk(r)
        if r["split"] == "train":
            train.append(it)
        elif r["split"] == "val":
            (val if it["healthy"] else train).append(it)      # পুরোনো val এর disease ছবি train-এ
        else:                                                  # test split
            if it["healthy"]:
                test.append(it)
            elif r["tag"] in VAL_FOLDERS:
                val.append(it)
            elif r["tag"] in TEST_FOLDERS:
                test.append(it)
    return train, val, test


class OPG(Dataset):
    def __init__(self, items, train, clahe_on=False):
        self.items, self.train, self.clahe_on = items, train, clahe_on

    def __len__(self):
        return len(self.items)

    def augment(self, img, m):
        H, W = img.shape
        cy, cx = np.nonzero((m & 1) > 0)
        if len(cy) == 0 or random.random() > CARIES_CROP_PROB:
            cy, cx = np.nonzero(m)
        if len(cy) and random.random() < 0.8:
            k = random.randrange(len(cy))
            y0 = int(np.clip(cy[k] - random.randint(0, CROP - 1), 0, H - CROP))
            x0 = int(np.clip(cx[k] - random.randint(0, CROP - 1), 0, W - CROP))
        else:
            y0 = random.randint(0, H - CROP)
            x0 = random.randint(0, W - CROP)
        img = img[y0:y0 + CROP, x0:x0 + CROP]
        m = m[y0:y0 + CROP, x0:x0 + CROP]
        if random.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        x = img.astype(np.float32)
        x = np.clip(x * random.uniform(0.5, 1.5) + random.uniform(-50, 50), 0, 255)
        x = 255.0 * (x / 255.0) ** random.uniform(0.6, 1.6)
        if random.random() < 0.3:
            x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.5, 1.5))
        if random.random() < 0.3:
            x = x + np.random.normal(0, random.uniform(2, 8), x.shape)
        x = np.clip(x, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(x), np.ascontiguousarray(m)

    def __getitem__(self, i):
        it = self.items[i]
        img = cv2.imread(it["img"], 0)
        m = cv2.imread(it["msk"], 0)
        if self.train:
            if random.random() < P_CLAHE:
                img = cv2.createCLAHE(random.uniform(1.5, 4.0), (8, 8)).apply(img)
            img, m = self.augment(img, m)
        elif self.clahe_on:
            img = cv2.createCLAHE(2.0, (8, 8)).apply(img)
        x = (img.astype(np.float32) / 255.0 - MEAN) / STD
        x = np.repeat(x[None], 3, 0)
        y = np.stack([m & 1, (m >> 1) & 1, (m >> 2) & 1]).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def build():
    return SegformerForSemanticSegmentation.from_pretrained(
        BACKBONE, num_labels=3, ignore_mismatched_sizes=True)


def forward(model, x):
    lg = model(pixel_values=x).logits
    return F.interpolate(lg, size=x.shape[-2:], mode="bilinear", align_corners=False)


def loss_fn(lg, y):
    pos_w = torch.tensor(POS_WEIGHT, device=lg.device).view(1, 3, 1, 1)
    bce = F.binary_cross_entropy_with_logits(lg, y, pos_weight=pos_w)
    p = torch.sigmoid(lg)
    inter = (p * y).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + y.sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    present = y.sum((0, 2, 3)) > 0
    dice_loss = dice[present].mean() if present.any() else dice.new_zeros(())
    return bce + dice_loss


def dice_of(a):
    return 2 * a[:, 0] / (2 * a[:, 0] + a[:, 1] + a[:, 2] + 1e-6)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


@torch.no_grad()
def evaluate(model, items, dev, clahe_on):
    ds = OPG(items, False, clahe_on)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    model.eval()
    acc, h_n, h_fp = {}, 0, 0
    for i, (x, y) in enumerate(dl):
        it = items[i]
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
            lg = forward(model, x)
        pred = torch.sigmoid(lg.float()) > THR
        if it["healthy"]:
            h_n += 1
            h_fp += int((pred.sum((0, 2, 3)) > MIN_PIXELS).any().item())
        else:
            gt = y > 0.5
            a = acc.setdefault(it["tag"], np.zeros((3, 3)))
            a[:, 0] += (pred & gt).sum((0, 2, 3)).cpu().numpy()
            a[:, 1] += (pred & ~gt).sum((0, 2, 3)).cpu().numpy()
            a[:, 2] += (~pred & gt).sum((0, 2, 3)).cpu().numpy()
    tot = sum(acc.values()) if acc else np.zeros((3, 3))
    d = dice_of(tot)
    return {"per_folder": {t: dice_of(a).round(4).tolist() for t, a in sorted(acc.items())},
            "dice": d.round(4).tolist(), "mean_dice": float(d.mean()),
            "healthy_n": h_n, "healthy_fp": h_fp}


def cleanup_old(out_dir, keep):
    for f in sorted(glob.glob(os.path.join(out_dir, "epoch_*.pt")))[:-keep]:
        try:
            os.remove(f)
        except OSError:
            pass


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", dev)
    os.makedirs(OUT, exist_ok=True)

    train_items, val_items, test_items = load_items()
    print(f"train {len(train_items)} (healthy {sum(i['healthy'] for i in train_items)}) | "
          f"val {len(val_items)} | test {len(test_items)}")

    tr = OPG(train_items, True)
    h = np.array([i["healthy"] for i in train_items])
    car = np.array([(i["bits"] & 1) > 0 for i in train_items])
    print("train caries image:", int(car.sum()))
    wd = np.where(car, CARIES_IMG_BOOST, 1.0) * (~h)
    w = np.where(h, HEALTHY_FRAC / h.sum(), 0.0) + (1 - HEALTHY_FRAC) * wd / wd.sum()
    sampler = WeightedRandomSampler(w, num_samples=len(tr), replacement=True)
    dl = DataLoader(tr, batch_size=BATCH, sampler=sampler, num_workers=NUM_WORKERS,
                    drop_last=True, pin_memory=(dev == "cuda"),
                    persistent_workers=(NUM_WORKERS > 0))

    model = build()
    if INIT_FROM and os.path.exists(INIT_FROM):
        model.load_state_dict(torch.load(INIT_FROM, map_location="cpu", weights_only=True))
        print("Init weights:", INIT_FROM)
    model = model.to(dev)

    head_ids = {id(p) for p in model.decode_head.parameters()}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": LR},
                             {"params": list(model.decode_head.parameters()), "lr": LR * 10}],
                            weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[LR, LR * 10], total_steps=EPOCHS * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    start_ep, best, bad = 1, -1e9, 0
    last_path = os.path.join(OUT, "last.pt")
    best_path = os.path.join(OUT, "best.pt")
    log_path = os.path.join(OUT, "log.csv")

    if RESUME and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_ep, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        print(f"Resume: epoch {ck['epoch']} theke, best={best:.4f}, bad={bad}")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "loss", "score", "val_off", "val_on", "fp_off", "fp_on"])

    def sc(r):
        return r["mean_dice"] - 0.5 * r["healthy_fp"] / max(r["healthy_n"], 1)

    for ep in range(start_ep, EPOCHS + 1):
        model.train()
        run = 0.0
        for step, (x, y) in enumerate(dl, 1):
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
                lg = forward(model, x)
            loss = loss_fn(lg.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
            if step % 100 == 0:
                print(f"   ep {ep:02d} step {step}/{len(dl)} | loss {run / step:.4f}", flush=True)

        r_off = evaluate(model, val_items, dev, False)
        r_on = evaluate(model, val_items, dev, True)
        score = (sc(r_off) + sc(r_on)) / 2
        print(f"ep {ep:02d} | loss {run / len(dl):.4f} | score {score:.4f}")
        print(f"   VAL (test3+test4) CLAHE off: {r_off['dice']} | FP {r_off['healthy_fp']}/{r_off['healthy_n']}")
        print(f"   VAL (test3+test4) CLAHE on : {r_on['dice']} | FP {r_on['healthy_fp']}/{r_on['healthy_n']}")
        print(f"   per folder off: {r_off['per_folder']}", flush=True)

        if score > best + MIN_DELTA:
            best, bad = score, 0
            torch.save(model.state_dict(), best_path)
            print("   -> best saved")
        else:
            bad += 1
            print(f"   -> improve hoy nai ({bad}/{PATIENCE})")

        if SAVE_EVERY_EPOCH:
            torch.save(model.state_dict(), os.path.join(OUT, f"epoch_{ep:03d}.pt"))
            cleanup_old(OUT, KEEP_LAST_N)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": ep, "best": best, "bad": bad}, last_path)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, round(run / len(dl), 4), round(score, 4),
                                    r_off["dice"], r_on["dice"], r_off["healthy_fp"], r_on["healthy_fp"]])
        if bad >= PATIENCE:
            print("Early stopping.")
            break   

    # ---------- চূড়ান্ত test: test1 + test2 + healthy test ----------
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=dev, weights_only=True))
    res = {}
    for name, on in (("clahe_off", False), ("clahe_on", True)):
        r = evaluate(model, test_items, dev, on)
        lo, hi = wilson(r["healthy_fp"], r["healthy_n"])
        r["healthy_fp_95ci"] = [round(lo, 4), round(hi, 4)]
        res[name] = r
    print("\nFINAL TEST (test1 + test2 + healthy)")
    print(json.dumps(res, indent=2))
    with open(os.path.join(OUT, "test_result.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()