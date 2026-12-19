
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import glob, json, csv, random
import cv2, numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import SegformerForSemanticSegmentation

cv2.setNumThreads(0)

# ---------------- Settings ----------------
DATA = r"E:\neha_masking\dataset"
OUT = r"E:\neha_masking\runs2\segformer_b0"

BACKBONE = "nvidia/mit-b0"

CROP = 512
BATCH = 4
NUM_WORKERS = 0
EPOCHS = 40
LR = 6e-5
HEALTHY_FRAC = 0.15
USE_CLAHE = True
THR = 0.5
MIN_PIXELS = 200
NAMES = ["caries", "impacted", "perio"]
SEED = 42
MEAN, STD = 0.485, 0.229

# ---- Caries imbalance fix ----
POS_WEIGHT = [10.0, 1.0, 1.0]
CARIES_IMG_BOOST = 3.0
CARIES_CROP_PROB = 0.7

# ---- Early stopping / checkpoint ----
PATIENCE = 8
MIN_DELTA = 0.001
SAVE_EVERY_EPOCH = True
KEEP_LAST_N = 5
RESUME = True

# ------------------------------------------


class OPG(Dataset):

    def __init__(self, split, train):
        self.train = train

        d = os.path.join(DATA, split)

        self.imgs = sorted(
            glob.glob(os.path.join(d, "images", "*.jpg"))
        )

        self.msks = [
            os.path.join(
                d, "masks",
                os.path.splitext(os.path.basename(p))[0] + ".png"
            )
            for p in self.imgs
        ]

        self.healthy = [
            os.path.basename(p).startswith("healthy_")
            for p in self.imgs
        ]

        self.clahe = None

    def __len__(self):
        return len(self.imgs)

    def augment(self, img, m):

        H, W = img.shape

        cy, cx = np.nonzero((m & 1) > 0)

        if len(cy) == 0 or random.random() > CARIES_CROP_PROB:
            cy, cx = np.nonzero(m)

        if len(cy) and random.random() < 0.8:

            k = random.randrange(len(cy))

            y0 = int(np.clip(
                cy[k] - random.randint(0, CROP - 1),
                0, H - CROP
            ))

            x0 = int(np.clip(
                cx[k] - random.randint(0, CROP - 1),
                0, W - CROP
            ))

        else:

            y0 = random.randint(0, H - CROP)
            x0 = random.randint(0, W - CROP)

        img = img[y0:y0 + CROP, x0:x0 + CROP]
        m = m[y0:y0 + CROP, x0:x0 + CROP]

        if random.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]

        a, b = random.uniform(0.7, 1.3), random.uniform(-30, 30)

        img = np.clip(
            img.astype(np.float32) * a + b,
            0, 255
        )

        img = 255.0 * (
            (img / 255.0) ** random.uniform(0.7, 1.4)
        )

        return (
            np.ascontiguousarray(img.astype(np.uint8)),
            np.ascontiguousarray(m)
        )

    def __getitem__(self, i):

        img = cv2.imread(self.imgs[i], 0)
        m = cv2.imread(self.msks[i], 0)

        if img is None:
            raise FileNotFoundError(self.imgs[i])

        if m is None:
            raise FileNotFoundError(self.msks[i])

        if USE_CLAHE:

            if self.clahe is None:
                self.clahe = cv2.createCLAHE(2.0, (8, 8))

            img = self.clahe.apply(img)

        if self.train:
            img, m = self.augment(img, m)

        x = (img.astype(np.float32) / 255.0 - MEAN) / STD

        x = np.repeat(x[None], 3, 0)

        y = np.stack([
            m & 1,
            (m >> 1) & 1,
            (m >> 2) & 1
        ]).astype(np.float32)

        return torch.from_numpy(x), torch.from_numpy(y)


def build():

    return SegformerForSemanticSegmentation.from_pretrained(
        BACKBONE,
        num_labels=3,
        ignore_mismatched_sizes=True
    )


def forward(model, x):

    lg = model(pixel_values=x).logits

    return F.interpolate(
        lg,
        size=x.shape[-2:],
        mode="bilinear",
        align_corners=False
    )


def loss_fn(lg, y):

    pos_w = torch.tensor(
        POS_WEIGHT,
        device=lg.device
    ).view(1, 3, 1, 1)

    bce = F.binary_cross_entropy_with_logits(
        lg, y, pos_weight=pos_w
    )

    p = torch.sigmoid(lg)

    inter = (p * y).sum((0, 2, 3))

    den = p.sum((0, 2, 3)) + y.sum((0, 2, 3))

    dice = 1 - (2 * inter + 1) / (den + 1)

    present = y.sum((0, 2, 3)) > 0

    dice_loss = (
        dice[present].mean()
        if present.any()
        else dice.new_zeros(())
    )

    return bce + dice_loss


@torch.no_grad()
def evaluate(model, split, dev):

    ds = OPG(split, train=False)

    dl = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    model.eval()

    tp, fp, fn = np.zeros(3), np.zeros(3), np.zeros(3)

    h_n, h_fp_img, h_fp_cls = 0, 0, np.zeros(3)

    for i, (x, y) in enumerate(dl):

        x, y = x.to(dev), y.to(dev)

        with torch.autocast(
            device_type="cuda",
            enabled=(dev == "cuda")
        ):
            lg = forward(model, x)

        pred = torch.sigmoid(lg.float()) > THR

        if ds.healthy[i]:

            h_n += 1

            n = pred.sum((0, 2, 3)).cpu().numpy()

            h_fp_cls += (n > MIN_PIXELS)

            h_fp_img += int((n > MIN_PIXELS).any())

        else:

            gt = y > 0.5

            tp += (pred & gt).sum((0, 2, 3)).cpu().numpy()

            fp += (pred & ~gt).sum((0, 2, 3)).cpu().numpy()

            fn += (~pred & gt).sum((0, 2, 3)).cpu().numpy()

    eps = 1e-6

    dice = 2 * tp / (2 * tp + fp + fn + eps)

    iou = tp / (tp + fp + fn + eps)

    return {
        "dice": dict(zip(NAMES, dice.round(4).tolist())),
        "iou": dict(zip(NAMES, iou.round(4).tolist())),
        "mean_dice": float(dice.mean()),
        "healthy_n": h_n,
        "healthy_fp_img": h_fp_img,
        "healthy_fp_img_rate": h_fp_img / max(h_n, 1),
        "healthy_fp_per_class": dict(
            zip(NAMES, h_fp_cls.astype(int).tolist())
        ),
    }


def cleanup_old(out_dir, keep):

    files = sorted(
        glob.glob(os.path.join(out_dir, "epoch_*.pt"))
    )

    for f in files[:-keep]:

        try:
            os.remove(f)
        except OSError:
            pass


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", dev)
    print("Backbone:", BACKBONE)

    os.makedirs(OUT, exist_ok=True)

    tr = OPG("train", True)

    print(
        "Train image:", len(tr),
        "| healthy:", sum(tr.healthy)
    )

    # ---------- sampler ----------
    h = np.array(tr.healthy)

    bits = {}

    with open(os.path.join(DATA, "manifest.csv")) as f:

        for row in csv.DictReader(f):
            bits[row["name"]] = int(row["class_bits"])

    names = [
        os.path.splitext(os.path.basename(p))[0]
        for p in tr.imgs
    ]

    car = np.array([
        (bits.get(n, 0) & 1) > 0
        for n in names
    ])

    print("Train caries image:", int(car.sum()))

    wd = np.where(car, CARIES_IMG_BOOST, 1.0) * (~h)

    w = (
        np.where(h, HEALTHY_FRAC / h.sum(), 0.0)
        + (1 - HEALTHY_FRAC) * wd / wd.sum()
    )

    sampler = WeightedRandomSampler(
        w,
        num_samples=len(tr),
        replacement=True
    )

    dl = DataLoader(
        tr,
        batch_size=BATCH,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        drop_last=True,
        pin_memory=(dev == "cuda"),
        persistent_workers=(NUM_WORKERS > 0)
    )

    # ---------- model ----------
    model = build().to(dev)

    head = list(model.decode_head.parameters())

    head_ids = {id(p) for p in head}

    body = [
        p for p in model.parameters()
        if id(p) not in head_ids
    ]

    opt = torch.optim.AdamW(
        [
            {"params": body, "lr": LR},
            {"params": head, "lr": LR * 10}
        ],
        weight_decay=0.01
    )

    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[LR, LR * 10],
        total_steps=EPOCHS * len(dl),
        pct_start=0.05
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(dev == "cuda")
    )

    start_ep, best, bad = 1, -1e9, 0

    last_path = os.path.join(OUT, "last.pt")
    best_path = os.path.join(OUT, "best.pt")
    log_path = os.path.join(OUT, "log.csv")

    # ---------- resume ----------
    if RESUME and os.path.exists(last_path):

        ck = torch.load(
            last_path,
            map_location=dev,
            weights_only=False
        )

        model.load_state_dict(ck["model"])

        opt.load_state_dict(ck["opt"])

        sched.load_state_dict(ck["sched"])

        scaler.load_state_dict(ck["scaler"])

        start_ep = ck["epoch"] + 1

        best, bad = ck["best"], ck["bad"]

        print(
            f"Resume: epoch {ck['epoch']} theke, "
            f"best={best:.4f}, bad={bad}"
        )

        if start_ep > EPOCHS:
            print("Training age-i shesh. Shorashori test e jachchi.")

    if not os.path.exists(log_path):

        with open(log_path, "w", newline="") as f:

            csv.writer(f).writerow([
                "epoch", "loss", "mean_dice",
                "caries", "impacted", "perio",
                "healthy_fp", "healthy_n", "score"
            ])

    # ---------- training loop ----------
    for ep in range(start_ep, EPOCHS + 1):

        model.train()

        run = 0.0

        for step, (x, y) in enumerate(dl, 1):

            x, y = x.to(dev), y.to(dev)

            with torch.autocast(
                device_type="cuda",
                enabled=(dev == "cuda")
            ):
                lg = forward(model, x)

            loss = loss_fn(lg.float(), y)

            opt.zero_grad(set_to_none=True)

            scaler.scale(loss).backward()

            scaler.step(opt)

            scaler.update()

            sched.step()

            run += loss.item()

            if step % 100 == 0:

                print(
                    f"   ep {ep:02d} "
                    f"step {step}/{len(dl)} "
                    f"| loss {run / step:.4f}",
                    flush=True
                )

        r = evaluate(model, "val", dev)

        score = (
            r["mean_dice"]
            - 0.5 * r["healthy_fp_img_rate"]
        )

        print(
            f"ep {ep:02d} | loss {run / len(dl):.4f} "
            f"| val dice {r['dice']} "
            f"| healthy FP {r['healthy_fp_img']}/{r['healthy_n']} "
            f"| score {score:.4f}"
        )

        improved = score > best + MIN_DELTA

        if improved:

            best, bad = score, 0

            torch.save(model.state_dict(), best_path)

            print("   -> best saved")

        else:

            bad += 1

            print(f"   -> improve hoy nai ({bad}/{PATIENCE})")

        if SAVE_EVERY_EPOCH:

            torch.save(
                model.state_dict(),
                os.path.join(OUT, f"epoch_{ep:03d}.pt")
            )

            cleanup_old(OUT, KEEP_LAST_N)

        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": ep,
                "best": best,
                "bad": bad
            },
            last_path
        )

        with open(log_path, "a", newline="") as f:

            csv.writer(f).writerow([
                ep,
                round(run / len(dl), 4),
                round(r["mean_dice"], 4),
                r["dice"]["caries"],
                r["dice"]["impacted"],
                r["dice"]["perio"],
                r["healthy_fp_img"],
                r["healthy_n"],
                round(score, 4)
            ])

        if bad >= PATIENCE:

            print(
                f"Early stopping: {PATIENCE} epoch "
                f"improve hoy nai. Best score = {best:.4f}"
            )

            break

    # ---------- final test ----------
    if os.path.exists(best_path):

        model.load_state_dict(
            torch.load(
                best_path,
                map_location=dev,
                weights_only=True
            )
        )

    r = evaluate(model, "test", dev)

    print("\nTEST RESULT")

    print(json.dumps(r, indent=2))

    with open(
        os.path.join(OUT, "test_result.json"), "w"
    ) as f:

        json.dump(r, f, indent=2)


if __name__ == "__main__":
    main()
