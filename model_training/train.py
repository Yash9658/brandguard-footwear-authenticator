"""Train and evaluate BrandGuard's ResNet18 counterfeit footwear classifier.

Supports both leakage-resistant `group` splitting (recommended — keeps all augmented
and SDXL-synthesized variants of a base logo inside the same split) and standard
`stratified` splitting. Works locally, on Kaggle, or in Google Colab with CLI args.
"""
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
_PREFIX_RE = re.compile(r"^[rf]_\d+_", re.IGNORECASE)
_DERIVED_RE = re.compile(r"_(?:fake|real|ai_fake|orig)(?:_.*)?$", re.IGNORECASE)


def extract_group_id(filename: str) -> str:
    """Derive base logo identifier so augmented/synthetic variants stay grouped on split."""
    stem = Path(filename).stem
    stem = _PREFIX_RE.sub("", stem)
    stem = _DERIVED_RE.sub("", stem)
    return stem.strip().lower() or Path(filename).stem.lower()


def split_indices(
    filenames: Sequence[str],
    targets: Sequence[int],
    val_ratio: float = 0.2,
    seed: int = 42,
    mode: str = "group",
) -> Tuple[np.ndarray, np.ndarray]:
    """Split dataset indices using either group-aware (leakage-free) or stratified splitting."""
    indices = np.arange(len(targets))
    if mode == "group":
        from sklearn.model_selection import GroupShuffleSplit

        groups = [extract_group_id(name) for name in filenames]
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        train_idx, val_idx = next(splitter.split(indices, targets, groups=groups))
        return train_idx, val_idx
    if mode == "stratified":
        from sklearn.model_selection import train_test_split

        return train_test_split(indices, test_size=val_ratio, stratify=targets, random_state=seed)
    raise ValueError(f"Unsupported split mode '{mode}'. Use 'group' or 'stratified'.")


def collect_samples(real_dir: Path, fake_dir: Path) -> Tuple[List[Path], List[int]]:
    """Collect image paths and labels (0=Fake, 1=Real, matching alphabetical ImageFolder order)."""
    paths: List[Path] = []
    targets: List[int] = []
    for label, directory in ((0, fake_dir), (1, real_dir)):
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing directory: {directory}")
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(path)
                targets.append(label)
    if not paths or 0 not in targets or 1 not in targets:
        raise ValueError("Both real and fake directories must contain at least one image.")
    return paths, targets


def compute_binary_metrics(y_true: Sequence[int], y_pred: Sequence[int], y_prob_real: Sequence[float]) -> Dict:
    """Compute accuracy, per-class precision/recall/F1, confusion matrix, and optional ROC-AUC."""
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

    class_names = ["Fake", "Real"]
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    roc_auc = None
    if len(set(y_true)) == 2:
        roc_auc = round(float(roc_auc_score(y_true, y_prob_real)), 4)
    return {
        "total_eval_samples": len(y_true),
        "accuracy": round(float(report["accuracy"]), 4),
        "fake_precision": round(float(report["Fake"]["precision"]), 4),
        "fake_recall": round(float(report["Fake"]["recall"]), 4),
        "fake_f1": round(float(report["Fake"]["f1-score"]), 4),
        "real_precision": round(float(report["Real"]["precision"]), 4),
        "real_recall": round(float(report["Real"]["recall"]), 4),
        "real_f1": round(float(report["Real"]["f1-score"]), 4),
        "roc_auc": roc_auc,
        "confusion_matrix": {"labels": class_names, "matrix": cm},
    }


def _build_transforms():
    from torchvision import transforms

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return (
        transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                transforms.RandomGrayscale(p=0.3),
                transforms.ToTensor(),
                normalize,
            ]
        ),
        transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize]),
    )


def train_model(args: argparse.Namespace) -> Dict:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models

    class LogoDataset(Dataset):
        def __init__(self, paths, targets, transform):
            self.paths = paths
            self.targets = targets
            self.transform = transform

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            img = Image.open(self.paths[idx]).convert("RGB")
            return self.transform(img), self.targets[idx]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths, targets = collect_samples(Path(args.real_dir), Path(args.fake_dir))
    train_idx, val_idx = split_indices(
        [p.name for p in paths], targets, val_ratio=args.val_ratio, seed=args.seed, mode=args.split_mode
    )

    train_tf, val_tf = _build_transforms()
    train_ds = LogoDataset([paths[i] for i in train_idx], [targets[i] for i in train_idx], train_tf)
    val_ds = LogoDataset([paths[i] for i in val_idx], [targets[i] for i in val_idx], val_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    class_counts = np.bincount(np.array(targets), minlength=2)
    weights = len(targets) / (2.0 * np.maximum(class_counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "logo_resnet18.pth"

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None

    print(f"Device: {device} | Split: {args.split_mode} | Train: {len(train_ds)} | Val: {len(val_ds)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = tr_correct = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            tr_correct += (logits.argmax(dim=1) == y).sum().item()

        model.eval()
        va_loss = va_correct = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                va_loss += criterion(logits, y).item() * x.size(0)
                va_correct += (logits.argmax(dim=1) == y).sum().item()

        tr_loss /= len(train_ds)
        tr_acc = tr_correct / len(train_ds)
        va_loss /= len(val_ds)
        va_acc = va_correct / len(val_ds)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        print(f"Epoch {epoch:02d}/{args.epochs} | Train loss={tr_loss:.4f} acc={tr_acc:.4f} | Val loss={va_loss:.4f} acc={va_acc:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        torch.save(best_state, model_path)
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob_real: List[float] = []
    with torch.no_grad():
        for x, y in val_loader:
            probs = torch.softmax(model(x.to(device)), dim=1)
            y_true.extend(y.tolist())
            y_pred.extend(probs.argmax(dim=1).cpu().tolist())
            y_prob_real.extend(probs[:, 1].cpu().tolist())

    metrics = compute_binary_metrics(y_true, y_pred, y_prob_real)
    metrics["split_mode"] = args.split_mode
    metrics["train_samples"] = len(train_ds)
    metrics["val_samples"] = len(val_ds)
    metrics["history"] = history
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved best model to {model_path} and metrics to {metrics_path}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BrandGuard ResNet18 classifier.")
    parser.add_argument("--real-dir", required=True, help="Directory with authentic footwear logo images.")
    parser.add_argument("--fake-dir", required=True, help="Directory with counterfeit footwear logo images.")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for model weights and metrics.json.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-mode",
        choices=("group", "stratified"),
        default="group",
        help="Use 'group' (recommended) to keep derived variants of the same logo in one split.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train_model(parse_args())
