"""
Shape Classifier - ULTIMATE VERSION v3
With progress bars via tqdm
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import numpy as np
import os
import glob
import copy
from tqdm import tqdm

H1 = 64
H2 = 32
TEAM = 0
EPOCHS = 800
BATCH_SIZE = 256
LR = 0.001
N_ENSEMBLE = 5
TTA_RUNS = 10
LABEL_SMOOTHING = 0.05
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DATA_DIR = os.path.join(BASE_DIR, "Training files")
TEST_SET_PATH = os.path.join(BASE_DIR, "simple_test_set_fixed.txt")


class ShapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, H1)
        self.fc2 = nn.Linear(H1, H2)
        self.fc3 = nn.Linear(H2, 3)
        self._init_weights()

    def _init_weights(self):
        for m in [self.fc1, self.fc2, self.fc3]:
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

    def predict_proba(self, x):
        self.eval()
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=1)


def load_training_data(data_dir):
    label_map = {"sphere": 0, "cube": 1, "tetrahedron": 2}
    X_all, y_all = [], []
    files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    print(f"\nFound {len(files)} training files")
    for filepath in tqdm(files, desc="Loading files"):
        fname = os.path.basename(filepath).lower()
        label = None
        for name, lbl in label_map.items():
            if name in fname:
                label = lbl
                break
        if label is None:
            continue
        rows = []
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                vals = [float(v.strip()) / 255.0 for v in line.split(",")]
                if len(vals) == 1024:
                    rows.append(vals)
        X_all.extend(rows)
        y_all.extend([label] * len(rows))
    X = np.array(X_all, dtype=np.float32)
    y = np.array(y_all, dtype=np.int64)
    idx = np.random.permutation(len(y))
    X, y = X[idx], y[idx]
    print(f"\nTotal: {len(X)} images")
    for lbl, name in enumerate(["sphere", "cube", "tetrahedron"]):
        print(f"  {name}: {(y==lbl).sum()}")
    return X, y


def load_test_set(filepath):
    rows = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = [float(v.strip()) for v in line.split(",")]
            if len(vals) == 1024:
                rows.append(vals)
    X = torch.tensor(rows, dtype=torch.float32)
    y = np.array([i % 3 for i in range(len(rows))], dtype=np.int64)
    print(f"Test set: {len(rows)} images")
    return X, y


def augment_batch(x, noise_std=0.02):
    noise = torch.randn_like(x) * noise_std
    x = x + noise
    flip_mask = torch.rand_like(x) < 0.01
    x[flip_mask] = torch.rand(flip_mask.sum())
    return torch.clamp(x, 0, 1)


def mixup_batch(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0))
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


class LabelSmoothingLoss(nn.Module):
    def __init__(self, smoothing=0.05, weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight

    def forward(self, logits, target):
        n = logits.size(1)
        log_probs = torch.log_softmax(logits, dim=1)
        with torch.no_grad():
            smooth = torch.full_like(log_probs, self.smoothing / (n - 1))
            smooth.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        loss = (-smooth * log_probs).sum(dim=1)
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def mixup_loss(criterion, logits, ya, yb, lam):
    return lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, lr_min=1e-5):
        self.optimizer = optimizer
        self.warmup = warmup_epochs
        self.total = total_epochs
        self.lr_max = optimizer.param_groups[0]["lr"]
        self.lr_min = lr_min
        self.epoch = 0

    def step(self):
        self.epoch += 1
        if self.epoch <= self.warmup:
            lr = self.lr_max * self.epoch / self.warmup
        else:
            p = (self.epoch - self.warmup) / (self.total - self.warmup)
            lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + np.cos(np.pi * p))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


def train_one_model(X_train, y_train, model_num, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ShapeNet()
    class_weights = torch.ones(3)
    class_weights[TEAM] = 2.0
    criterion = LabelSmoothingLoss(smoothing=LABEL_SMOOTHING, weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=20, total_epochs=EPOCHS)
    X_t = torch.tensor(X_train)
    y_t = torch.tensor(y_train)
    dataset = TensorDataset(X_t, y_t)
    weights = np.where(y_train == TEAM, 2.0, 1.0).astype(np.float32)
    sampler = WeightedRandomSampler(torch.tensor(weights), len(y_train), replacement=True)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler)
    best_loss = float("inf")
    best_state = None
    model.train()
    pbar = tqdm(range(EPOCHS), desc=f"Model {model_num}/{N_ENSEMBLE}",
                bar_format="{l_bar}{bar:30}{r_bar}", colour="green")
    for epoch in pbar:
        total_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in loader:
            xb = augment_batch(xb)
            xb, ya, yb_mix, lam = mixup_batch(xb, yb)
            optimizer.zero_grad()
            logits = model(xb)
            loss = mixup_loss(criterion, logits, ya, yb_mix, lam)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(dim=1) == ya).sum().item()
            total += len(ya)
        lr = scheduler.step()
        avg_loss = total_loss / len(loader)
        acc = correct / total
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = copy.deepcopy(model.state_dict())
        pbar.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{acc:.4f}",
                          "lr": f"{lr:.5f}", "best": f"{best_loss:.4f}"})
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_with_tta(models, X_test):
    all_probs = []
    print("\nGenerating predictions with TTA...")
    for i, model in enumerate(tqdm(models, desc="Ensemble models")):
        model.eval()
        with torch.no_grad():
            all_probs.append(torch.softmax(model(X_test), dim=1).numpy())
        for _ in range(TTA_RUNS):
            x_aug = augment_batch(X_test.clone(), noise_std=0.01)
            with torch.no_grad():
                all_probs.append(torch.softmax(model(x_aug), dim=1).numpy())
    return np.mean(all_probs, axis=0)


def format_weights(model):
    layers = [model.fc1, model.fc2, model.fc3]
    parts = []
    for layer in layers:
        W = layer.weight.detach().numpy()
        b = layer.bias.detach().numpy()
        mat = np.vstack([W.T, b.reshape(1, -1)])
        lines = [",".join(f"{v:.4f}" for v in row) for row in mat]
        parts.append("\n".join(lines))
    return "\n-----\n".join(parts)


def format_predictions(probs):
    return "\n".join(",".join(f"{v:.4f}" for v in row) for row in probs)


def compute_score(probs, y_true, team):
    total = sum(
        probs[i][j] * (2.0 if team == j else 1.0)
        for i in range(len(y_true))
        for j in range(3)
        if y_true[i] == j
    )
    return round(total - (1 / 10) * (H1 + H2), 4)


def evaluate_noise_robustness(models, X_test, y_test):
    print("\n" + "=" * 60)
    print("NOISE ROBUSTNESS (measured on your test set)")
    print("=" * 60)
    for noise_pct in [0, 10, 20, 40, 60, 80, 100]:
        accs = []
        for _ in range(5):
            x = X_test.clone()
            p = noise_pct / 100.0
            mask = torch.rand_like(x) < p
            x[mask] = torch.rand(mask.sum())
            probs = np.mean([m.predict_proba(x).numpy() for m in models], axis=0)
            accs.append((probs.argmax(axis=1) == y_test).mean())
        print(f"  noise {noise_pct:3d}%:  accuracy = {np.mean(accs):.4f}")
    print("=" * 60)


def save_models(models, path="saved_models.pt"):
    torch.save([m.state_dict() for m in models], path)
    print(f"Saved {len(models)} models to {path}")


def main():
    np.random.seed(42)
    torch.manual_seed(42)
    print("=" * 60)
    print("ULTIMATE ShapeNet v4 (saves models + noise check)")
    print(f"h1={H1}  h2={H2}  team={TEAM}")
    print(f"Ensemble={N_ENSEMBLE}  TTA={TTA_RUNS}  Epochs={EPOCHS}")
    print("=" * 60)
    print("\nLoading training data...")
    X_train, y_train = load_training_data(TRAINING_DATA_DIR)
    print("\nLoading test set...")
    X_test, y_test = load_test_set(TEST_SET_PATH)
    models = []
    for i in range(N_ENSEMBLE):
        print(f"\n-- Model {i+1}/{N_ENSEMBLE} --")
        model = train_one_model(X_train, y_train, model_num=i + 1, seed=42 + i)
        models.append(model)
        with torch.no_grad():
            acc = (model(X_test).argmax(dim=1).numpy() == y_test).mean()
        print(f"   Test accuracy: {acc:.4f}")
    probs = predict_with_tta(models, X_test)
    test_acc = (probs.argmax(axis=1) == y_test).mean()
    print(f"\nFinal ensemble+TTA accuracy: {test_acc:.4f}")

    evaluate_noise_robustness(models, X_test, y_test)
    save_models(models, os.path.join(BASE_DIR, "saved_models.pt"))

    scores = [compute_score(probs, y_test, t) for t in [0, 1, 2]]
    print(f"Scores 0,1,2: {','.join(str(s) for s in scores)}")
    best_idx = int(np.argmax([
        compute_score(models[i].predict_proba(X_test).numpy(), y_test, TEAM)
        for i in range(N_ENSEMBLE)
    ]))
    best_model = models[best_idx]
    print(f"Using model {best_idx+1} weights for Q5")
    with open(os.path.join(BASE_DIR, "q5_trained_weights.txt"), "w") as f:
        f.write(format_weights(best_model))
    print("Saved q5_trained_weights.txt")
    with open(os.path.join(BASE_DIR, "q6_trained_predictions.txt"), "w") as f:
        f.write(format_predictions(probs))
    print(f"Saved q6_trained_predictions.txt ({len(probs)} lines)")
    q7 = ",".join(str(s) for s in scores)
    with open(os.path.join(BASE_DIR, "q7_trained_scores.txt"), "w") as f:
        f.write(q7)
    print(f"Saved q7_trained_scores.txt: {q7}")
    best_team = scores.index(max(scores))
    with open(os.path.join(BASE_DIR, "q8_team.txt"), "w") as f:
        f.write(str(best_team))
    print(f"Saved q8_team.txt: {best_team}")
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
