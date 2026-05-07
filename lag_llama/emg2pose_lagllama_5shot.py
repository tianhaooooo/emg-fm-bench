import gc
import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Configuration — set these paths relative to your environment
# ============================================================================
DATA_ROOT = "dataset/emg2pose_splits_v2"
OUTPUT_DIR = "results/lag_llama/emg2pose"
# Path to the pretrained FFT model saved by emg2pose_lagllama_fft.py
FFT_PRETRAINED_WEIGHTS = "results/lag_llama/emg2pose/best_emg2pose_lagllama_fft.pth"

BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ============================================================================
# Lazy-loading Dataset with label collection for few-shot splitting
# ============================================================================
class EMGDataset_Lazy(Dataset):
    def __init__(self, person_dirs, split_type, label_mapping=None, return_labels=False):
        self.person_dirs = person_dirs
        self.split_type = split_type
        self.file_index = []
        self.all_raw_labels = []

        print(f"      Indexing {split_type} data...")
        for person_dir in person_dirs:
            y_path = person_dir / f"{split_type}_labels.npy"
            if y_path.exists():
                y = np.load(y_path, mmap_mode='r')
                for i in range(y.shape[0]):
                    self.file_index.append((person_dir, i))
                    if return_labels:
                        self.all_raw_labels.append(y[i])

        print(f"      Done: {len(self.file_index):,} samples")

        if label_mapping is None:
            all_labels = set()
            for person_dir in person_dirs:
                y_path = person_dir / f"{split_type}_labels.npy"
                if y_path.exists():
                    all_labels.update(np.unique(np.load(y_path, mmap_mode='r')).tolist())
            sorted_labels = sorted(all_labels)
            self.label_mapping = {old: new for new, old in enumerate(sorted_labels)}
        else:
            self.label_mapping = label_mapping

        if return_labels:
            self.all_mapped_labels = [self.label_mapping[lbl] for lbl in self.all_raw_labels]

    def __len__(self):
        return len(self.file_index)

    def __getitem__(self, idx):
        person_dir, local_idx = self.file_index[idx]
        x_file = np.load(person_dir / f"{self.split_type}_emg.npy", mmap_mode='r')
        y_file = np.load(person_dir / f"{self.split_type}_labels.npy", mmap_mode='r')
        x = torch.FloatTensor(x_file[local_idx].copy())
        y_mapped = self.label_mapping[y_file[local_idx]]
        return x, torch.LongTensor([y_mapped]).squeeze()


def load_emg2pose_fewshot_data(data_root, shots=5):
    """Build Pool-A label mapping and create few-shot splits from Pool B (OOD)."""
    pool_a_path = Path(data_root) / "pool_A"
    pool_b_path = Path(data_root) / "pool_B"

    pool_a_dirs = sorted([d for d in pool_a_path.iterdir() if d.is_dir()])
    pool_b_dirs = sorted([d for d in pool_b_path.iterdir() if d.is_dir()]) if pool_b_path.exists() else []

    train_dataset = EMGDataset_Lazy(pool_a_dirs, "train")
    label_mapping = train_dataset.label_mapping
    sample_x, _ = train_dataset[0]
    n_channels = sample_x.shape[0]
    seq_len    = sample_x.shape[1]
    n_classes  = len(label_mapping)

    print(f"\n   Loading Pool B for few-shot splitting...")
    ood_dataset = EMGDataset_Lazy(pool_b_dirs, "test", label_mapping=label_mapping, return_labels=True)

    print(f"   Splitting {shots}-shot support/query sets per class...")
    class_indices = {c: [] for c in range(n_classes)}
    for idx, y in enumerate(ood_dataset.all_mapped_labels):
        class_indices[y].append(idx)

    support_indices, query_indices = [], []
    for c, indices in class_indices.items():
        sampled = random.sample(indices, min(shots, len(indices)))
        support_indices.extend(sampled)
        query_indices.extend(list(set(indices) - set(sampled)))

    return {
        'support_dataset': Subset(ood_dataset, support_indices),
        'query_dataset':   Subset(ood_dataset, query_indices),
        'n_channels': n_channels, 'seq_len': seq_len, 'n_classes': n_classes
    }


# ============================================================================
# CNN encoder (frozen backbone) + linear head
# ============================================================================
class LagLlama_LinearProbe(nn.Module):
    def __init__(self, n_channels, n_classes, seq_len):
        super().__init__()
        hidden_dim = 128
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        return self.classifier(self.encoder(x).squeeze(-1))


def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss, all_preds, all_labels = 0, [], []
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            total_loss += criterion(logits, y).item()
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    rec  = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    return total_loss / len(dataloader), acc, f1, prec, rec


def main():
    print(f"\n{'='*80}")
    print("Lag-Llama 5-Shot Linear Probe Evaluation — EMG2Pose")
    print(f"{'='*80}\n")

    data_dict = load_emg2pose_fewshot_data(DATA_ROOT, shots=5)

    support_loader = DataLoader(data_dict['support_dataset'], batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    query_loader   = DataLoader(data_dict['query_dataset'],   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = LagLlama_LinearProbe(
        n_channels=data_dict['n_channels'],
        n_classes=data_dict['n_classes'],
        seq_len=data_dict['seq_len']
    ).to(DEVICE)

    model.load_state_dict(torch.load(FFT_PRETRAINED_WEIGHTS, map_location=DEVICE))
    print(f"   Loaded FFT pretrained weights: {FFT_PRETRAINED_WEIGHTS}")

    # Freeze encoder, finetune only the classifier head
    for param in model.encoder.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=LR, weight_decay=0.01)

    print(f"\nTraining linear head on {len(data_dict['support_dataset'])} support samples ({5}-shot)...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0
        for x, y in support_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if epoch % 10 == 0:
            print(f"      Epoch {epoch:3d}/{EPOCHS}: Loss = {epoch_loss/len(support_loader):.4f}")

    _, ood_acc, ood_f1, ood_prec, ood_rec = evaluate(model, query_loader, criterion)
    print(f"\nOOD Test (Pool B — 5-Shot):")
    print(f"   Acc={ood_acc:.4f}  F1={ood_f1:.4f}  Prec={ood_prec:.4f}  Rec={ood_rec:.4f}")

    results = {
        "Dataset": "emg2pose",
        "Channels": data_dict['n_channels'], "SeqLen": data_dict['seq_len'], "Classes": data_dict['n_classes'],
        "OOD_Accuracy_5Shot": ood_acc, "OOD_F1_5Shot": ood_f1,
        "OOD_Precision_5Shot": ood_prec, "OOD_Recall_5Shot": ood_rec
    }
    csv_path = Path(OUTPUT_DIR) / "emg2pose_lagllama_5shot_results.csv"
    pd.DataFrame([results]).to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
