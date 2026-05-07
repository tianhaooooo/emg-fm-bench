import os
import gc
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import PatchTSTConfig, PatchTSTModel
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Configuration — set these paths relative to your environment
# ============================================================================
DATA_ROOT         = "dataset/emg2pose_splits_v2"
OUTPUT_DIR        = "results/patchtst/emg2pose"
PRETRAINED_WEIGHTS = "checkpoints/pretrained_encoder.pt"

BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ============================================================================
# Lazy-loading Dataset
# ============================================================================
class EMGDataset_Lazy(Dataset):
    """Memory-efficient lazy dataset: stores only file paths at init time."""

    def __init__(self, person_dirs, split_type, label_mapping=None):
        self.person_dirs = person_dirs
        self.split_type  = split_type
        self.file_index  = []

        print(f"      Indexing {split_type} data...")
        for person_dir in person_dirs:
            y_path = person_dir / f"{split_type}_labels.npy"
            if y_path.exists():
                n_samples = np.load(y_path, mmap_mode='r').shape[0]
                for i in range(n_samples):
                    self.file_index.append((person_dir, i))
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

    def __len__(self):
        return len(self.file_index)

    def __getitem__(self, idx):
        person_dir, local_idx = self.file_index[idx]
        x_file = np.load(person_dir / f"{self.split_type}_emg.npy",    mmap_mode='r')
        y_file = np.load(person_dir / f"{self.split_type}_labels.npy", mmap_mode='r')
        x = torch.FloatTensor(x_file[local_idx].copy())
        y_mapped = self.label_mapping[y_file[local_idx]]
        return x, torch.LongTensor([y_mapped]).squeeze()


def load_emg2pose_dataset_lazy(data_root):
    pool_a_path = Path(data_root) / "pool_A"
    pool_b_path = Path(data_root) / "pool_B"
    if not pool_a_path.exists():
        raise ValueError(f"Pool A not found: {pool_a_path}")
    pool_a_dirs = sorted([d for d in pool_a_path.iterdir() if d.is_dir()])
    pool_b_dirs = sorted([d for d in pool_b_path.iterdir() if d.is_dir()]) if pool_b_path.exists() else []
    train_dataset = EMGDataset_Lazy(pool_a_dirs, "train")
    val_dataset   = EMGDataset_Lazy(pool_a_dirs, "val",  label_mapping=train_dataset.label_mapping)
    test_dataset  = EMGDataset_Lazy(pool_a_dirs, "test", label_mapping=train_dataset.label_mapping)
    ood_dataset   = EMGDataset_Lazy(pool_b_dirs, "test", label_mapping=train_dataset.label_mapping) if pool_b_dirs else None
    sample_x, _ = train_dataset[0]
    return {
        'train_dataset': train_dataset, 'val_dataset': val_dataset,
        'test_dataset': test_dataset,   'ood_dataset': ood_dataset,
        'n_channels': sample_x.shape[0], 'seq_len': sample_x.shape[1],
        'n_classes': len(train_dataset.label_mapping)
    }


# ============================================================================
# PatchTST backbone with a linear classification head
# ============================================================================
class PatchTST_LinearProbe(nn.Module):
    def __init__(self, n_channels, n_classes, pretrained_path, seq_len):
        super().__init__()
        config = PatchTSTConfig.from_pretrained('ibm/patchtst-etth1-forecasting')
        config.num_input_channels = n_channels
        config.context_length     = seq_len
        self.backbone = PatchTSTModel(config)

        if os.path.exists(pretrained_path):
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            state_dict = checkpoint.get('encoder_state_dict', checkpoint)

            # Interpolate positional encoding if the sequence length differs
            target_patches = self.backbone.encoder.positional_encoder.position_enc.shape[0]
            pos_key = 'encoder.positional_encoder.position_enc'
            if pos_key in state_dict and state_dict[pos_key].shape[0] != target_patches:
                pe = state_dict[pos_key].transpose(0, 1).unsqueeze(0)
                pe = F.interpolate(pe, size=target_patches, mode='linear', align_corners=True)
                state_dict[pos_key] = pe.squeeze(0).transpose(0, 1)

            self.backbone.load_state_dict(state_dict, strict=False)
            print(f"   Loaded pretrained weights from {pretrained_path}")
        else:
            print(f"   Warning: pretrained weights not found, using random init")

        for param in self.backbone.parameters():
            param.requires_grad = True

        self.classifier = nn.Linear(config.d_model, n_classes)

    def forward(self, x):
        # x: (batch, channels, seq_len) -> PatchTST expects (batch, seq_len, channels)
        outputs     = self.backbone(past_values=x.transpose(1, 2))
        pooled_feat = outputs.last_hidden_state.mean(dim=(1, 2))
        return self.classifier(pooled_feat)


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
    print(f"\n{'='*80}\nPatchTST FFT Fine-tuning — EMG2Pose\n{'='*80}\n")

    data_dict = load_emg2pose_dataset_lazy(DATA_ROOT)

    loader_kwargs = dict(batch_size=BATCH_SIZE, num_workers=2, pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(data_dict['train_dataset'], shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(data_dict['val_dataset'],   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(data_dict['test_dataset'],  shuffle=False, **loader_kwargs)
    ood_loader   = DataLoader(data_dict['ood_dataset'], shuffle=False, num_workers=2) \
                   if data_dict['ood_dataset'] else None

    model = PatchTST_LinearProbe(
        n_channels=data_dict['n_channels'],
        n_classes=data_dict['n_classes'],
        pretrained_path=PRETRAINED_WEIGHTS,
        seq_len=data_dict['seq_len']
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-7
    )

    best_val_f1, patience, patience_counter = 0.0, 10, 0
    model_save_path = Path(OUTPUT_DIR) / "best_emg2pose_fft_patch.pth"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x.to(DEVICE)), y.to(DEVICE))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        _, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), model_save_path)
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{EPOCHS}: Loss={epoch_loss/len(train_loader):.4f}  "
                  f"Val Acc={val_acc:.4f}  Val F1={val_f1:.4f}")
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
        if epoch % 20 == 0:
            gc.collect(); torch.cuda.empty_cache()

    model.load_state_dict(torch.load(model_save_path, weights_only=True))
    _, id_acc, id_f1, id_prec, id_rec = evaluate(model, test_loader, criterion)
    print(f"ID Test  (Pool A): Acc={id_acc:.4f}  F1={id_f1:.4f}  Prec={id_prec:.4f}  Rec={id_rec:.4f}")

    ood_acc = ood_f1 = ood_prec = ood_rec = 0.0
    if ood_loader:
        _, ood_acc, ood_f1, ood_prec, ood_rec = evaluate(model, ood_loader, criterion)
        print(f"OOD Test (Pool B): Acc={ood_acc:.4f}  F1={ood_f1:.4f}  Prec={ood_prec:.4f}  Rec={ood_rec:.4f}")

    results = {
        "Dataset": "emg2pose", "Channels": data_dict['n_channels'],
        "SeqLen": data_dict['seq_len'], "Classes": data_dict['n_classes'],
        "ID_Accuracy": id_acc, "ID_F1": id_f1, "ID_Precision": id_prec, "ID_Recall": id_rec,
        "OOD_Accuracy": ood_acc, "OOD_F1": ood_f1, "OOD_Precision": ood_prec, "OOD_Recall": ood_rec
    }
    csv_path = Path(OUTPUT_DIR) / "emg2pose_results_fft.csv"
    pd.DataFrame([results]).to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
