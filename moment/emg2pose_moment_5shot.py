import gc
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from momentfm import MOMENTPipeline
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Configuration — set these paths relative to your environment
# Supported MOMENT variants: AutonLab/MOMENT-1-base | MOMENT-1-small | MOMENT-1-large
# ============================================================================
MODEL_DIR      = "results/moment/emg2pose"   # directory containing *.pth pretrained models
DATA_ROOT      = "dataset"
OUTPUT_DIR     = "results/moment/5shot"
MOMENT_REPO_ID = "AutonLab/MOMENT-1-base"    # change to -small or -large as needed

N_SAMPLES_PER_CLASS = 5
FEWSHOT_EPOCHS = 30
FEWSHOT_LR = 5e-4
BATCH_SIZE = 16
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ============================================================================
# Dataset for OOD evaluation (load all subjects' test data into RAM)
# ============================================================================
class EMGDataset(Dataset):
    def __init__(self, emg_data, labels):
        self.emg    = torch.FloatTensor(emg_data)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.emg[idx], self.labels[idx]


def load_ood_data(dataset_path):
    """Load OOD (held-out) subjects from a dataset directory."""
    print(f"\n   Loading: {dataset_path.name}")
    subject_dirs = sorted([d for d in dataset_path.iterdir() if d.is_dir()])
    if not subject_dirs:
        raise ValueError(f"No subject folders found: {dataset_path}")

    n_subjects = len(subject_dirs)
    n_id = max(1, int(n_subjects * 0.9))
    ood_dirs = subject_dirs[n_id:]
    print(f"      Subjects total={n_subjects}  ID={n_id}  OOD={len(ood_dirs)}")

    x_list, y_list = [], []
    for d in ood_dirs:
        x_path = d / "test_emg.npy"
        y_path = d / "test_labels.npy"
        if x_path.exists() and y_path.exists():
            x_list.append(np.load(x_path))
            y_list.append(np.load(y_path))

    if not x_list:
        raise ValueError("No valid test data in OOD subjects")

    # Pad channels to a common width
    max_channels = max(x.shape[1] for x in x_list)
    aligned_x = []
    for x in x_list:
        if x.shape[1] < max_channels:
            pad_width = ((0, 0), (0, max_channels - x.shape[1]), (0, 0))
            aligned_x.append(np.pad(x, pad_width, mode='constant', constant_values=0))
        else:
            aligned_x.append(x)

    ood_x = np.concatenate(aligned_x, axis=0)
    ood_y = np.concatenate(y_list,    axis=0)

    unique_labels = np.unique(ood_y)
    label_mapping = {old: new for new, old in enumerate(sorted(unique_labels))}
    mapped_y = np.array([label_mapping[y] for y in ood_y])

    n_channels = ood_x.shape[1]
    n_classes  = len(unique_labels)
    print(f"      OOD samples={len(ood_x)}  Channels={n_channels}  Classes={n_classes}")
    return ood_x, mapped_y, n_channels, n_classes, label_mapping


def sample_fewshot(ood_x, ood_y, n_samples_per_class):
    """Tolerant few-shot sampling: takes as many as available (min 1) per class."""
    classes = np.unique(ood_y)
    support_indices = []

    for cls in classes:
        cls_indices  = np.where(ood_y == cls)[0]
        n_available  = len(cls_indices)
        n_to_sample  = min(n_samples_per_class, max(1, n_available // 2))
        if n_to_sample > 0:
            support_indices.extend(np.random.choice(cls_indices, n_to_sample, replace=False))

    support_indices = np.array(support_indices)
    query_indices   = np.setdiff1d(np.arange(len(ood_y)), support_indices)

    if len(query_indices) < 2:
        print(f"      Skipping: only {len(query_indices)} query samples remaining")
        return None, None

    print(f"      Support={len(support_indices)}  Query={len(query_indices)}")
    return support_indices, query_indices


def evaluate(model, dataloader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x_enc=x).logits
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    if not all_labels:
        return 0.0, 0.0, 0.0, 0.0
    return (
        accuracy_score(all_labels, all_preds),
        f1_score(all_labels, all_preds, average='macro', zero_division=0),
        precision_score(all_labels, all_preds, average='macro', zero_division=0),
        recall_score(all_labels, all_preds, average='macro', zero_division=0),
    )


def fewshot_linear_probe(model, support_loader, query_loader, epochs, lr):
    """Freeze all layers except the classification head, then fine-tune."""
    for name, param in model.named_parameters():
        param.requires_grad = 'head' in name

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.05
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        for x, y in support_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x_enc=x).logits, y)
            loss.backward()
            optimizer.step()
        scheduler.step()

    return evaluate(model, query_loader)


# ============================================================================
# Match saved model checkpoints to dataset directories
# ============================================================================
def find_model_dataset_pairs(model_dir, data_root):
    model_files    = list(Path(model_dir).glob("*.pth"))
    available_dirs = {d.name: d for d in Path(data_root).iterdir() if d.is_dir()}
    pairs = []

    for model_file in model_files:
        raw_name = (model_file.stem
                    .replace("best_moments_fft_", "")
                    .replace("best_moment_fft_",  "")
                    .replace("MOMENTb_optimized_", "")
                    .replace("_best", ""))

        if "emg2pose" in raw_name:
            continue

        dataset_path = available_dirs.get(raw_name)
        if dataset_path is None:
            clean_raw = raw_name.replace("_processed", "").replace("_correct", "").lower()
            for d_name, d_path in available_dirs.items():
                clean_d = d_name.replace("_processed", "").replace("_correct", "").lower()
                if clean_raw == clean_d or clean_raw in clean_d or clean_d in clean_raw:
                    dataset_path = d_path
                    break

        if dataset_path:
            pairs.append((model_file, dataset_path, dataset_path.name))
            print(f"   Matched: {model_file.name} -> {dataset_path.name}")
        else:
            print(f"   Warning: no dataset found for {model_file.name}")

    return pairs


def process_single_model(model_path, dataset_path, dataset_name):
    print(f"\n{'='*80}\nProcessing: {dataset_name}\n{'='*80}")
    try:
        ood_x, ood_y, n_channels, n_classes, label_mapping = load_ood_data(dataset_path)

        support_indices, query_indices = sample_fewshot(ood_x, ood_y, N_SAMPLES_PER_CLASS)
        if support_indices is None:
            return None

        support_loader = DataLoader(
            EMGDataset(ood_x[support_indices], ood_y[support_indices]),
            batch_size=min(BATCH_SIZE, len(support_indices)), shuffle=True
        )
        query_loader = DataLoader(
            EMGDataset(ood_x[query_indices], ood_y[query_indices]),
            batch_size=BATCH_SIZE, shuffle=False
        )

        # Load pretrained weights and detect number of classes
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']

        weight_key = 'head.linear.weight'
        original_num_classes = state_dict[weight_key].shape[0] if weight_key in state_dict else n_classes

        model = MOMENTPipeline.from_pretrained(
            MOMENT_REPO_ID,
            model_kwargs={
                'task_name': 'classification',
                'n_channels': n_channels,
                'num_class': original_num_classes,
                'freeze_encoder': False,
                'freeze_embedder': False
            }
        )
        model.init()
        model.load_state_dict(state_dict, strict=False)
        model = model.to(DEVICE)

        acc_before, f1_before, prec_before, rec_before = evaluate(model, query_loader)
        print(f"   Zero-shot: Acc={acc_before:.4f}  F1={f1_before:.4f}")

        if original_num_classes != n_classes:
            in_features = model.head.linear.in_features
            model.head.linear = nn.Linear(in_features, n_classes).to(DEVICE)

        acc_after, f1_after, prec_after, rec_after = fewshot_linear_probe(
            model, support_loader, query_loader, FEWSHOT_EPOCHS, FEWSHOT_LR
        )
        print(f"   5-shot:    Acc={acc_after:.4f}  F1={f1_after:.4f}  "
              f"(Gain Acc={acc_after-acc_before:+.4f}  F1={f1_after-f1_before:+.4f})")

        return {
            "Dataset": dataset_name.replace("_processed", "").replace("_correct", ""),
            "Model": model_path.name,
            "N_Support": len(support_indices), "N_Query": len(query_indices),
            "Channels": n_channels, "Classes": n_classes,
            "Accuracy": acc_after, "F1": f1_after, "Precision": prec_after, "Recall": rec_after,
            "Acc_Before": acc_before, "F1_Before": f1_before,
            "Acc_Gain": acc_after - acc_before, "F1_Gain": f1_after - f1_before,
        }
    except Exception as e:
        print(f"   Error: {e}")
        return None
    finally:
        torch.cuda.empty_cache(); gc.collect()


def main():
    print(f"\n{'='*80}\nMOMENT Few-Shot Evaluation\n{'='*80}")
    pairs = find_model_dataset_pairs(MODEL_DIR, DATA_ROOT)
    if not pairs:
        print("No model-dataset pairs found. Check MODEL_DIR and DATA_ROOT.")
        return

    results = []
    csv_path = Path(OUTPUT_DIR) / "moment_5shot_results.csv"

    for model_path, dataset_path, dataset_name in pairs:
        result = process_single_model(model_path, dataset_path, dataset_name)
        if result:
            results.append(result)
            pd.DataFrame(results).to_csv(csv_path, index=False)
            print(f"   Progress saved to: {csv_path.name}")

    if results:
        df = pd.DataFrame(results)
        print(f"\n{'='*80}\nDone. Results: {csv_path}\n{'='*80}")
        print(df[['Dataset', 'N_Support', 'N_Query', 'Accuracy', 'F1', 'Acc_Gain']].to_string(index=False))


if __name__ == "__main__":
    main()
