"""
UniTS-inspired CNN-LSTM Seq2Seq model for EMG-to-text (EMG2QWERTY) evaluation.
Uses CTC loss for sequence-to-sequence transcription.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ============================================================================
# Character Vocabulary
# ============================================================================
class CharVocabulary:
    def __init__(self):
        chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'-")
        self.pad_token   = '<PAD>'
        self.blank_token = '<BLANK>'
        self.unk_token   = '<UNK>'
        self.vocab    = [self.pad_token, self.blank_token, self.unk_token] + chars
        self.char2idx = {c: i for i, c in enumerate(self.vocab)}
        self.idx2char = {i: c for i, c in enumerate(self.vocab)}
        self.pad_idx   = 0
        self.blank_idx = 1
        self.unk_idx   = 2
        print(f"Vocabulary size: {len(self.vocab)}")

    def encode(self, text):
        return [self.char2idx.get(c, self.unk_idx) for c in text]

    def decode(self, indices):
        return ''.join([self.idx2char.get(i, self.unk_token) for i in indices])

    def __len__(self):
        return len(self.vocab)


# ============================================================================
# Dataset
# ============================================================================
class EMG2QWERTYDataset(Dataset):
    def __init__(self, emg_data, text_labels, vocab):
        self.emg = torch.FloatTensor(emg_data)
        self.vocab = vocab
        self.encoded_texts = []
        self.text_lengths  = []

        for text in text_labels:
            if isinstance(text, bytes):
                text = text.decode('utf-8')
            encoded = vocab.encode(str(text))
            self.encoded_texts.append(torch.LongTensor(encoded))
            self.text_lengths.append(len(encoded))

        print(f"   Loaded {len(self)} samples, avg text len: {np.mean(self.text_lengths):.1f}")

    def __len__(self):
        return len(self.emg)

    def __getitem__(self, idx):
        return self.emg[idx], self.encoded_texts[idx], self.text_lengths[idx]


def collate_fn_ctc(batch):
    emg_batch    = torch.stack([x[0] for x in batch])
    text_batch   = nn.utils.rnn.pad_sequence([x[1] for x in batch], batch_first=True, padding_value=0)
    text_lengths = torch.LongTensor([x[2] for x in batch])
    return emg_batch, text_batch, text_lengths


# ============================================================================
# Data Loading
# ============================================================================
def load_emg2qwerty_data(data_root, max_users=20):
    data_root    = Path(data_root)
    user_folders = sorted([d for d in data_root.iterdir() if d.is_dir() and d.name.startswith('user_')])
    print(f"Found {len(user_folders)} users, using first {max_users}")

    splits = {'train': ([], []), 'val': ([], []), 'test': ([], [])}
    loaded = 0

    for user_folder in user_folders[:max_users]:
        for split, (emg_list, text_list) in splits.items():
            emg_file   = user_folder / f'{split}_emg.npy'
            label_file = user_folder / f'{split}_labels.npy'
            if emg_file.exists() and label_file.exists():
                emg_list.append(np.load(emg_file))
                text_list.append(np.load(label_file, allow_pickle=True))
                if split == 'train':
                    loaded += 1

    print(f"Loaded {loaded} users")

    result = {}
    for split, (emg_list, text_list) in splits.items():
        emg  = np.concatenate(emg_list)  if emg_list  else np.array([])
        text = np.concatenate(text_list) if text_list else np.array([])
        result[split] = (emg, text)
        print(f"   {split}: {len(emg)} samples")

    if len(result['train'][0]) == 0:
        raise ValueError("No training data found. Check data_root.")

    n_channels = result['train'][0].shape[1]
    seq_len    = result['train'][0].shape[2]
    return {**result, 'n_channels': n_channels, 'seq_len': seq_len}


# ============================================================================
# UniTS-inspired CNN encoder + BiLSTM decoder
# ============================================================================
class UniTS_Seq2Seq(nn.Module):
    def __init__(self, n_channels, vocab_size, pretrained_path, seq_len):
        super().__init__()
        self.hidden_dim = 256
        self.rnn_hidden = 512

        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, 64, 7, padding=3),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2),
            nn.Conv1d(128, self.hidden_dim, 5, padding=2),
            nn.BatchNorm1d(self.hidden_dim), nn.ReLU(), nn.Dropout(0.2)
        )

        if pretrained_path and Path(pretrained_path).exists():
            try:
                state_dict = torch.load(pretrained_path, map_location='cpu')
                self.encoder.load_state_dict(state_dict, strict=False)
                print(f"   Loaded pretrained encoder weights from {pretrained_path}")
            except Exception as e:
                print(f"   Warning: could not load weights: {e}")

        self.rnn = nn.LSTM(
            self.hidden_dim, self.rnn_hidden,
            num_layers=2, batch_first=True, dropout=0.3, bidirectional=True
        )
        self.output_projection = nn.Linear(self.rnn_hidden * 2, vocab_size)

    def forward(self, x):
        features  = self.encoder(x).permute(0, 2, 1)      # (B, T', hidden_dim)
        rnn_out, _ = self.rnn(features)                    # (B, T', rnn_hidden*2)
        logits    = self.output_projection(rnn_out)        # (B, T', vocab_size)
        log_probs = F.log_softmax(logits, dim=-1)
        output_lengths = torch.full((x.size(0),), rnn_out.size(1), dtype=torch.long)
        return log_probs, output_lengths


# ============================================================================
# CTC Greedy Decoding
# ============================================================================
def ctc_greedy_decode(log_probs, vocab, blank_idx):
    predictions = []
    for b in range(log_probs.size(0)):
        best_path = log_probs[b].argmax(dim=-1).cpu().numpy()
        decoded, prev = [], None
        for idx in best_path:
            if idx != blank_idx and idx != prev:
                decoded.append(idx)
            prev = idx
        predictions.append(vocab.decode(decoded))
    return predictions


# ============================================================================
# Character Error Rate
# ============================================================================
def calculate_cer(predictions, targets):
    total_edits = total_chars = 0
    for pred, target in zip(predictions, targets):
        m, n = len(pred), len(target)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1): dp[i][0] = i
        for j in range(n + 1): dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                dp[i][j] = dp[i-1][j-1] if pred[i-1] == target[j-1] else \
                            1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        total_edits += dp[m][n]
        total_chars += n
    return total_edits / max(total_chars, 1)


# ============================================================================
# Train / Evaluate helpers
# ============================================================================
def train_epoch(model, loader, criterion, optimizer, device, vocab, epoch, total_epochs):
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc=f'Epoch {epoch}/{total_epochs}')
    for emg, text, text_lengths in pbar:
        emg  = emg.to(device)
        text = text.to(device)
        log_probs, output_lengths = model(emg)
        loss = criterion(log_probs.transpose(0, 1), text, output_lengths.to(device), text_lengths)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    return total_loss / len(loader)


def evaluate(model, loader, criterion, device, vocab):
    model.eval()
    total_loss, all_preds, all_targets = 0, [], []
    with torch.no_grad():
        for emg, text, text_lengths in tqdm(loader, desc='Evaluating'):
            emg  = emg.to(device)
            text = text.to(device)
            log_probs, output_lengths = model(emg)
            loss = criterion(log_probs.transpose(0, 1), text, output_lengths.to(device), text_lengths)
            total_loss += loss.item()
            all_preds.extend(ctc_greedy_decode(log_probs, vocab, vocab.blank_idx))
            for i in range(len(text)):
                all_targets.append(vocab.decode(text[i, :text_lengths[i]].cpu().numpy()))
    cer = calculate_cer(all_preds, all_targets)
    return total_loss / len(loader), cer, all_preds, all_targets


# ============================================================================
# Main
# ============================================================================
def main(args):
    print("=" * 80)
    print("UniTS EMG2QWERTY Seq2Seq Training")
    print(f"Data:      {args.data_dir}")
    print(f"Pretrained: {args.pretrained_path}")
    print("=" * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    vocab     = CharVocabulary()
    data_dict = load_emg2qwerty_data(args.data_dir)

    train_loader = DataLoader(
        EMG2QWERTYDataset(*data_dict['train'], vocab),
        batch_size=args.batch_size, shuffle=True,
        num_workers=4, collate_fn=collate_fn_ctc, pin_memory=True
    )
    val_loader = DataLoader(
        EMG2QWERTYDataset(*data_dict['val'], vocab),
        batch_size=args.batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn_ctc, pin_memory=True
    )
    test_loader = DataLoader(
        EMG2QWERTYDataset(*data_dict['test'], vocab),
        batch_size=args.batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn_ctc, pin_memory=True
    )

    model = UniTS_Seq2Seq(
        n_channels=data_dict['n_channels'],
        vocab_size=len(vocab),
        pretrained_path=args.pretrained_path,
        seq_len=data_dict['seq_len']
    ).to(device)

    criterion = nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    output_dir    = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float('inf')
    epochs        = 2 if args.quick else args.epochs

    print(f"\nTraining for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        train_loss               = train_epoch(model, train_loader, criterion, optimizer, device, vocab, epoch, epochs)
        val_loss, val_cer, _, _  = evaluate(model, val_loader, criterion, device, vocab)
        print(f"Epoch {epoch}: Train Loss={train_loss:.4f}  Val Loss={val_loss:.4f}  Val CER={val_cer*100:.2f}%")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'val_loss': val_loss, 'val_cer': val_cer},
                       output_dir / 'best_model.pth')
            print(f"   Saved best model (Val Loss={val_loss:.4f})")

    print("\n" + "=" * 80 + "\nFinal Test\n" + "=" * 80)
    model.load_state_dict(torch.load(output_dir / 'best_model.pth')['model_state_dict'])
    _, test_cer, test_preds, test_targets = evaluate(model, test_loader, criterion, device, vocab)
    print(f"Test CER: {test_cer * 100:.2f}%")

    print("\nSample predictions:")
    for i in range(min(3, len(test_preds))):
        print(f"  Target: '{test_targets[i]}'")
        print(f"  Pred:   '{test_preds[i]}'")

    print(f"\nModel saved to: {output_dir / 'best_model.pth'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UniTS EMG2QWERTY Seq2Seq")
    parser.add_argument('--data_dir',        type=str,   required=True,  help="Path to EMG2QWERTY dataset root")
    parser.add_argument('--pretrained_path', type=str,   required=True,  help="Path to pretrained encoder weights (or 'none')")
    parser.add_argument('--output_dir',      type=str,   default="results/units/emg2qwerty")
    parser.add_argument('--batch_size',      type=int,   default=16)
    parser.add_argument('--epochs',          type=int,   default=100)
    parser.add_argument('--lr',              type=float, default=1e-4)
    parser.add_argument('--quick',           action='store_true', help="Quick test: run 2 epochs only")
    args = parser.parse_args()
    main(args)
