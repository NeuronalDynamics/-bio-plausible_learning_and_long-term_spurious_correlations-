# eprop_seq.py
# Three-factor (RFLO/e-prop-like) trainer on sequential MNIST and NeuroGym DMS
# Keeps our CTRNN/RNNNet; adds trainers + loaders + plots.

import os
os.environ["OMP_NUM_THREADS"] = "1"  # optional: keeps MKL/OMP tame on Windows
import matplotlib
matplotlib.use("Agg")  # headless backend; avoids Qt entirely
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import random
import os

try:
    import neurogym as ngym
except Exception:
    ngym = None  # we handle this gracefully below

# ------------------------------
# 0) Utils
# ------------------------------
def set_seed(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def one_hot(labels, num_classes, device=DEVICE):
    # labels: (B,) int64
    y = torch.zeros(labels.shape[0], num_classes, device=device)
    y.scatter_(1, labels.long().unsqueeze(1), 1.0)
    return y

# ------------------------------
# 1) Our model (unchanged) + small option for step-detach inside recurrence
# ------------------------------
class CTRNN(nn.Module):
    def __init__(self, input_size, hidden_size, dt=None, detach_recurrence=False, **kwargs):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.tau = 200.0
        if dt is None:
            alpha = 1.0
        else:
            alpha = dt / self.tau
        self.alpha = float(alpha)
        self.detach_recurrence = detach_recurrence

        self.input2h = nn.Linear(input_size, hidden_size, bias=True)
        self.h2h     = nn.Linear(hidden_size, hidden_size, bias=True)

        # Input weights: Xavier
        nn.init.xavier_uniform_(self.input2h.weight); nn.init.zeros_(self.input2h.bias)

        # Recurrent weights: orthogonal with controlled gain (spectral radius ≈ rho)
        rho = 1.0  # try 1.0 first; if training is sluggish, 1.1; if unstable, 0.9
        nn.init.orthogonal_(self.h2h.weight, gain=rho)
        nn.init.zeros_(self.h2h.bias)

    def init_hidden(self, input_shape):
        batch_size = input_shape[1]
        return torch.zeros(batch_size, self.hidden_size, device=input_shape.device)

    def recurrence(self, input, hidden):
        # Optionally detach recurrent path --> K=1 TBPTT
        h_in = hidden.detach() if self.detach_recurrence else hidden
        u = self.input2h(input) + self.h2h(h_in)
        #h_tilde = F.relu(u)
        h_tilde = torch.tanh(u)
        h_new = hidden * (1 - self.alpha) + h_tilde * self.alpha
        return h_new

    def forward(self, input, hidden=None):
        if hidden is None:
            hidden = torch.zeros(input.shape[1], self.hidden_size, device=input.device)
        output = []
        for t in range(input.size(0)):
            hidden = self.recurrence(input[t], hidden)
            output.append(hidden)
        output = torch.stack(output, dim=0)
        return output, hidden

class RNNNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, **kwargs):
        super().__init__()
        self.rnn = CTRNN(input_size, hidden_size, **kwargs)
        self.fc = nn.Linear(hidden_size, output_size)
        nn.init.xavier_uniform_(self.fc.weight); nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        rnn_output, _ = self.rnn(x)
        out = self.fc(rnn_output)  # (T,B,C)
        return out, rnn_output

# ------------------------------
# 2) Baseline trainers: BPTT and TBPTT(K)
# ------------------------------
def train_epoch_bptt(model, loader, optimizer, task, K=None, clip=1.0):
    """task: 'seqmnist' or 'dms'; K=None => full BPTT; K=int => TBPTT with window K."""
    model.train()
    total_loss, total_n, correct = 0.0, 0, 0
    for batch in loader:
        if task == 'seqmnist':
            x, y = batch  # x: (T,B,1), y: (B,)
            x, y = x.to(DEVICE), y.to(DEVICE)
            if K is None:
                optimizer.zero_grad()
                logits, _ = model(x)
                loss = F.cross_entropy(logits[-1], y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            else:
                # TBPTT: detach hidden at window boundaries
                optimizer.zero_grad(set_to_none=True)
                B = x.size(1)
                hidden = torch.zeros(B, model.rnn.hidden_size, device=DEVICE)
                loss = 0.0
                for t in range(0, x.size(0), K):
                    xt = x[t:t+K]
                    hidden = hidden.detach()
                    logits, hidden_states = model(xt)
                    # Only use last step of the *whole* sequence for loss (standard sMNIST)
                    # Accumulate and backprop at the end of last chunk
                    if t + K >= x.size(0):
                        loss = F.cross_entropy(logits[-1], y)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                        optimizer.step()
                # (no-op otherwise; we only compute loss on final chunk)
            with torch.no_grad():
                total_loss += loss.item() * y.size(0)
                total_n += y.size(0)
                pred = logits[-1].argmax(-1)
                correct += (pred == y).sum().item()

        elif task == 'dms':
            x, y, mask, nC = batch   # x: (T,B,I) ; y: (T,B) in {0..nC-1} or -1 ; mask: (T,B) bool/int
            x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE).bool()
            T, B, _ = x.shape
            if K is None:
                optimizer.zero_grad()
                logits, _ = model(x)  # (T,B,C)
                ce = F.cross_entropy(logits.view(-1, nC)[mask.view(-1)], y.view(-1)[mask.view(-1)])
                ce.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            else:
                optimizer.zero_grad(set_to_none=True)
                hidden = torch.zeros(B, model.rnn.hidden_size, device=DEVICE)
                ce_total = 0.0
                for t in range(0, T, K):
                    xt = x[t:t+K]
                    mt = mask[t:t+K]
                    yt = y[t:t+K]
                    hidden = hidden.detach()
                    logits, hidden = model(xt)
                    if mt.any():
                        ce_total = F.cross_entropy(logits.view(-1, nC)[mt.view(-1)], yt.view(-1)[mt.view(-1)])
                        ce_total.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                total_loss += ce.item() * mask.sum().item()
                total_n += mask.sum().item()
                pred = logits.argmax(-1)
                correct += (pred[mask] == y[mask]).sum().item()
        else:
            raise ValueError
    return total_loss / max(1, total_n), correct / max(1, total_n)

def eval_epoch_bptt(model, loader, task):
    model.eval()
    total_loss, total_n, correct = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            if task == 'seqmnist':
                x, y = (b.to(DEVICE) for b in batch)
                logits, _ = model(x)
                loss = F.cross_entropy(logits[-1], y)
                total_loss += loss.item() * y.size(0)
                total_n += y.size(0)
                correct += (logits[-1].argmax(-1) == y).sum().item()
            else:
                x, y, mask, nC = batch
                x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE).bool()
                logits, _ = model(x)
                loss = F.cross_entropy(logits.view(-1, nC)[mask.view(-1)], y.view(-1)[mask.view(-1)])
                total_loss += loss.item() * mask.sum().item()
                total_n += mask.sum().item()
                pred = logits.argmax(-1)
                correct += (pred[mask] == y[mask]).sum().item()
    return total_loss / max(1, total_n), correct / max(1, total_n)

# ------------------------------
# 3) Three‑factor trainer (RFLO/e‑prop‑style)
# ------------------------------
@torch.no_grad()
def train_epoch_three_factor(model, loader, task, lr_h=5e-4, lr_out=1e-3,
                             feedback='symmetric', online=True):
    """
    Local three‑factor rule:
      - Maintain eligibility traces e_in, e_rec (per synapse).
      - Compute output error delta_o (CE derivative) at supervised steps.
      - Broadcast to hidden via B (feedback matrix) to get learning signal L.
      - Update: dW_in += L ⊗ e_in ; dW_rec += L ⊗ e_rec ; W_out by standard gradient.
    feedback: 'symmetric' (B = W_out^T each step) or 'random' (fixed random B).
    online:   if True, update at each time step; if False, accumulate then step.
    """
    model.train()
    rnn = model.rnn
    H = rnn.hidden_size
    W_in, b_in = rnn.input2h.weight.data, rnn.input2h.bias.data      # (H,I), (H,)
    W_rec, b_rec = rnn.h2h.weight.data, rnn.h2h.bias.data            # (H,H), (H,)
    W_out, b_out = model.fc.weight.data, model.fc.bias.data          # (C,H), (C,)
    I = W_in.shape[1]
    alpha = rnn.alpha

    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(123)

    total_loss, total_n, correct = 0.0, 0, 0

    for batch in loader:
        if task == 'seqmnist':
            x, y = batch
            x, y = x.to(DEVICE), y.to(DEVICE)     # x:(T,B,1)
            T, B, _ = x.shape
            C = W_out.shape[0]

            # feedback matrix
            if feedback == 'random':
                Bmat = torch.randn(H, C, generator=rng, device=DEVICE) / math.sqrt(C)
            else:
                # symmetric feedback (better alignment than random early on)
                Bmat = W_out.t().clone()
                # column‑normalize so each output contributes comparably
                Bmat = Bmat / (Bmat.norm(dim=0, keepdim=True) + 1e-8) * math.sqrt(H / C)

            # State and traces
            h = torch.zeros(B, H, device=DEVICE)
            e_in  = torch.zeros(B, H, I, device=DEVICE)
            e_rec = torch.zeros(B, H, H, device=DEVICE)

            # forward + online updates (only last step has label)
            for t in range(T):
                '''
                u = (x[t] @ W_in.t()) + (h @ W_rec.t()) + b_in + b_rec
                phi = F.relu(u)
                phi_prime = (u > 0).float()
                h = h * (1 - alpha) + phi * alpha
                '''
                # cache presynaptic hidden BEFORE update
                h_prev = h
                u = (x[t] @ W_in.t()) + (h_prev @ W_rec.t()) + b_in + b_rec
                phi = torch.tanh(u); phi_prime = 1.0 - phi*phi
                h = h_prev * (1 - alpha) + phi * alpha

                # eligibilities (use h_prev as 'pre')
                e_in  = e_in  * (1 - alpha) + alpha * phi_prime.unsqueeze(-1) * x[t].unsqueeze(1)
                e_rec = e_rec * (1 - alpha) + alpha * phi_prime.unsqueeze(-1) * h_prev.unsqueeze(1)

                # readout
                ylogits = (h @ W_out.t()) + b_out  # (B,C)

                if t == T-1:
                    # cross-entropy derivative wrt logits: softmax - onehot
                    probs = F.softmax(ylogits, dim=-1)                         # (B,C)
                    y_oh  = one_hot(y, C)                                      # (B,C)
                    delta_o = (probs - y_oh)                                   # (B,C)
                    # hidden learning signal (broadcast error)
                    L = delta_o @ Bmat.t()                                     # (B,H)
                    # hidden-layer synapses (local three-factor update)
                    dW_in  = (L.unsqueeze(-1) * e_in).mean(dim=0)              # (H,I)
                    dW_rec = (L.unsqueeze(-1) * e_rec).mean(dim=0)             # (H,H)
                    # output layer (exact gradient)
                    dW_out = (delta_o.unsqueeze(-1) * h.unsqueeze(1)).mean(0)  # (C,H)
                    db_out = delta_o.mean(0)

                    if online:
                        W_in  -= lr_h * dW_in
                        W_rec -= lr_h * dW_rec
                        W_out -= lr_out * dW_out
                        b_out -= lr_out * db_out
                    else:
                        # (here we could accumulate across sequences before stepping)
                        W_in  -= lr_h * dW_in
                        W_rec -= lr_h * dW_rec
                        W_out -= lr_out * dW_out
                        b_out -= lr_out * db_out

            # book-keeping
            with torch.no_grad():
                total_loss += F.cross_entropy(ylogits, y).item() * B
                total_n += B
                pred = ylogits.argmax(-1)
                correct += (pred == y).sum().item()

        elif task == 'dms':
            x, y, mask, nC = batch
            x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE).bool()
            T, B, I = x.shape
            C = nC

            if feedback == 'random':
                Bmat = torch.randn(H, C, generator=rng, device=DEVICE) / math.sqrt(C)
            else:
                Bmat = W_out.t().clone()

            h = torch.zeros(B, H, device=DEVICE)
            e_in  = torch.zeros(B, H, I, device=DEVICE)
            e_rec = torch.zeros(B, H, H, device=DEVICE)

            for t in range(T):
                # inside DMS time-step:
                h_prev = h
                u = (x[t] @ W_in.t()) + (h_prev @ W_rec.t()) + b_in + b_rec
                phi = torch.tanh(u); phi_prime = 1.0 - phi*phi
                h = h_prev * (1 - alpha) + phi * alpha

                # eligibilities (use pre-update hidden!)
                e_in  = e_in  * (1 - alpha) + alpha * phi_prime.unsqueeze(-1) * x[t].unsqueeze(1)
                e_rec = e_rec * (1 - alpha) + alpha * phi_prime.unsqueeze(-1) * h_prev.unsqueeze(1)

                ylogits = (h @ W_out.t()) + b_out  # (B,C)

                # Only supervised when mask[t] == 1
                if mask[t].any():
                    idx = mask[t]
                    probs = F.softmax(ylogits[idx], dim=-1)
                    y_oh  = F.one_hot(y[t, idx].long(), num_classes=C).float()
                    delta_o = probs - y_oh                     # (M,C)
                    L = delta_o @ Bmat.t()[None, :, :] if False else delta_o @ Bmat.t()  # (M,H)

                    dW_in  = (L.unsqueeze(-1) * e_in[idx]).mean(dim=0)
                    dW_rec = (L.unsqueeze(-1) * e_rec[idx]).mean(dim=0)
                    dW_out = (delta_o.unsqueeze(-1) * h[idx].unsqueeze(1)).mean(0)
                    db_out = delta_o.mean(0)

                    if online:
                        W_in  -= lr_h * dW_in
                        W_rec -= lr_h * dW_rec
                        W_out -= lr_out * dW_out
                        b_out -= lr_out * db_out

            with torch.no_grad():
                if mask.any():
                    ce = F.cross_entropy(ylogits[mask[t]], y[t][mask[t]]) if mask[-1].any() else 0.0
                total_loss += float(ce) * mask.sum().item()
                total_n += mask.sum().item()
                pred = ylogits.argmax(-1)
                correct += (pred[mask[-1]] == y[-1][mask[-1]]).sum().item() if mask[-1].any() else 0
        else:
            raise ValueError

    return total_loss / max(1, total_n), correct / max(1, total_n)

@torch.no_grad()
def eval_epoch_three_factor(model, loader, task):
    """Just evaluates with the current parameters (no learning)."""
    model.eval()
    total_loss, total_n, correct = 0.0, 0, 0
    for batch in loader:
        if task == 'seqmnist':
            x, y = (b.to(DEVICE) for b in batch)
            logits, _ = model(x)
            loss = F.cross_entropy(logits[-1], y)
            total_loss += loss.item() * y.size(0)
            total_n += y.size(0)
            correct += (logits[-1].argmax(-1) == y).sum().item()
        else:
            x, y, mask, nC = batch
            x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE).bool()
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, nC)[mask.view(-1)], y.view(-1)[mask.view(-1)])
            total_loss += loss.item() * mask.sum().item()
            total_n += mask.sum().item()
            pred = logits.argmax(-1)
            correct += (pred[mask] == y[mask]).sum().item()
    return total_loss / max(1, total_n), correct / max(1, total_n)

# ------------------------------
# 4) Datasets
# ------------------------------
# (A) Sequential MNIST (present one pixel per step; supervise at last step only)
from torchvision import datasets, transforms

class SequentialMNIST(Dataset):
    def __init__(self, train=True, root='./data'):
        self.ds = datasets.MNIST(
            root=root, train=train, download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))  # standard MNIST norm
            ])
        )

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]            # img: (1,28,28)
        seq = img.view(28*28, 1)             # (784, 1)
        return seq.float(), torch.tensor(label, dtype=torch.long)

def get_seqmnist_loaders(batch_size=64):
    train_ds = SequentialMNIST(train=True)
    test_ds  = SequentialMNIST(train=False)
    def _collate(batch):
        xs = torch.stack([b[0] for b in batch], dim=1) # (T,B,1)
        ys = torch.stack([b[1] for b in batch], dim=0) # (B,)
        return xs, ys
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, collate_fn=_collate)
    return train_loader, test_loader, 784, 1, 10

# (B) NeuroGym DelayMatchSample‑v0
def get_neurogym_dms_loaders(batch_size=64, seq_len=100, n_batches=500, dt=100):
    """
    Returns iterable loaders that yield (x, y, mask, nC):
      x: (T,B,I), y: (T,B) with -1 for 'no target', mask: (T,B) boolean
    We generate sequences by running the env with a dummy action (no feedback).
    """
    assert ngym is not None, "Please `pip install neurogym` before using DMS."

    env = ngym.make('DelayMatchSample-v0', dt=dt)
    I = env.observation_space.shape[0]
    nC = env.action_space.n

    def make_loader(n_batches, train=True):
        def _itr():
            for _ in range(n_batches):
                X = torch.zeros(seq_len, batch_size, I)
                Y = torch.full((seq_len, batch_size), -1, dtype=torch.long)
                M = torch.zeros(seq_len, batch_size, dtype=torch.bool)
                for b in range(batch_size):
                    obs = env.reset()
                    for t in range(seq_len):
                        # Step with a null action (0); the task's ground-truth is independent of our action.
                        obs, reward, done, info = env.step(0)
                        X[t, b] = torch.tensor(obs).float()
                        # NeuroGym typically exposes 'gt' and 'mask' in info
                        gt = info.get('gt', None)
                        mask = info.get('mask', None)
                        if mask is None:
                            # Fallback: supervise only at the final step if mask is not provided
                            mask = (t == seq_len-1)
                        if gt is not None:
                            if isinstance(gt, (int, np.integer)):
                                Y[t, b] = int(gt)
                            elif hasattr(gt, "__len__"):
                                Y[t, b] = int(np.argmax(gt))
                        M[t, b] = bool(mask) if np.isscalar(mask) else bool(mask[t] if t < len(mask) else 0)
                        if done:
                            env.reset()
                yield X, Y, M, nC
        return _itr()
    train_loader = make_loader(n_batches, train=True)
    test_loader  = make_loader(max(1, n_batches//10), train=False)
    return train_loader, test_loader, seq_len, I, nC

# ------------------------------
# 5) High-level runners + plots
# ------------------------------
def plot_curves(history, title=''):
    plt.figure(figsize=(6.5,4.5))
    plt.plot(history['train_loss'], label='train loss')
    if 'test_acc' in history:
        plt.plot(history['test_acc'], label='test acc')
    if 'train_acc' in history:
        plt.plot(history['train_acc'], label='train acc')
    plt.xlabel('epoch'); plt.grid(True, alpha=.3); plt.legend()
    plt.title(title)
    plt.show()

def run_seqmnist(mode='three_factor', feedback='symmetric', K=50,
                 hidden_size=256, epochs=5, batch_size=64, lr=1e-3, dt=1.0):
    set_seed(1)
    train_loader, test_loader, T, I, C = get_seqmnist_loaders(batch_size=batch_size)

    # Build model
    detach_recurrence = (mode == 'tbptt' and K == 1)  # K=1 TBPTT == step-detach
    model = RNNNet(input_size=I, hidden_size=hidden_size, output_size=C,
                   dt=dt, detach_recurrence=detach_recurrence).to(DEVICE)

    history = {'train_loss': [], 'test_acc':[], 'train_acc':[]}

    if mode in ['bptt','tbptt']:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for ep in range(1, epochs+1):
            train_loss, train_acc = train_epoch_bptt(model, train_loader, optimizer, task='seqmnist',
                                                     K=None if mode=='bptt' else K)
            test_loss, test_acc = eval_epoch_bptt(model, test_loader, task='seqmnist')
            history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            print(f"[SeqMNIST][{mode}] epoch {ep:02d} | train_loss {train_loss:.3f} "
                  f"| train_acc {train_acc:.3f} | test_acc {test_acc:.3f}")

    elif mode == 'three_factor':
        # We update hidden synapses with local rule; readout with exact gradient.
        for ep in range(1, epochs+1):
            train_loss, train_acc = train_epoch_three_factor(
                model, train_loader, task='seqmnist',
                lr_h=2e-3, lr_out=1e-2, feedback=feedback, online=True)
            test_loss, test_acc = eval_epoch_three_factor(model, test_loader, task='seqmnist')
            history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            print(f"alpha = {model.rnn.alpha:.4g}  (~horizon ≈ {1.0/model.rnn.alpha:.0f} steps)")
            print(f"[SeqMNIST][3-factor:{feedback}] epoch {ep:02d} | train_loss {train_loss:.3f} "
                  f"| train_acc {train_acc:.3f} | test_acc {test_acc:.3f}")
    else:
        raise ValueError("mode must be 'bptt', 'tbptt', or 'three_factor'.")

    plot_curves(history, title=f"Sequential MNIST — {mode} ({feedback if mode=='three_factor' else ''})")
    return history

def run_neurogym_dms(mode='three_factor', feedback='symmetric', K=20,
                     hidden_size=256, epochs=5, batch_size=64, lr=1e-3, env_dt=100, rnn_dt=20, seq_len=100, n_batches=300):
    assert ngym is not None, "Please `pip install neurogym` to run this."
    set_seed(1)
    train_loader, test_loader, T, I, C = get_neurogym_dms_loaders(
        batch_size=batch_size, seq_len=seq_len, n_batches=n_batches, dt=env_dt
    )

    model = RNNNet(input_size=I, hidden_size=hidden_size, output_size=C,
                   dt=rnn_dt, detach_recurrence=(mode=='tbptt' and K==1)).to(DEVICE)

    history = {'train_loss': [], 'test_acc':[], 'train_acc':[]}

    if mode in ['bptt','tbptt']:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for ep in range(1, epochs+1):
            train_loss, train_acc = train_epoch_bptt(model, train_loader, optimizer, task='dms',
                                                     K=None if mode=='bptt' else K)
            test_loss, test_acc = eval_epoch_bptt(model, test_loader, task='dms')
            history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            print(f"[DMS][{mode}] epoch {ep:02d} | train_loss {train_loss:.3f} "
                  f"| train_acc {train_acc:.3f} | test_acc {test_acc:.3f}")

    elif mode == 'three_factor':
        for ep in range(1, epochs+1):
            train_loss, train_acc = train_epoch_three_factor(
                model, train_loader, task='dms',
                lr_h=5e-4, lr_out=1e-3, feedback=feedback, online=True)
            test_loss, test_acc = eval_epoch_three_factor(model, test_loader, task='dms')
            history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            print(f"[DMS][3-factor:{feedback}] epoch {ep:02d} | train_loss {train_loss:.3f} "
                  f"| train_acc {train_acc:.3f} | test_acc {test_acc:.3f}")
    else:
        raise ValueError("mode must be 'bptt', 'tbptt', or 'three_factor'.")

    plot_curves(history, title=f"NeuroGym DMS — {mode} ({feedback if mode=='three_factor' else ''})")
    return history

# ------------------------------
# 6) Example invocations (comment out when importing)
# ------------------------------
if __name__ == "__main__":
    # Sequential MNIST with three-factor rule (symmetric feedback)
    #run_seqmnist(mode='three_factor', feedback='symmetric', hidden_size=256, epochs=20, batch_size=64, dt=1.0)
    run_seqmnist(mode='three_factor',
             feedback='symmetric',
             hidden_size=256,
             epochs=80,
             batch_size=64,
             dt=1.0)  # τ=1000 ⇒ α=0.001

    # Same, but K=1 TBPTT (our hidden.detach() trick)
    #run_seqmnist(mode='tbptt', K=1, hidden_size=256, epochs=5, batch_size=64, dt=1.0)

    # NeuroGym DMS with three-factor rule (requires `pip install neurogym`)
    '''
    if ngym is not None:
        #run_neurogym_dms(mode='three_factor', feedback='symmetric',
        #                 hidden_size=256, epochs=10, batch_size=64, dt=100, seq_len=100, n_batches=300)
        run_neurogym_dms(mode='three_factor',
                 feedback='symmetric',
                 hidden_size=256,
                 epochs=10,
                 batch_size=64,
                 env_dt=100, rnn_dt=20,        # keep env step at 100 ms
                 seq_len=100,
                 n_batches=300) # with τ=1000 above → α≈0.1
    '''