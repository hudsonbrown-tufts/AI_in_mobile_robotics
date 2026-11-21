"""Check the hand-written numpy backward pass (train_policy.NumpyMLP, used on the UNO Q) against PyTorch.

Same weights, same batch: the loss and every gradient must match PyTorch's
autograd, and one Adam step must move the weights the same way.

    .venv/Scripts/python HW8/route_guide/testing/check_numpy_grad.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train_policy as T  # noqa: E402
import torch  # noqa: E402

K = 9
rng = np.random.default_rng(0)
net = T.NumpyMLP(K, rng)
x = rng.normal(size=(64, T.Fe.N_FEATURES)).astype(np.float32)
y = rng.integers(0, K, 64)
cw = rng.uniform(0.5, 2.0, K).astype(np.float32)

model = T.PolicyNet(K)
lin = [m for m in model.net if isinstance(m, torch.nn.Linear)]
with torch.no_grad():
    for L, (w, b) in zip(lin, net.params):
        L.weight.copy_(torch.tensor(w))
        L.bias.copy_(torch.tensor(b))
loss_t = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw))(model(torch.tensor(x)), torch.tensor(y))
model.zero_grad()
loss_t.backward()

loss_n, grads = net.loss_and_grads(x, y, cw)
print(f"loss: numpy {loss_n:.6f}  torch {loss_t.item():.6f}")
worst = abs(loss_n - loss_t.item())
for i, (L, (gw, gb)) in enumerate(zip(lin, grads)):
    dw = np.abs(gw - L.weight.grad.numpy()).max() / (np.abs(L.weight.grad.numpy()).max() + 1e-12)
    db = np.abs(gb - L.bias.grad.numpy()).max() / (np.abs(L.bias.grad.numpy()).max() + 1e-12)
    print(f"layer {i + 1}: weight grad rel. diff {dw:.1e}, bias grad rel. diff {db:.1e}")
    worst = max(worst, dw, db)

opt = torch.optim.Adam(model.parameters(), lr=T.LR, betas=T.BETAS, eps=T.ADAM_EPS, weight_decay=T.WEIGHT_DECAY)
opt.step()
net.adam_step(grads)
step_diff = max(float(np.abs(L.weight.detach().numpy() - w).max()) for L, (w, _) in zip(lin, net.params))
print(f"after one Adam step: max weight difference {step_diff:.1e}")
worst = max(worst, step_diff)
print("OK" if worst < 1e-4 else "MISMATCH")
sys.exit(0 if worst < 1e-4 else 1)
