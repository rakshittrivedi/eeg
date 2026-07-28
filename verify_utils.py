import sys
sys.path.insert(0, 'src')

import torch
import torch.nn as nn
from rl_agent import build_mlp, polyak_update

# ---- build_mlp tests ----
# 1. Standard case: Linear(12,128)->ReLU->Linear(128,64)->ReLU->Linear(64,2)
net = build_mlp(12, 2, [128, 64])
assert isinstance(net, nn.Sequential), 'Should return nn.Sequential'
layers = list(net.children())
assert len(layers) == 5, f'Expected 5 layers, got {len(layers)}'
assert isinstance(layers[0], nn.Linear) and layers[0].in_features == 12  and layers[0].out_features == 128
assert isinstance(layers[1], nn.ReLU)
assert isinstance(layers[2], nn.Linear) and layers[2].in_features == 128 and layers[2].out_features == 64
assert isinstance(layers[3], nn.ReLU)
assert isinstance(layers[4], nn.Linear) and layers[4].in_features == 64  and layers[4].out_features == 2
print('build_mlp standard case: PASS')

# 2. No hidden layers -> single Linear
net2 = build_mlp(8, 3, [])
layers2 = list(net2.children())
assert len(layers2) == 1 and isinstance(layers2[0], nn.Linear)
assert layers2[0].in_features == 8 and layers2[0].out_features == 3
print('build_mlp no hidden layers: PASS')

# 3. Forward pass produces correct output shape
x = torch.randn(5, 12)
out = net(x)
assert out.shape == (5, 2), f'Expected (5,2), got {out.shape}'
print('build_mlp forward pass shape: PASS')

# ---- polyak_update tests ----
target = build_mlp(4, 2, [8])
source = build_mlp(4, 2, [8])

# Record initial params
target_params_before = [p.data.clone() for p in target.parameters()]
source_params = [p.data.clone() for p in source.parameters()]

tau = 0.01
polyak_update(target, source, tau)

for i, (tp_new, tp_old, sp) in enumerate(
    zip(target.parameters(), target_params_before, source_params)
):
    expected = tau * sp + (1.0 - tau) * tp_old
    assert torch.allclose(tp_new.data, expected, atol=1e-6), f'Param {i} mismatch'
print('polyak_update soft update math: PASS')

# tau=1 -> hard copy
polyak_update(target, source, tau=1.0)
for tp, sp in zip(target.parameters(), source.parameters()):
    assert torch.allclose(tp.data, sp.data, atol=1e-6), 'Hard copy failed'
print('polyak_update tau=1.0 hard copy: PASS')

# ValueError for invalid tau
try:
    polyak_update(target, source, tau=1.5)
    print('polyak_update tau=1.5: FAIL (should raise ValueError)')
except ValueError:
    print('polyak_update invalid tau raises ValueError: PASS')

print()
print('All checks passed.')
