"""State-machine tests for the P0-7 grad-NaN/Inf guard (grad_guard.py).

Mirrors the behavior validated in test_monodecoders.ipynb cell 35 and used by
learn_monodecoder.py: unscale -> scan ALL params -> skip step on NaN/Inf ->
scaler.update() without step(); clean steps clip + step + scheduler.
"""

import unittest

import torch
from torch.amp import GradScaler

from foldtree2.src.training.grad_guard import guarded_optimizer_step, scan_bad_grads


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.fc(x)


class _CountingScheduler:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


def _grad(model, value=float(0.5), scaler=None):
    model.zero_grad(set_to_none=True)
    x = torch.ones(1, 4)
    loss = model(x).sum() * value
    if scaler is not None:
        # GradScaler requires the loss to pass through scale() before unscale_.
        scaler.scale(loss).backward()
    else:
        loss.backward()


class GradGuardTests(unittest.TestCase):
    def test_scan_finds_nan_and_inf_with_prefixes(self):
        enc, dec = _Toy(), _Toy()
        _grad(enc)
        _grad(dec)
        self.assertEqual(scan_bad_grads(enc, dec), [])
        dec.fc.bias.grad[0] = float('nan')
        enc.fc.weight.grad[1, 2] = float('inf')
        bad = scan_bad_grads(enc, dec)
        self.assertEqual(len(bad), 2)
        self.assertTrue(any(b.startswith('module0:') for b in bad))
        self.assertTrue(any(b.startswith('module1:') for b in bad))

    def test_clean_step_updates_weights_and_scheduler(self):
        model = _Toy()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        before = model.fc.weight.detach().clone()
        _grad(model)
        sched = _CountingScheduler()
        res = guarded_optimizer_step(opt, modules=(model,), scheduler=sched)
        self.assertFalse(res['bad'])
        self.assertFalse(torch.equal(before, model.fc.weight.detach()))
        self.assertEqual(sched.steps, 1)
        # grads zeroed after the step
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_nan_grad_skips_step_and_keeps_weights(self):
        model = _Toy()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        before = model.fc.weight.detach().clone()
        _grad(model)
        model.fc.weight.grad[0, 0] = float('nan')
        sched = _CountingScheduler()
        res = guarded_optimizer_step(opt, modules=(model,), scheduler=sched)
        self.assertTrue(res['bad'])
        self.assertEqual(len(res['bad_params']), 1)
        self.assertTrue(torch.equal(before, model.fc.weight.detach()))
        self.assertEqual(sched.steps, 0)  # scheduler must not advance on a skipped step
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_inf_grad_with_scaler_skips_and_backs_off_scale(self):
        model = _Toy()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = GradScaler('cpu', enabled=True, init_scale=1024.0)
        before = model.fc.weight.detach().clone()
        _grad(model, scaler=scaler)
        model.fc.weight.grad[0, 0] = float('inf')
        scale_before = scaler.get_scale()
        res = guarded_optimizer_step(opt, scaler=scaler, modules=(model,))
        self.assertTrue(res['bad'])
        self.assertTrue(torch.equal(before, model.fc.weight.detach()))
        self.assertLess(scaler.get_scale(), scale_before)  # update() backed the scale off

    def test_scaler_is_unscaled_exactly_once_per_guarded_step(self):
        # Double unscale_ raises RuntimeError; the guard must own unscaling.
        model = _Toy()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = GradScaler('cpu', enabled=True)
        _grad(model, scaler=scaler)
        res = guarded_optimizer_step(opt, scaler=scaler, modules=(model,))
        self.assertFalse(res['bad'])
        _grad(model, scaler=scaler)
        res = guarded_optimizer_step(opt, scaler=scaler, modules=(model,))
        self.assertFalse(res['bad'])

    def test_bad_step_does_not_double_unscale_on_next_step(self):
        # After a skipped step the next clean step must not hit a stale
        # "already unscaled" state.
        model = _Toy()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = GradScaler('cpu', enabled=True)
        _grad(model, scaler=scaler)
        model.fc.weight.grad[0, 0] = float('nan')
        res = guarded_optimizer_step(opt, scaler=scaler, modules=(model,))
        self.assertTrue(res['bad'])
        _grad(model, scaler=scaler)
        res = guarded_optimizer_step(opt, scaler=scaler, modules=(model,))
        self.assertFalse(res['bad'])


if __name__ == '__main__':
    unittest.main()