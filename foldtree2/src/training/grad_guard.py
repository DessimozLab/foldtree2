"""Grad-NaN/Inf guard for optimizer steps (P0-7, shared by learn_monodecoder.py).

Mirrors the state machine validated in test_monodecoders.ipynb cell 35:

* unscale once per step (when a GradScaler is active) so the scan sees
  TRUE-magnitude gradients,
* scan ALL params of ALL given modules for NaN/Inf BEFORE clipping
  (clipping can mask inf: inf*0 -> 0; nan*0 stays nan),
* on a bad step: discard accumulated grads, skip optimizer.step(), but still
  call scaler.update() so the scale backs off (GradScaler tracks inf but NOT
  nan, so nan grads must never reach step()),
* on a clean step: clip, step, update, zero grads, step a step-mode scheduler.
"""

import torch


def scan_bad_grads(*modules):
    """Return prefixed names of params whose grad contains NaN or Inf."""
    bad = []
    for mi, module in enumerate(modules):
        for pname, p in module.named_parameters():
            if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                bad.append(f'module{mi}:{pname}')
    return bad


def guarded_optimizer_step(optimizer, *, scaler=None, clip=True, max_norm=1.0,
                           modules=(), scheduler=None, label=''):
    """One gradient-accumulation slot's optimizer step, guarded against NaN/Inf.

    ``scaler`` is the GradScaler when mixed precision with an active scaler is
    in use, else None. ``scheduler`` should only be passed for step-mode
    schedulers (it is stepped only on clean steps).

    Returns dict:
        bad (bool): whether the step was skipped due to NaN/Inf grads.
        bad_params (list[str]): offending param names (empty when clean).
    """
    if scaler is not None:
        scaler.unscale_(optimizer)
    bad_params = scan_bad_grads(*modules)
    if bad_params:
        print(f'NaN/Inf GRADIENTS at {label}: {len(bad_params)} param(s), '
              f'first: {bad_params[0]}. Discarding accumulated grads, skipping this optimizer step.')
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            # update() without step(): resets the scaler state machine; any inf
            # recorded by unscale_ backs the scale off (nan is not tracked).
            scaler.update()
        return {'bad': True, 'bad_params': bad_params}
    if clip:
        for module in modules:
            torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm=max_norm)
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if scheduler is not None:
        scheduler.step()
    return {'bad': False, 'bad_params': []}