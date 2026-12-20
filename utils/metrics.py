"""Pixel metrics from a dataset-wide confusion matrix (rows are ground truth)."""
import torch
from torch.nn.functional import cross_entropy


def metrics(counts):
    tn, fp, fn, tp = counts.flatten().tolist()
    total = tn + fp + fn + tp

    def ratio(a, b):
        return a / b if b else 0.0

    oa = (tn + tp) / total
    chance = ((tn + fp) * (tn + fn) + (fn + tp) * (fp + tp)) / total**2
    return dict(Precision=ratio(tp, tp + fp), Recall=ratio(tp, tp + fn),
                F1=ratio(2 * tp, 2 * tp + fp + fn), IoU=ratio(tp, tp + fp + fn),
                OA=oa, Kappa=ratio(oa - chance, 1 - chance))


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    counts = torch.zeros(4, device=device, dtype=torch.long)
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            a, b, mask = [tensor.to(device, non_blocking=True) for tensor in batch]
            output = model(a, b)
            main = output[0] if isinstance(output, tuple) else output
            loss = cross_entropy(main, mask)
            if isinstance(output, tuple):
                for auxiliary in output[1:]:
                    loss = loss + 0.2 * cross_entropy(auxiliary, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            counts += torch.bincount((2 * mask + main.argmax(1)).flatten(), minlength=4)
            total_loss += loss.item() * len(a)
    return dict(loss=total_loss / len(loader.dataset), **metrics(counts))
