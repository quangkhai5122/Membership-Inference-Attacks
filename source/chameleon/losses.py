from __future__ import annotations

import torch
import torch.nn.functional as F


def cross_entropy_soft(logits: torch.Tensor, soft_targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    losses = -(soft_targets.detach() * F.log_softmax(logits, dim=1)).sum(dim=1)
    if reduction == "mean":
        return losses.mean()
    if reduction == "sum":
        return losses.sum()
    if reduction == "none":
        return losses
    raise ValueError(f"Unknown reduction: {reduction}")


def relax_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    epoch: int,
    alpha: float = 0.5,
    upper: float = 0.9,
    flatten_only_wrong: bool = False,
) -> torch.Tensor:
    ce_each = F.cross_entropy(logits, targets, reduction="none")
    ce = ce_each.mean()
    if epoch % 2 == 0:
        return torch.abs(ce - alpha)
    if ce > alpha:
        return ce

    probs = F.softmax(logits, dim=1)
    target_conf = probs[torch.arange(targets.size(0), device=targets.device), targets]
    target_conf = target_conf.clamp(min=0.0, max=upper)
    other_conf = (1.0 - target_conf) / (logits.size(1) - 1)
    one_hot = F.one_hot(targets, num_classes=logits.size(1)).float()
    soft_targets = one_hot * target_conf.unsqueeze(1) + (1.0 - one_hot) * other_conf.unsqueeze(1)

    soft_ce_each = cross_entropy_soft(logits, soft_targets, reduction="none")
    if flatten_only_wrong:
        pred = logits.argmax(dim=1)
        wrong = (pred != targets).float()
        return (wrong * soft_ce_each - ce_each).mean()
    return soft_ce_each.mean()


def label_smoothing_loss(logits: torch.Tensor, targets: torch.Tensor, epsilon: float = 0.1) -> torch.Tensor:
    return F.cross_entropy(logits, targets, label_smoothing=epsilon)


def confidence_penalty_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.1) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=1)
    log_probs = F.log_softmax(logits, dim=1)
    neg_entropy = (probs * log_probs).sum(dim=1).mean()
    return ce + alpha * neg_entropy


def mean_cross_entropy(logits_by_view: dict[str, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
    return torch.stack([F.cross_entropy(logits, targets) for logits in logits_by_view.values()]).mean()


def mean_relax_loss(
    logits_by_view: dict[str, torch.Tensor],
    targets: torch.Tensor,
    epoch: int,
    alpha: float,
    upper: float,
    flatten_only_wrong: bool,
) -> torch.Tensor:
    losses = [
        relax_loss(
            logits,
            targets,
            epoch=epoch,
            alpha=alpha,
            upper=upper,
            flatten_only_wrong=flatten_only_wrong,
        )
        for logits in logits_by_view.values()
    ]
    return torch.stack(losses).mean()


def js_divergence_from_logits(logits_by_view: dict[str, torch.Tensor]) -> torch.Tensor:
    probs = torch.stack([F.softmax(logits, dim=1) for logits in logits_by_view.values()], dim=0)
    mean_probs = probs.mean(dim=0).clamp_min(1e-12)
    log_probs = probs.clamp_min(1e-12).log()
    log_mean = mean_probs.log().unsqueeze(0)
    return (probs * (log_probs - log_mean)).sum(dim=-1).mean()


def defense_loss(logits: torch.Tensor, targets: torch.Tensor, defense: str, epoch: int, args) -> torch.Tensor:
    defense = defense.lower()
    if defense in {"no_defense", "none", "vanilla", "dropout"}:
        return F.cross_entropy(logits, targets)
    if defense == "relaxloss":
        return relax_loss(
            logits,
            targets,
            epoch=epoch,
            alpha=args.relax_alpha,
            upper=args.relax_upper,
            flatten_only_wrong=args.relax_flatten_only_wrong,
        )
    if defense == "label_smoothing":
        return label_smoothing_loss(logits, targets, epsilon=args.label_smoothing)
    if defense == "confidence_penalty":
        return confidence_penalty_loss(logits, targets, alpha=args.confidence_penalty)
    raise ValueError(f"Unknown defense: {defense}")
