import math


def curriculum_t_max(
    step: int,
    max_steps: int,
    schedule_type: str,
    t_start: float,
    anneal_fraction: float,
) -> float:
    """
    Compute the curriculum upper-bound mask ratio t_max at the given step.

    Starts at t_start, anneals to 1.0 by step (anneal_fraction * max_steps),
    then stays at 1.0. schedule_type="none" disables the curriculum (returns 1.0).
    """
    if schedule_type == "none":
        return 1.0

    if max_steps <= 0 or anneal_fraction <= 0.0:
        return 1.0

    progress = step / max_steps
    sp = min(1.0, progress / anneal_fraction)

    if schedule_type == "linear":
        t_max = t_start + (1.0 - t_start) * sp
    elif schedule_type == "cosine":
        t_max = t_start + (1.0 - t_start) * 0.5 * (1.0 - math.cos(math.pi * sp))
    else:
        raise ValueError(
            f"Unknown curriculum schedule_type: {schedule_type!r}. "
            f"Expected one of: none, linear, cosine."
        )

    return float(max(t_start, min(1.0, t_max)))
