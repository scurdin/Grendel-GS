"""Training schedule in epochs (passes over the training views).

Grendel counts iterations in images, so one epoch is len(train cameras)
iterations at any batch size or GPU count. Each --*_epoch(s) flag below,
when given, overrides its image-valued counterpart once the number of
training views is known. Each event has its own flag: the total length is
not coupled to the LR decay or the densification window, so a run of E
epochs is the first E epochs of any longer run with the same flags.

No torch import: usable from other trainers that count images.
"""

# epoch flag -> image-valued argument it sets
SCALARS = {
    "epochs": "iterations",
    "densify_from_epoch": "densify_from_iter",
    "densify_until_epoch": "densify_until_iter",
    "densification_interval_epochs": "densification_interval",
    "opacity_reset_interval_epochs": "opacity_reset_interval",
    "position_lr_epochs": "position_lr_max_steps",
}
LISTS = {
    "test_epochs": "test_iterations",
    "save_epochs": "save_iterations",
    "checkpoint_epochs": "checkpoint_iterations",
}


def add_args(parser):
    group = parser.add_argument_group("Schedule in epochs (override the image counts)")
    for flag in SCALARS:
        group.add_argument("--" + flag, type=float, default=None)
    for flag in LISTS:
        group.add_argument("--" + flag, type=float, nargs="+", default=None)


def resolve(args, n_train, *copies):
    """Write the image counts for the given epoch flags into args and into
    each of copies (e.g. the extracted OptimizationParams) that has the
    attribute. Returns log lines with the effective schedule in both units."""
    old_until = args.densify_until_iter

    def batches(epochs):
        # whole batches: the length, and evaluations or saves at E epochs, all
        # end on the last image of the same batch as an E-epoch run
        return max(1, round(epochs * n_train / args.bsz)) * args.bsz

    images = {}
    for flag, key in SCALARS.items():
        epochs = getattr(args, flag, None)
        if epochs is None:
            continue
        if key == "iterations":
            images[key] = batches(epochs)
        else:
            images[key] = max(1, round(epochs * n_train))
    for flag, key in LISTS.items():
        epochs = getattr(args, flag, None)
        if epochs is not None:
            images[key] = sorted({batches(e) for e in epochs})

    for ns in (args,) + copies:
        for key, value in images.items():
            if hasattr(ns, key):
                setattr(ns, key, list(value) if isinstance(value, list) else value)

    # keep init_args' derived values consistent with the new counts
    if args.opacity_reset_until_iter == old_until + args.bsz:
        args.opacity_reset_until_iter = args.densify_until_iter + args.bsz
    if args.save_iterations and args.iterations not in args.save_iterations:
        args.save_iterations.append(args.iterations)
        args.save_iterations.sort()

    def fmt(n):
        return "{} ({:.2f} ep)".format(n, n / n_train)

    lines = ["schedule: 1 epoch = {} images, bsz {}".format(n_train, args.bsz)]
    for key in list(SCALARS.values()) + ["opacity_reset_until_iter"]:
        tag = " [epochs]" if key in images else ""
        lines.append("  {}: {}{}".format(key, fmt(getattr(args, key)), tag))
    for key in LISTS.values():
        tag = " [epochs]" if key in images else ""
        lines.append(
            "  {}: {}{}".format(key, ", ".join(fmt(n) for n in getattr(args, key)), tag)
        )
    return lines
