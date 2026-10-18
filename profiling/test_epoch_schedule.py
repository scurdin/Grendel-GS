"""CPU test of utils/epoch_schedule.py: `python3 profiling/test_epoch_schedule.py`."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import epoch_schedule  # noqa: E402

RUBBLE_TRAIN = 1657  # Rubble, --eval --llffhold 83


def parse(argv, bsz=16):
    # Grendel's defaults for the affected arguments, then init_args' derived ones
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=30_000)
    p.add_argument("--densify_from_iter", type=int, default=500)
    p.add_argument("--densify_until_iter", type=int, default=15_000)
    p.add_argument("--densification_interval", type=int, default=100)
    p.add_argument("--opacity_reset_interval", type=int, default=3000)
    p.add_argument("--opacity_reset_until_iter", type=int, default=-1)
    p.add_argument("--position_lr_max_steps", type=int, default=30_000)
    p.add_argument("--test_iterations", type=int, nargs="+", default=[7000, 30000])
    p.add_argument("--save_iterations", type=int, nargs="+", default=[7000, 30000])
    p.add_argument("--checkpoint_iterations", type=int, nargs="+", default=[])
    p.add_argument("--bsz", type=int, default=bsz)
    epoch_schedule.add_args(p)
    a = p.parse_args(argv)
    if a.opacity_reset_until_iter == -1:
        a.opacity_reset_until_iter = a.densify_until_iter + a.bsz
    if a.save_iterations and a.iterations not in a.save_iterations:
        a.save_iterations.append(a.iterations)
    return a


EXP7_EPOCHS = (
    "--densify_from_epoch 0.3 --densify_until_epoch 30 "
    "--densification_interval_epochs 0.06 --opacity_reset_interval_epochs 5.4 "
    "--position_lr_epochs 18"
).split()


def test_no_flags_is_identity():
    a = parse([])
    before = dict(vars(a))
    epoch_schedule.resolve(a, RUBBLE_TRAIN)
    assert vars(a) == before, (vars(a), before)


def test_exp7_in_epochs():
    a = parse(EXP7_EPOCHS + "--epochs 120 --test_epochs 30 60 120 --save_epochs 120".split())

    class Opt:  # stands in for op.extract(args)
        iterations = 30_000
        position_lr_max_steps = 30_000

    opt = Opt()
    lines = epoch_schedule.resolve(a, RUBBLE_TRAIN, opt)
    assert a.iterations % 16 == 0 and abs(a.iterations - 120 * RUBBLE_TRAIN) < 16
    # within ~1% of the authors' EXP 7 image counts
    for key, exp7 in [
        ("densify_from_iter", 500),
        ("densify_until_iter", 50_000),
        ("densification_interval", 100),
        ("opacity_reset_interval", 9000),
        ("position_lr_max_steps", 30_000),
    ]:
        assert abs(getattr(a, key) / exp7 - 1) < 0.011, (key, getattr(a, key))
    assert opt.iterations == a.iterations
    assert opt.position_lr_max_steps == a.position_lr_max_steps
    assert a.opacity_reset_until_iter == a.densify_until_iter + 16
    assert a.test_iterations == [49712, 99424, a.iterations]
    assert a.save_iterations.count(a.iterations) == 1
    assert a.iterations in a.save_iterations
    print("\n".join(lines))


def test_prefix():
    # only the length differs between a 60- and a 120-epoch run
    short = parse(EXP7_EPOCHS + ["--epochs", "60"])
    long = parse(EXP7_EPOCHS + ["--epochs", "120"])
    epoch_schedule.resolve(short, RUBBLE_TRAIN)
    epoch_schedule.resolve(long, RUBBLE_TRAIN)
    diff = {k for k in vars(short) if getattr(short, k) != getattr(long, k)}
    assert diff == {"epochs", "iterations", "save_iterations"}, diff


def test_explicit_opacity_reset_until_kept():
    a = parse(["--densify_until_epoch", "30", "--opacity_reset_until_iter", "20000"])
    epoch_schedule.resolve(a, RUBBLE_TRAIN)
    assert a.opacity_reset_until_iter == 20000


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
