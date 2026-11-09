"""Score a saved model on every test view, one PSNR per view, in a fixed order.

Takes train.py's arguments; the model comes from --init_ply_folder (the
per-rank point_cloud_rk*_ws*.ply of a run, same world size). Renders with
--backend fast exactly as in-training evaluation (train_internal.training_report).
Writes <model_path>/per_view_test.csv and, since in-training evaluation used a
random subset of bsz * floor(views / bsz) views, the distribution of that
subset mean over all subsets of that size.

    torchrun --nproc-per-node=4 profiling/eval_ply.py -s DATA --llffhold 83 \
        --eval --bsz 16 --backend fast --model_path OUT --init_ply_folder PLYDIR
"""

import argparse
import csv
import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils.general_utils as utils  # noqa: E402
from arguments import (  # noqa: E402
    AuxiliaryParams, BenchmarkParams, DebugParams, DistributionParams,
    ModelParams, OptimizationParams, PipelineParams, init_args, print_all_args,
)
from gaussian_renderer import GaussianModel, fast  # noqa: E402
from gaussian_renderer.loss_distribution import load_camera_from_cpu_to_all_gpu_for_eval  # noqa: E402
from gaussian_renderer.workload_division import (  # noqa: E402
    DivisionStrategyHistoryFinal, start_strategy_final,
)
from scene import Scene, SceneDataset  # noqa: E402
from utils import epoch_schedule  # noqa: E402
from utils.general_utils import init_distributed, safe_state  # noqa: E402
from utils.image_utils import psnr  # noqa: E402
from utils.timer import Timer  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    groups = [p(parser) for p in (AuxiliaryParams, ModelParams, OptimizationParams,
              PipelineParams, DistributionParams, BenchmarkParams, DebugParams)]
    epoch_schedule.add_args(parser)
    args = parser.parse_args(sys.argv[1:])
    init_distributed(args)
    init_args(args)
    args = utils.get_args()
    assert args.backend == "fast" and (args.init_ply_folder or args.start_checkpoint)
    if utils.GLOBAL_RANK == 0:
        os.makedirs(args.model_path, exist_ok=True)
    if utils.WORLD_SIZE > 1:
        torch.distributed.barrier(group=utils.DEFAULT_GROUP)
    safe_state(args.quiet, args.seed)
    log_file = open(os.path.join(args.model_path, f"eval_ws={utils.WORLD_SIZE}_rk={utils.GLOBAL_RANK}.log"), "w")
    utils.set_log_file(log_file)
    utils.set_timers(Timer(args))
    print_all_args(args, log_file)

    with torch.no_grad():
        gaussians = GaussianModel(args.sh_degree)
        scene = Scene(args, gaussians)
        if args.start_checkpoint:
            # a training checkpoint (chkpnt_ws=*_rk=*.pth) instead of PLYs;
            # Adam's state is dropped, it is not needed to render
            model_params, it = utils.load_checkpoint(args)
            gaussians.restore(model_params[:10] + (None,) + model_params[11:],
                              groups[2].extract(args))
            del model_params
            log_file.write(f"restored {args.start_checkpoint} at iteration {it}\n")
        gaussians.active_sh_degree = gaussians.max_sh_degree
        cams = scene.getTestCameras()
        n, bsz = len(cams), args.bsz
        # fixed order; the last batch is padded with the first views
        order = list(range(n)) + list(range(bsz - n % bsz if n % bsz else 0))
        dataset = SceneDataset(cams)
        history = DivisionStrategyHistoryFinal(dataset, utils.DEFAULT_GROUP.size(), utils.DEFAULT_GROUP.rank())
        rows = []
        for b in range(0, len(order), bsz):
            idx = order[b:b + bsz]
            batch = [cams[i] for i in idx]
            strategies, gpuid2tasks = start_strategy_final(batch, history)
            load_camera_from_cpu_to_all_gpu_for_eval(batch, strategies, gpuid2tasks)
            images = fast.render_full_images(batch, gaussians, None)
            for k, (i, img, cam) in enumerate(zip(idx, images, batch)):
                if b + k < n:
                    img = torch.clamp(img, 0.0, 1.0)
                    gt = torch.clamp(cam.original_image / 255.0, 0.0, 1.0)
                    rows.append((i, cam.image_name, psnr(img, gt).mean().item()))
                cam.original_image = None

    if utils.GLOBAL_RANK == 0:
        with open(os.path.join(args.model_path, "per_view_test.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "image", "psnr"])
            w.writerows(rows)
        p = torch.tensor([r[2] for r in rows], dtype=torch.float64)
        k = n // bsz * bsz
        subs = torch.tensor([sum(c) / k for c in itertools.combinations(p.tolist(), k)], dtype=torch.float64) if k < n else p.mean()[None]
        q = torch.quantile(subs, torch.tensor([0.0, 0.025, 0.5, 0.975, 1.0], dtype=torch.float64))
        msg = (f"all {n} views: PSNR {p.mean():.4f}\n"
               f"{k}-view subsets ({len(subs)}): min {q[0]:.4f} 2.5% {q[1]:.4f} median {q[2]:.4f} "
               f"97.5% {q[3]:.4f} max {q[4]:.4f}\n"
               "per view: " + " ".join(f"{r[1]}:{r[2]:.2f}" for r in rows))
        print(msg)
        log_file.write(msg + "\n")


if __name__ == "__main__":
    main()
