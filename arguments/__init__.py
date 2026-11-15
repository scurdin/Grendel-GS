#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, Namespace
import sys
import os
from gaussian_renderer.distribution_config import init_image_distribution_config
import utils.general_utils as utils
import diff_gaussian_rasterization


class GroupParams:
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument(
                        "--" + key, ("-" + key[0:1]), default=value, action="store_true"
                    )
                else:
                    group.add_argument(
                        "--" + key, ("-" + key[0:1]), default=value, type=t
                    )
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                elif t == list:
                    type_to_use = int
                    if len(value) > 0:
                        type_to_use = type(value[0])
                    group.add_argument(
                        "--" + key, default=value, nargs="+", type=type_to_use
                    )
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group


class AuxiliaryParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.debug_from = -1
        self.detect_anomaly = False
        self.test_iterations = [7_000, 30_000]
        self.save_iterations = [7_000, 30_000]
        self.quiet = False
        self.checkpoint_iterations = []
        self.start_checkpoint = ""
        self.fresh_optimizer = False  # don't restore Adam's state from start_checkpoint
        self.auto_start_checkpoint = False
        self.log_folder = "/tmp/gaussian_splatting"
        self.log_interval = 250
        self.llffhold = 8
        self.seed = 0  # RNG seed (init, camera order); vary for repeated runs
        # score every test view at each evaluation (last batch padded) instead
        # of a random multiple-of-bsz subset (16 of Rubble's 21 at bsz 16)
        self.eval_all_test_views = False
        self.backend = "default" # "default", "gsplat", "fast"
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        return g


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = "/tmp/gaussian_splatting"
        self._images = "images"
        self._white_background = False
        self.eval = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.lr_scale_loss = 1.0
        self.lr_scale_pos_and_scale = 1.0
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        self.densify_memory_limit_percentage = 0.9
        self.disable_auto_densification = False
        self.opacity_reset_until_iter = -1
        self.random_background = False
        self.min_opacity = 0.005
        # Release PyTorch's cached GPU memory (torch.cuda.empty_cache) after
        # each densification step, as Grendel does; always on for the default
        # and gsplat backends. On Rubble with the fast backend the releases
        # and re-allocations cost 1.7x in the densification phase (jobs
        # 5113748, 5113749), without effect on quality.
        self.densify_empty_cache = False
        # Final Gaussian count (fast backend). 0: Grendel's gradient threshold.
        # Otherwise densification adds the top-scoring Gaussians to follow a
        # count schedule (budget_schedule) up to this budget at densify_until_iter.
        self.budget = 0.0
        # "linear" or "taming" (Eq. 2, concave): on Rubble at 32M, linear 27.74
        # test PSNR, taming 27.21, threshold rule 27.56 (jobs 5078276, 5078033, 5078032)
        self.budget_schedule = "linear"
        # fast backend: Adam only on Gaussians with a tile this step
        self.sparse_adam = False
        self.lr_scale_mode = "sqrt"  # can be "linear", "sqrt", or "accumu"
        # How Adam betas are adjusted for bsz in "sqrt" mode: "pow" (beta**bsz, main)
        # or "linear" (max(0.5, 1 - (1 - beta) * bsz), the rule on the neurips
        # branch used for the paper's experiments).
        self.adam_betas_mode = "pow"
        super().__init__(parser, "Optimization Parameters")


class DistributionParams(ParamGroup):
    def __init__(self, parser):
        # Distribution for pixel-wise workloads.
        self.image_distribution = True
        self.image_distribution_mode = "final"
        self.heuristic_decay = 0.0
        self.no_heuristics_update = False
        self.border_divpos_coeff = 1.0
        # Image split for the fast backend: "pairs" balances this step's
        # Gaussian-tile pairs per tile row (plus balance_tile_cost per tile,
        # in units of pairs, for per-pixel work); "uniform" splits rows evenly.
        self.balance = "pairs"
        self.balance_tile_cost = 100.0
        # Move a split point to an image border if that changes its GPU's
        # share of the cost by at most this fraction (0: only within 1 row).
        self.balance_snap = 0.0
        # Rasterizer tile size of the fast backend (16 or 8; the split stays on
        # 16-pixel rows).
        self.raster_tile = 16
        # Ablations of the fast backend, each back to its baseline:
        # 3-sigma square bounds (gsplat), per-lane gradient atomics in the
        # raster backward (3DGS), PyTorch SSIM (Grendel), foreach Adam.
        # fast_raster gsplat: gsplat's rasterizer instead of the warp-autonomous
        # one; needed for fast_raster_bwd and raster_tile 8. fast_sort keys64:
        # one sort of 64-bit (camera, tile, depth) keys. fast_route separate:
        # payload cat, row gathers and two all-to-alls. fast_sh_bwd pair: SH
        # backward with a thread per pair. fast_ssim fused: per-band fused SSIM
        # and PyTorch L1 instead of one L1 + SSIM kernel pair over all bands.
        self.fast_raster = "warp"  # "warp" (csrc/raster.cu), "gsplat", "yang"
        # Pixels per thread of the warp rasterizer, forward and backward
        # separately: "auto" picks 1 on few tiles per SM (see fast.py), else 2.
        self.fast_raster_pix = "auto"  # "auto", "1", "2", "4"
        # Per-warp ellipse cull of the warp rasterizer: "on", "off" (ablation)
        self.fast_raster_cull = "on"
        # fast_raster yang: block-batched rasterizer with warp-level bbox culling
        # (Yang et al. 2026, csrc/raster_yang.cu): entries per shared batch,
        # cull "bbox" (paper) or "ellipse" (raster.cu's test), backward
        # reduction "warp" (gsplat's per-value sums) or "pair" (raster.cu's).
        self.yang_batch = 192
        self.yang_cull = "bbox"
        self.yang_reduce = "warp"
        self.fast_sort = "presort"  # "presort" (depth, then 32-bit tile keys), "keys64"
        self.fast_route = "fused"  # "fused" (gather into the send buffer), "separate"
        self.fast_sh_bwd = "coalesced"  # "coalesced" (16 threads per pair), "pair"
        self.fast_bounds = "tight"  # "tight", "3sigma"
        self.fast_raster_bwd = "gsplat"  # "gsplat", "lane"
        self.fast_ssim = "band"  # "band", "fused", "torch"
        self.fast_adam = "fused"  # "fused", "foreach"
        self.adjust_strategy_warmp_iterations = -1
        self.save_strategy_history = False

        # Distribution for 3DGS-wise workloads.
        self.gaussians_distribution = True
        self.redistribute_gaussians_mode = "random_redistribute"  # "no_redistribute"
        self.redistribute_gaussians_frequency = (
            10  # redistribution frequency for 3DGS storage location.
        )
        self.redistribute_gaussians_threshold = (
            1.1  # threshold to apply redistribution for 3DGS storage location
        )
        self.sync_grad_mode = "dense"  # "dense", "sparse", "fused_dense", "fused_sparse" gradient synchronization. Only use when gaussians_distribution is False.
        self.grad_normalization_mode = "none"  # "divide_by_visible_count", "square_multiply_by_visible_count", "multiply_by_visible_count", "none" gradient normalization mode.

        # Dataset and Model save
        self.bsz = 1  # batch size.
        self.distributed_dataset_storage = True  # if True, we store dataset only on rank 0 and broadcast to other ranks.
        self.distributed_save = True
        self.local_sampling = False
        self.preload_dataset_to_gpu = (
            False  # By default, we do not preload dataset to GPU.
        )
        self.preload_dataset_to_gpu_threshold = (
            10  # unit is GB, by default 10GB memory limit for dataset.
        )
        self.multiprocesses_image_loading = True
        self.num_train_cameras = -1
        self.num_test_cameras = -1

        super().__init__(parser, "Distribution Parameters")


class BenchmarkParams(ParamGroup):
    def __init__(self, parser):
        self.enable_timer = False  # Log running time from python side.
        self.end2end_time = True  # Log end2end training time.
        self.zhx_time = False  # Log running time from gpu side.
        self.check_gpu_memory = False  # check gpu memory usage.
        self.check_cpu_memory = False  # check cpu memory usage.
        self.log_memory_summary = False

        super().__init__(parser, "Benchmark Parameters")


class DebugParams(ParamGroup):
    def __init__(self, parser):
        self.zhx_debug = False  # log debug information that zhx needs.
        self.stop_update_param = (
            False  # stop updating parameters. No optimizer.step() will be called.
        )
        self.time_image_loading = False  # Log image loading time.

        self.nsys_profile = False  # profile with nsys.
        # With nsys_profile: cudaProfilerStart at the step containing this image
        # index and cudaProfilerStop nsys_profile_steps steps later, for
        # `nsys profile --capture-range=cudaProfilerApi`. -1: no capture range.
        self.nsys_profile_from_iter = -1
        self.nsys_profile_steps = 20
        # Write the wall time at the end of every step (after its final
        # cuda.synchronize) to step_times_ws=<W>_rk=0.log.
        self.log_step_times = False
        # Start from a trained model: a point_cloud/iteration_* folder (one
        # point_cloud.ply, or Grendel's point_cloud_rk*_ws*.ply shards). With
        # --disable_auto_densification and --stop_update_param the model stays
        # fixed, for profiling the renderer on someone else's model.
        self.init_ply_folder = ""
        # Write per camera: Gaussian-tile pairs (sum of n_render) and Gaussian-
        # pixel steps (sum of n_contrib) to render_work_ws=<W>_rk=<R>.log.
        # With --backend gsplat (1 GPU only): pairs only, steps written as -1.
        self.log_render_work = False
        self.drop_initial_3dgs_p = 0.0  # profile with nsys.
        self.drop_duplicate_gaussians_coeff = 1.0

        super().__init__(parser, "Debug Parameters")


def get_combined_args(parser: ArgumentParser, auto_find_cfg_args_path=False):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        if auto_find_cfg_args_path:
            if hasattr(args_cmdline, "load_ply_path"):
                path = args_cmdline.load_ply_path
                while not os.path.exists(
                    os.path.join(path, "cfg_args")
                ) and os.path.exists(path):
                    path = os.path.join(path, "..")
                cfgfilepath = os.path.join(path, "cfg_args")
        else:
            cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)


def print_all_args(args, log_file):
    # print all arguments in a readable format, each argument in a line.
    log_file.write("arguments:\n")
    log_file.write("-" * 30 + "\n")
    for arg in vars(args):
        log_file.write("{}: {}\n".format(arg, getattr(args, arg)))
    log_file.write("-" * 30 + "\n\n")
    log_file.write(
        "world_size: "
        + str(utils.WORLD_SIZE)
        + " rank: "
        + str(utils.GLOBAL_RANK)
        + "; bsz: "
        + str(args.bsz)
        + "\n"
    )

    # Make sure block size match between python and cuda code.
    cuda_block_x, cuda_block_y, one_dim_block_size = (
        diff_gaussian_rasterization._C.get_block_XY()
    )
    utils.set_block_size(cuda_block_x, cuda_block_y, one_dim_block_size)
    log_file.write(
        "cuda_block_x: {}; cuda_block_y: {}; one_dim_block_size: {};\n".format(
            cuda_block_x, cuda_block_y, one_dim_block_size
        )
    )


def find_latest_checkpoint(log_folder):
    checkpoint_folder = os.path.join(log_folder, "checkpoints")
    if os.path.exists(checkpoint_folder):
        all_sub_folders = os.listdir(checkpoint_folder)
        if len(all_sub_folders) > 0:
            all_sub_folders.sort(key=lambda x: int(x), reverse=True)
            return os.path.join(checkpoint_folder, all_sub_folders[0])
    return ""


def init_args(args):

    if args.opacity_reset_until_iter == -1:
        args.opacity_reset_until_iter = args.densify_until_iter + args.bsz

    # Logging are saved with where model is saved.
    args.log_folder = args.model_path

    if args.auto_start_checkpoint:
        args.start_checkpoint = find_latest_checkpoint(args.log_folder)

    if utils.DEFAULT_GROUP.size() == 1:
        args.gaussians_distribution = False
        args.image_distribution = False
        args.image_distribution_mode = ""
        args.distributed_dataset_storage = False
        args.distributed_save = False
        args.local_sampling = False

    if args.preload_dataset_to_gpu:
        args.distributed_dataset_storage = False
        args.local_sampling = False
        # TODO: args.preload_dataset_to_gpu should be independent of args.local_sampling and args.distributed_dataset_storage
        # We can distributedly save dataset and preload every shard to GPU at the same time.

    if args.local_sampling:
        assert args.distributed_dataset_storage, "local_sampling works only when distributed_dataset_storage==True"

    if not args.gaussians_distribution:
        args.distributed_save = False

    # sort test_iterations
    args.test_iterations.sort()
    args.save_iterations.sort()
    if len(args.save_iterations) > 0 and args.iterations not in args.save_iterations:
        args.save_iterations.append(args.iterations)
    args.checkpoint_iterations.sort()

    # Set up global args
    utils.set_args(args)
    # TODO: handle the warning: https://github.com/pytorch/pytorch/blob/bae409388cfc20cce656bf7b671e45aaf81dd1c8/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L1849-L1852
