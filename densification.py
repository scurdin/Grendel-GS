import torch
import utils.general_utils as utils


def densification(iteration, scene, gaussians, batched_screenspace_pkg):
    args = utils.get_args()
    timers = utils.get_timers()
    log_file = utils.get_log_file()

    # Densification
    if not args.disable_auto_densification and iteration <= args.densify_until_iter:
        # Keep track of max radii in image-space for pruning
        timers.start("densification")

        timers.start("densification_update_stats")
        for radii, visibility_filter, screenspace_mean2D in zip(
            batched_screenspace_pkg["batched_locally_preprocessed_radii"],
            batched_screenspace_pkg["batched_locally_preprocessed_visibility_filter"],
            batched_screenspace_pkg["batched_locally_preprocessed_mean2D"],
        ):
            gaussians.max_radii2D[visibility_filter] = torch.max(
                gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
            )
            gaussians.add_densification_stats(screenspace_mean2D, visibility_filter)
        timers.stop("densification_update_stats")

        if iteration > args.densify_from_iter and utils.check_update_at_this_iter(
            iteration, args.bsz, args.densification_interval, 0
        ):
            assert (
                args.stop_update_param == False
            ), "stop_update_param must be false for densification; because it is a flag for debugging."
            # utils.print_rank_0("iteration: {}, bsz: {}, update_interval: {}, update_residual: {}".format(iteration, args.bsz, args.densification_interval, 0))

            timers.start("densify_and_prune")
            size_threshold = 20 if iteration > args.opacity_reset_interval else None
            gaussians.densify_and_prune(
                args.densify_grad_threshold,
                args.min_opacity,
                scene.cameras_extent,
                size_threshold,
            )
            timers.stop("densify_and_prune")

            # redistribute after densify_and_prune, because we have new gaussians to distribute evenly.
            if utils.get_denfify_iter() % args.redistribute_gaussians_frequency == 0:
                num_3dgs_before_redistribute = gaussians.get_xyz.shape[0]
                timers.start("redistribute_gaussians")
                gaussians.redistribute_gaussians()
                timers.stop("redistribute_gaussians")
                num_3dgs_after_redistribute = gaussians.get_xyz.shape[0]

                log_file.write(
                    "iteration[{},{}) redistribute. Now num of 3dgs before redistribute: {}. Now num of 3dgs after redistribute: {}. \n".format(
                        iteration,
                        iteration + args.bsz,
                        num_3dgs_before_redistribute,
                        num_3dgs_after_redistribute,
                    )
                )

            utils.check_memory_usage(
                log_file, args, iteration, gaussians, before_densification_stop=True
            )

            utils.inc_densify_iter()

        if (
            utils.check_update_at_this_iter(
                iteration, args.bsz, args.opacity_reset_interval, 0
            )
            and iteration + args.bsz <= args.opacity_reset_until_iter
        ):
            timers.start("reset_opacity")
            gaussians.reset_opacity()
            timers.stop("reset_opacity")

        timers.stop("densification")
    else:
        if iteration > args.densify_from_iter and utils.check_update_at_this_iter(
            iteration, args.bsz, args.densification_interval, 0
        ):
            utils.check_memory_usage(
                log_file, args, iteration, gaussians, before_densification_stop=False
            )


def gsplat_densification(iteration, scene, gaussians, batched_screenspace_pkg):
    args = utils.get_args()
    timers = utils.get_timers()
    log_file = utils.get_log_file()

    # Densification
    if not args.disable_auto_densification and iteration <= args.densify_until_iter:
        # Keep track of max radii in image-space for pruning
        timers.start("densification")

        timers.start("densification_update_stats")
        image_width = batched_screenspace_pkg["image_width"]
        image_height = batched_screenspace_pkg["image_height"]
        batched_screenspace_mean2D_grad = batched_screenspace_pkg[
            "batched_locally_preprocessed_mean2D"
        ].grad
        for i, (radii, visibility_filter) in enumerate(
            zip(
                batched_screenspace_pkg["batched_locally_preprocessed_radii"],
                batched_screenspace_pkg[
                    "batched_locally_preprocessed_visibility_filter"
                ],
            )
        ):
            gaussians.max_radii2D[visibility_filter] = torch.max(
                gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
            )
            gaussians.gsplat_add_densification_stats(
                batched_screenspace_mean2D_grad[i],
                visibility_filter,
                image_width,
                image_height,
            )
        timers.stop("densification_update_stats")

        if iteration > args.densify_from_iter and utils.check_update_at_this_iter(
            iteration, args.bsz, args.densification_interval, 0
        ):
            assert (
                args.stop_update_param == False
            ), "stop_update_param must be false for densification; because it is a flag for debugging."
            # utils.print_rank_0("iteration: {}, bsz: {}, update_interval: {}, update_residual: {}".format(iteration, args.bsz, args.densification_interval, 0))

            timers.start("densify_and_prune")
            size_threshold = 20 if iteration > args.opacity_reset_interval else None
            gaussians.densify_and_prune(
                args.densify_grad_threshold,
                args.min_opacity,
                scene.cameras_extent,
                size_threshold,
            )
            timers.stop("densify_and_prune")

            # redistribute after densify_and_prune, because we have new gaussians to distribute evenly.
            if utils.get_denfify_iter() % args.redistribute_gaussians_frequency == 0:
                num_3dgs_before_redistribute = gaussians.get_xyz.shape[0]
                timers.start("redistribute_gaussians")
                gaussians.redistribute_gaussians()
                timers.stop("redistribute_gaussians")
                num_3dgs_after_redistribute = gaussians.get_xyz.shape[0]

                log_file.write(
                    "iteration[{},{}) redistribute. Now num of 3dgs before redistribute: {}. Now num of 3dgs after redistribute: {}. \n".format(
                        iteration,
                        iteration + args.bsz,
                        num_3dgs_before_redistribute,
                        num_3dgs_after_redistribute,
                    )
                )

            utils.check_memory_usage(
                log_file, args, iteration, gaussians, before_densification_stop=True
            )

            utils.inc_densify_iter()

        if (
            utils.check_update_at_this_iter(
                iteration, args.bsz, args.opacity_reset_interval, 0
            )
            and iteration + args.bsz <= args.opacity_reset_until_iter
        ):
            timers.start("reset_opacity")
            gaussians.reset_opacity()
            timers.stop("reset_opacity")

        timers.stop("densification")
    else:
        if iteration > args.densify_from_iter and utils.check_update_at_this_iter(
            iteration, args.bsz, args.densification_interval, 0
        ):
            utils.check_memory_usage(
                log_file, args, iteration, gaussians, before_densification_stop=False
            )


def budget_target(iteration, gaussians):
    """Target total count at this densification step, from the count at the
    first step to --budget at the last step before --densify_until_iter:
    linear, or taming-3dgs's Eq. 2 (concave quadratic, front-loaded). With
    the plain gradient score, Eq. 2 over-densifies early (Rubble: 1.4x the
    threshold rule's count at 7k images, 1 dB lower PSNR, 0.35 dB lower at
    the end); linear ends level with the threshold rule."""
    args = utils.get_args()
    if getattr(gaussians, "budget_start_count", None) is None:
        n = torch.tensor([gaussians.get_xyz.shape[0]], device="cuda", dtype=torch.int64)
        group = gaussians.group_for_redistribution()
        if group.size() > 1:
            torch.distributed.all_reduce(n, group=group)
        gaussians.budget_start_count = n.item()
    n0 = gaussians.budget_start_count
    span = max(1, args.densify_until_iter - args.densify_from_iter)
    x = min(1.0, max(0.0, (iteration - args.densify_from_iter) / span))
    if iteration + args.densification_interval > args.densify_until_iter:
        x = 1.0
    if args.budget_schedule == "linear":
        return n0 + (args.budget - n0) * x
    return n0 + (args.budget - n0) * (2 * x - x * x)


def fast_densification(iteration, scene, gaussians, pkg):
    """Densification for the fast backend: statistics from the packed pairs,
    then Grendel's threshold rule, or the budget rule if --budget is set."""
    from gaussian_renderer import fast

    args = utils.get_args()
    timers = utils.get_timers()
    log_file = utils.get_log_file()
    if args.disable_auto_densification or iteration > args.densify_until_iter:
        return

    timers.start("densification")
    timers.start("densification_update_stats")
    fast.add_densification_stats(gaussians, pkg)
    timers.stop("densification_update_stats")

    if iteration > args.densify_from_iter and utils.check_update_at_this_iter(
        iteration, args.bsz, args.densification_interval, 0
    ):
        timers.start("densify_and_prune")
        size_threshold = 20 if iteration > args.opacity_reset_interval else None
        if args.budget > 0:
            gaussians.densify_and_prune_budget(
                budget_target(iteration, gaussians),
                args.min_opacity,
                scene.cameras_extent,
                size_threshold,
            )
        else:
            gaussians.densify_and_prune(
                args.densify_grad_threshold,
                args.min_opacity,
                scene.cameras_extent,
                size_threshold,
            )
        timers.stop("densify_and_prune")

        if utils.get_denfify_iter() % args.redistribute_gaussians_frequency == 0:
            n_before = gaussians.get_xyz.shape[0]
            timers.start("redistribute_gaussians")
            gaussians.redistribute_gaussians()
            timers.stop("redistribute_gaussians")
            log_file.write(
                "iteration[{},{}) redistribute. Now num of 3dgs before redistribute: {}. Now num of 3dgs after redistribute: {}. \n".format(
                    iteration, iteration + args.bsz, n_before, gaussians.get_xyz.shape[0]
                )
            )
        utils.check_memory_usage(
            log_file, args, iteration, gaussians, before_densification_stop=True
        )
        utils.inc_densify_iter()

    if (
        utils.check_update_at_this_iter(iteration, args.bsz, args.opacity_reset_interval, 0)
        and iteration + args.bsz <= args.opacity_reset_until_iter
    ):
        timers.start("reset_opacity")
        gaussians.reset_opacity()
        timers.stop("reset_opacity")
    timers.stop("densification")
