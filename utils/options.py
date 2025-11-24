# import argparse
# from prune.registry import registry, auto_discover_methods

# def parse_args():
#     auto_discover_methods()  # Make sure registry is populated
#     available_methods = registry.list_methods()
#     parser = argparse.ArgumentParser()

#     parser.add_argument("model_path", type=str, help="Path to the Mamba model to load")
#     parser.add_argument(
#         "dataset",
#         type=str,
#         choices=["wikitext2", "ptb", "c4"],
#         help="Dataset for calibration and evaluation",
#     )
#     parser.add_argument(
#         "--seed", type=int, default=0, help="Seed for calibration sampling"
#     )
#     parser.add_argument(
#         "--nsamples", type=int, default=128, help="Number of calibration samples"
#     )
#     parser.add_argument(
#         "--percdamp",
#         type=float,
#         default=0.01,
#         help="Percentage of the average Hessian diagonal for dampening",
#     )
#     parser.add_argument("--sparsity", type=float, default=0, help="Target sparsity")
#     parser.add_argument(
#     "--stability_threshold",
#     type=float,
#     default=0.85,
#     help="Jaccard threshold for first-stable-timestep method (default: 0.85)"
# )
#     parser.add_argument("--prunen", type=int, default=0, help="N for N:M pruning")
#     parser.add_argument("--prunem", type=int, default=0, help="M for N:M pruning")
#     parser.add_argument(
#         "--blocksize",
#         type=int,
#         default=128,
#         help="Blocksize for adaptive mask selection",
#     )
#     parser.add_argument(
#         "--minlayer", type=int, default=-1, help="Prune all layers with id >= this"
#     )
#     parser.add_argument(
#         "--maxlayer", type=int, default=1000, help="Prune all layers with id < this"
#     )
#     parser.add_argument(
#         "--save", type=str, default="", help="Path to save the pruned model"
#     )
#     parser.add_argument("--log_wandb", action="store_true", help="Log metrics to wandb")
#     parser.add_argument("--log_file", type=str, default="logs/H_trace.log")
#     parser.add_argument("--experiment_name", type=str, default="test_logging")
#     parser.add_argument("--to_console", type=bool, default=False, help="Log to console")
#     parser.add_argument(
#         "--target_modules",
#         nargs="+",
#         default=["nn.Linear", "nn.Conv1d"],
#         help="List of module types to prune, e.g. Linear Conv1d",
#     )
#     parser.add_argument("--prune_layers", type=bool, default=False, help="Prune layers")
#     parser.add_argument("--prune_A", type=bool, default=False, help="Prune A")
#     # parser.add_argument(
#     #     "--method",
#     #     type=str,
#     #     choices=[
#     #         "magnitude",
#     #         "sparsegpt",
#     #         "sparsessm",
#     #         "sparsessm_summation",
#     #         "sparsessm_first_timestep",
#     #         "sparsessm_first_stable",
#     #         "structure_ts",
#     #         "ts_real",
#     #         "ts_semi",
#     #         "mag_semi",
#     #         "structure_mag",
#     #         "gpt_extend",
#     #     ],
#     #     help="Method for pruning",
#     # )
#     parser.add_argument(
#         "--method",
#         type=str,
#         choices=available_methods,
#         default="sparsessm" if "sparsessm" in available_methods else available_methods[0],
#         help="Pruning method to use"
#     )
#     parser.add_argument(
#         "--alpha", type=float, default=0.0, help="width of the varity of pruning ratio"
#     )
#     parser.add_argument(
#         "--base_dir",
#         type=str,
#         default="experiments",
#         help="Base dir of the experiments results",
#     )
#     parser.add_argument(
#         "--module", type=str, default="None", help="choose which module to prune"
#     )

#     args = parser.parse_args()
#     return args


import argparse
from prune.registry import registry  # Don't call auto_discover here!

def parse_args():
    # Registry is already populated when prune module was imported
    available_methods = registry.list_methods()
    
    # Debug: print methods found
    if not available_methods:
        print("WARNING: No pruning methods discovered!")
        available_methods = ["sparsessm"]  # Fallback
    
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=str, help="Path to the Mamba model to load")
    parser.add_argument(
        "dataset",
        type=str,
        choices=["wikitext2", "ptb", "c4"],
        help="Dataset for calibration and evaluation",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for calibration sampling"
    )
    parser.add_argument(
        "--nsamples", type=int, default=128, help="Number of calibration samples"
    )
    parser.add_argument(
        "--percdamp",
        type=float,
        default=0.01,
        help="Percentage of the average Hessian diagonal for dampening",
    )
    parser.add_argument("--sparsity", type=float, default=0, help="Target sparsity")
    parser.add_argument(
        "--stability_threshold",
        type=float,
        default=0.85,
        help="Jaccard threshold for stability detection (default: 0.85)"
    )
    parser.add_argument("--prunen", type=int, default=0, help="N for N:M pruning")
    parser.add_argument("--prunem", type=int, default=0, help="M for N:M pruning")
    parser.add_argument(
        "--blocksize",
        type=int,
        default=128,
        help="Blocksize for adaptive mask selection",
    )
    parser.add_argument(
        "--minlayer", type=int, default=-1, help="Prune all layers with id >= this"
    )
    parser.add_argument(
        "--maxlayer", type=int, default=1000, help="Prune all layers with id < this"
    )
    parser.add_argument(
        "--save", type=str, default="", help="Path to save the pruned model"
    )
    parser.add_argument("--log_wandb", action="store_true", help="Log metrics to wandb")
    parser.add_argument("--log_file", type=str, default="logs/H_trace.log")
    parser.add_argument("--experiment_name", type=str, default="test_logging")
    parser.add_argument("--to_console", type=bool, default=False, help="Log to console")
    parser.add_argument(
        "--target_modules",
        nargs="+",
        default=["nn.Linear", "nn.Conv1d"],
        help="List of module types to prune, e.g. Linear Conv1d",
    )
    parser.add_argument("--prune_layers", type=bool, default=False, help="Prune layers")
    parser.add_argument("--prune_A", type=bool, default=False, help="Prune A")
    
    # Combine registry methods with upstream hardcoded methods
    all_methods = list(set(available_methods + [
        "magnitude",
        "sparsegpt",
        "sparsessm",
        "structure_ts",
        "ts_real",
        "ts_semi",
        "mag_semi",
        "structure_mag",
        "gpt_extend",
        "sparsessm_dev",
        "sparsessm_stru_dev",
        "sparsessm_no_ts"
    ]))

    parser.add_argument(
        "--method",
        type=str,
        choices=all_methods,
        default="sparsessm" if "sparsessm" in all_methods else all_methods[0],
        help=f"Pruning method to use. Available: {', '.join(sorted(all_methods))}"
    )
    
    parser.add_argument(
        "--alpha", type=float, default=0.0, help="Width of the variety of pruning ratio"
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default="experiments",
        help="Base dir of the experiments results",
    )
    parser.add_argument(
        "--module", type=str, default="None", help="Choose which module to prune"
    )
    parser.add_argument(
        "--timestep_save_every",
        type=int,
        default=10,
        help="Save masks every N timesteps for timestep analysis (default: 10)"
    )
    parser.add_argument(
        "--do_prune", action="store_true"
    )
    parser.add_argument(
        "--ppl_datasets", nargs="+", default=None
    )
    parser.add_argument(
        "--eval_zero_shot", action="store_true"
    )

    args = parser.parse_args()
    return args