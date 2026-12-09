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

from .densifier_options import list_densifier_options

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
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
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.add_duplicate_input_video = 0
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.extension = ".png"
        self.num_extra_pts = 0
        self.loaded_pth = ""
        self.frame_ratio = 1
        self.dataloader = False
        self.prefilter_var = -1.0
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.env_map_res = 0
        self.env_optimize_until = 1000000000
        self.env_optimize_from = 0
        self.eval_shfs_4d = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.densifiers = "PlainDensifier"
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_t_lr_init = -1.0
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.highfeature_lr = 0.005
        self.lowfeature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        # loss weights
        self.lambda_dssim = 0.2
        self.lambda_opa_mask = 0.0
        self.lambda_rigid = 0.0
        self.lambda_motion = 0.0
        self.lambda_depth = 0.0
        self.lambda_optical_flow = 0.0
        self.lambda_opa_bistable = 0.0
        self.thresh_opa_prune = 0.005
        self.densification_interval = 100


        self.split_on_long_axis = False
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        self.densify_grad_t_threshold = 0.0002 / 40
        self.densify_until_num_points = -1
        self.final_prune_from_iter = -1
        self.prune_st_score_threshold = -1.0
        self.sh_increase_start = 5000
        self.sh_increase_interval = 1000
        # FastGS parameters
        self.use_fastgs_densification = False
        self.fastgs_mult = 0.5
        self.fastgs_loss_thresh = 0.1
        self.densify_grad_abs_threshold = 0.0012
        self.fastgs_importance_threshold = 5
        self.fastgs_final_prune_from_iter = -1
        self.fastgs_final_prune_interval = 3000
        self.fastgs_final_prune_until_iter = 30000
        self.fastgs_final_prune_min_opacity = 0.1
        self.fastgs_final_num_sample_cams = 10
        self.fastgs_num_sample_cams = 10
        self.fastgs_densify_repeat_count = 3
        # LFF densification parameters (EFA-GS style)
        self.use_lff_densification = False
        self.lff_split_multiplier = 2.0
        self.lff_num_split_samples = 1
        self.lff_scaling_multiplier_max = 1.5
        self.lff_scaling_multiplier_min = 1.0
        self.lff_training_percent_powered = 0.0
        self.lff_splitting_ub = 1.0
        self.lff_splitting_lb = 0.5
        self.lff_tolerance = 1e-5
        self.lff_diffscale = False

        # densifier options - 
        for option, _default in list_densifier_options().items():
            if not hasattr(self, option):
                setattr(self, option, None)

        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser,cmdlne_string = None):
    if cmdlne_string is None:
        cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    print(parser)
    args_cmdline = parser.parse_args(cmdlne_string)
    print("GOtcha")

    try:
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
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
