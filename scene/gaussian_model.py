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

import gc

import torch
import numpy as np
from utils.general_utils import (
    inverse_sigmoid,
    get_expon_lr_func,
    build_rotation,
    build_rotation_4d,
    build_scaling_rotation_4d,
)
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from utils.sh_utils import sh_channels_4d

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L.transpose(1, 2) @ L
            symm = strip_symmetric(actual_covariance)
            return symm

        def build_covariance_from_scaling_rotation_4d(
            scaling, scaling_modifier, rotation_l, rotation_r, dt=0.0
        ):
            L = build_scaling_rotation_4d(
                scaling_modifier * scaling, rotation_l, rotation_r
            )
            actual_covariance = L @ L.transpose(1, 2)
            cov_11 = actual_covariance[:, :3, :3]
            cov_12 = actual_covariance[:, 0:3, 3:4]
            cov_t = actual_covariance[:, 3:4, 3:4]
            current_covariance = cov_11 - cov_12 @ cov_12.transpose(1, 2) / cov_t
            symm = strip_symmetric(current_covariance)
            if dt.shape[1] > 1:
                mean_offset = (cov_12.squeeze(-1) / cov_t.squeeze(-1))[:, None, :] * dt[
                    ..., None
                ]
                mean_offset = mean_offset[..., None]  # [num_pts, num_time, 3, 1]
            else:
                mean_offset = cov_12.squeeze(-1) / cov_t.squeeze(-1) * dt
            return symm, mean_offset.squeeze(-1)

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        if not self.rot_4d:
            self.covariance_activation = build_covariance_from_scaling_rotation
        else:
            self.covariance_activation = build_covariance_from_scaling_rotation_4d

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def __init__(
        self,
        sh_degree: int,
        gaussian_dim: int = 3,
        time_duration: list = [-0.5, 0.5],
        rot_4d: bool = False,
        force_sh_3d: bool = False,
        sh_degree_t: int = 0,
        prefilter_var: float = -1.0,
        optimizer_type="default",
        densifiers=[],
    ):
        # densifiers is a list of densifier objects
        self.training = True
        self.densifiers = densifiers
        self.optimizer_type = optimizer_type
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._filter_timestamps = None
        self._filtered_params=None
        self._filtered_leaf_tensors = None
        self._filtered_visibility = None

        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._visible_range = torch.empty(0,device="cuda")
        self.tmp_radii = None
        self.optimizer = None
        self.shoptimizer = None

        self.percent_dense = 0
        self.spatial_lr_scale = 0

        self.gaussian_dim = gaussian_dim
        self._t = torch.empty(0)
        self._scaling_t = torch.empty(0)
        self.time_duration = time_duration
        self.rot_4d = rot_4d
        self._rotation_r = torch.empty(0)
        self.force_sh_3d = force_sh_3d
        if self.rot_4d or self.force_sh_3d:
            assert self.gaussian_dim == 4
        self.env_map = torch.empty(0)

        self.active_sh_degree_t = 0
        self.max_sh_degree_t = sh_degree_t

        self.prefilter_var = prefilter_var

        self.setup_functions()

    def _make_save_or_restore_calls(self, fn_to_call, argument_in):
        # save as a dict so we can handle missing values etc. nicely
        all_vars = {}
        vars_to_save = [
            "gaussian_dim",
            "active_sh_degree",
            "_xyz",
            "_features_dc",
            "_features_rest",
            "_scaling",
            "_rotation",
            "_opacity",
            "optimizer",
            "shoptimizer",
            "spatial_lr_scale",
        ]
        if self.gaussian_dim == 4:
            vars_to_save += [
                "_t",
                "_scaling_t",
                "_rotation_r",
                "rot_4d",
                "active_sh_degree_t",
            ]

        if argument_in is not None:
            for var_name in vars_to_save:
                if var_name in argument_in:
                    all_vars[var_name] = fn_to_call(
                        self, var_name, argument_in[var_name]
                    )
                else:
                    print(
                        "Missing variable {} in input data for save/restore, skipping.".format(
                            var_name
                        )
                    )
        else:
            for var_name in vars_to_save:
                all_vars[var_name] = fn_to_call(self, var_name, None)

        all_vars["densifier_vars"] = {}
        for densifier in self.densifiers:
            densifier_in_args = {}
            densifier_name = densifier.__class__.__name__
            if (
                argument_in is not None
                and densifier_name in argument_in["densifier_vars"]
            ):
                densifier_in_args = argument_in["densifier_vars"][densifier_name]

            densifier_vars = densifier.get_save_vars(self)
            densifier_out_vars = {}
            densifier_name = densifier.__class__.__name__
            for var_name in densifier_vars:
                if argument_in is not None and var_name in densifier_in_args:
                    densifier_out_vars[var_name] = fn_to_call(
                        densifier, var_name, densifier_in_args[var_name]
                    )
                else:
                    densifier_out_vars[var_name] = fn_to_call(densifier, var_name, None)
            all_vars["densifier_vars"][densifier_name] = densifier_out_vars
        return all_vars

    def restore(self, model_args, training_args):
        # print("DENSIFIER VARS:",model_args["densifier_vars"].keys())
        # for d,vals in model_args["densifier_vars"].items():
        #     print("DENSIFIER {} VARS:".format(d),vals.keys())
        if type(model_args) == tuple:
            print("LOADING OLD MODEL ARGS, display only please!")
            if self.gaussian_dim == 3:
                (
                    self.active_sh_degree,
                    self._xyz,
                    self._features_dc,
                    self._features_rest,
                    self._scaling,
                    self._rotation,
                    self._opacity,
                    self.max_radii2D,
                    xyz_gradient_accum,
                    denom,
                    opt_dict,
                    self.spatial_lr_scale,
                ) = model_args
            elif self.gaussian_dim == 4:
                (
                    self.active_sh_degree,
                    self._xyz,
                    self._features_dc,
                    self._features_rest,
                    self._scaling,
                    self._rotation,
                    self._opacity,
                    self.max_radii2D,
                    xyz_gradient_accum,
                    t_gradient_accum,
                    denom,
                    opt_dict,
                    self.spatial_lr_scale,
                    self._t,
                    self._scaling_t,
                    self._rotation_r,
                    self.rot_4d,
                    self.env_map,
                    self.active_sh_degree_t,
                ) = model_args
            return

        gaussian_dim = model_args["gaussian_dim"]
        if gaussian_dim != self.gaussian_dim:
            raise ValueError(
                f"Gaussian dimension mismatch in load: expected {self.gaussian_dim}, got {gaussian_dim}"
            )

        def restore_fn(self, var_name, in_val):
            if in_val is None:
                print("Missing value in restore:", var_name)
            if isinstance(in_val, torch.Tensor):
                setattr(self, var_name, in_val.cuda())
            elif isinstance(
                getattr(self, var_name,None), torch.optim.Optimizer
            ) and isinstance(in_val, dict):
                return (var_name, in_val)
            elif hasattr(self, var_name):
                setattr(self, var_name, in_val)
            return None

        restore_return_values = self._make_save_or_restore_calls(restore_fn, model_args)
        optimizer_params = [
            x
            for x in restore_return_values.values()
            if x is not None and type(x) == tuple
        ]
        if training_args is not None:
            self.training_setup(training_args, reset_accumulated_gradients=False)
            for densifier in self.densifiers:
                densifier_name = densifier.__class__.__name__
                if densifier_name not in model_args["densifier_vars"]:
                    densifier.training_setup(self, reset_accumulated_gradients=True)
                else:
                    densifier.training_setup(self, reset_accumulated_gradients=False)
            for var_name, optim_dict in optimizer_params:
                if var_name == "optimizer":
                    self.optimizer.load_state_dict(optim_dict)
                elif var_name == "shoptimizer" and self.shoptimizer is not None:
                    self.shoptimizer.load_state_dict(optim_dict)
        else:
            self.training = False
        print("Model restored with {} points.".format(self._xyz.shape))


        

        # l = self._rotation[:1].detach()
        # r = self._rotation_r[:1].detach()
        # s = self.get_scaling_xyzt[:1]

        # M1 = build_scaling_rotation_4d(
        #     s,
        #     l,
        #     r,
        # )

        # M2 = build_rotation_4d(l, r)

        # print(M1[0],M2[0],l,r)
#        assert(False)



        if type(self.spatial_lr_scale) != float:
            self.spatial_lr_scale = float(self.spatial_lr_scale)

        total_params = 0
        for k, v in model_args.items():
            if isinstance(v, torch.Tensor):
                print(k, v.shape,v.device)
                total_params += np.prod(v.shape)
        print("Total number of parameters: ", total_params)
        print(self.get_rotation)

    def capture(self):
        # make sure we're not filtering when we save
        # or else we will lose saved gradients etc.        
        self.clear_filter()

        def save_fn(self, var_name, in_val):
            var = getattr(self, var_name,None)
            if isinstance(var, torch.Tensor):
                return var
            elif isinstance(var, torch.optim.Optimizer):
                print("Saving optimizer state for ", var_name)
                return var.state_dict()
            else:
                return var

        save_data = self._make_save_or_restore_calls(save_fn, None)
        return save_data

    def _get_filtered_tensor(self,name,activation):
        if self._filter_timestamps is None:
            rval = getattr(self, name)
            if activation is not None:
                rval = activation(rval)
            return rval
        
        if name not in self._filtered_params:
            src_tensor = getattr(self, name)
            filtered_tensor = src_tensor.detach()[self._filtered_visibility].contiguous()
            if src_tensor.requires_grad:
                filtered_tensor.requires_grad_(True)
            self._filtered_leaf_tensors[name] = filtered_tensor
            if activation is not None:
                filtered_tensor = activation(filtered_tensor)
            self._filtered_params[name] = filtered_tensor
        
        return self._filtered_params[name]

    @torch.no_grad
    @torch.compile
    def _internal_clear_filter(self):
        if self._filtered_leaf_tensors is not None:
            for k,tensor in self._filtered_leaf_tensors.items():
                target_tensor = getattr(self,k)
                target_tensor[self._filtered_visibility] = tensor
                if target_tensor.requires_grad:
                    if tensor.grad is None:
                        target_tensor.grad = None
                    else:
                        if target_tensor.grad is None:
                            target_tensor.grad = torch.zeros(target_tensor.shape, device=target_tensor.device)
                        target_tensor.grad[self._filtered_visibility] = tensor.grad
                        tensor.grad = None


    def clear_filter(self):
        self._internal_clear_filter()
        if self._filter_timestamps is None:
            return
        self._filter_timestamps = None
        self._filtered_visibility = None
        self._filtered_params = {}
        self._filtered_leaf_tensors = {}

    
    def filter_visible_timestamps(self, timestamps):
        # set filtering on - in this mode:
        # 1) all .get methods return only visible gaussians
        # 2) Optimizers only optimize visible gaussians
        # 3) densification stats are only updated for visible gaussians
        # 4) Changes are passed back to the main gaussian set when clear filter is called
        #    (which is automatically called on save), or when the filter is changed

        timestamps = set(timestamps)
        if self._filter_timestamps != timestamps:
            pass
            # print("Changing timestamp filter from {} to {}".format(self._filter_timestamps, timestamps))            
        else:
            pass
            #print("Timestamp filter unchanged: {}".format(self._filter_timestamps))
            return
        self.clear_filter()

        self._filtered_params = {}
        self._filtered_leaf_tensors ={} 
        if self._visible_range is None or self._visible_range.shape[0] != self._xyz.shape[0]:
            self.update_t_visible_range()

        self._filter_timestamps = timestamps
        self._filtered_visibility = torch.zeros(self._xyz.shape[0], dtype=torch.bool, device=self._xyz.device)
        for timestamp in timestamps:
            self._filtered_visibility = torch.logical_or(self._filtered_visibility, torch.abs(self._t.squeeze(-1) - timestamp) < self._visible_range)
        #print("Visible points:", self._filtered_visibility.sum(), "out of", self._xyz.shape[0])


    @property
    def get_visible_range(self):
        return self._get_filtered_tensor("_visible_range",None)

    @property
    def get_scaling(self):
        return self._get_filtered_tensor( "_scaling",self.scaling_activation)

    @property
    def get_scaling_t(self):
        return self._get_filtered_tensor( "_scaling_t",self.scaling_activation)


    @property
    def get_scaling_xyzt(self):
        return torch.cat([self._get_filtered_tensor( "_scaling",self.scaling_activation), self._get_filtered_tensor( "_scaling_t",self.scaling_activation)], dim=1)

    @property
    def get_rotation(self):
        return self._get_filtered_tensor( "_rotation",self.rotation_activation)

    @property
    def get_rotation_r(self):
        return self._get_filtered_tensor( "_rotation_r",self.rotation_activation)

    @property
    def get_xyz(self):
        return self._get_filtered_tensor( "_xyz",None)

    @property
    def get_t(self):
        return self._get_filtered_tensor( "_t",None)

    @property
    def get_xyzt(self):
        return torch.cat([self._get_filtered_tensor( "_xyz",None), self._get_filtered_tensor( "_t",None)],dim=1)

    @property
    def get_features(self):
        return torch.cat((self.get_sh_features_dc, self.get_sh_features_rest), dim=1)

    @property
    def get_sh_features_dc(self):
        return self._get_filtered_tensor( "_features_dc",None)

    @property
    def get_sh_features_rest(self):
        return self._get_filtered_tensor( "_features_rest",None)

    @property
    def get_opacity(self):
        return self._get_filtered_tensor( "_opacity",self.opacity_activation)

    @property
    def get_max_sh_channels(self):
        if self.gaussian_dim == 3 or self.force_sh_3d:
            return (self.max_sh_degree + 1) ** 2
        elif self.gaussian_dim == 4:
            return (self.max_sh_degree + 1) ** 2 * (self.max_sh_degree_t + 1)

    def get_cov_t(self, scaling_modifier=1):
        if self.rot_4d:
            L = build_scaling_rotation_4d(
                scaling_modifier * self.get_scaling_xyzt,
                self._rotation,
                self._rotation_r,
            )
            actual_covariance = L @ L.transpose(1, 2)
            return actual_covariance[:, 3, 3].unsqueeze(1)
        else:
            return self.get_scaling_t * scaling_modifier

    @torch.no_grad()
    def update_t_visible_range(self, mask=None, scaling_modifier=1):

        def visible_range_calc(src_array,scale,rotation,rotation_r):
            L = build_scaling_rotation_4d(
                scale,
                rotation,
                rotation_r,
            )
            actual_covariance = L @ L.transpose(1, 2)
            cov_t = actual_covariance[:, 3, 3]  # .unsqueeze(1)
            sd_t = torch.sqrt(cov_t)
            # opacity multiplier is 0.05 at this point (1.96)
            # visible_range = 1.96 * sd_t
            # opacity multiplier is 0.01 at this point (2.576 = 99% of contribution)
            visible_range = 2.576 * sd_t
            visible_range = visible_range.detach()
            return visible_range

        if self._visible_range is None or self._visible_range.shape[0] != self._xyz.shape[0]:
            # need to make a full visible range array from 
            # the raw unfiltered data
            # because the master set of gaussians has changed size since last calculation
            scaling = torch.cat([self.scaling_activation(self._scaling), self.scaling_activation(self._scaling_t)], dim=1)
            rotation = self.rotation_activation(self._rotation)
            rotation_r = self.rotation_activation(self._rotation_r)
            self._visible_range = visible_range_calc(self._xyz,scaling,rotation,rotation_r)
            if self._filtered_params is not None and "_visible_range" in self._filtered_params:
                del self._filtered_params["_visible_range"]
        else:
            # we already have a visible range array, so update 
            # even if we are filtered (using get_visible_range to get the filtered data)
            if mask is not None:
                mask = mask.squeeze()
                scale = scaling_modifier * self.get_scaling_xyzt[mask]
                rotation = self.get_rotation[mask]
                rotation_r = self.get_rotation_r[mask]
                self.get_visible_range[mask] = visible_range_calc(self.get_xyz[mask],scale,rotation,rotation_r)
            else:
                scale = scaling_modifier * self.get_scaling_xyzt
                rotation = self._rotation
                rotation_r = self._rotation_r
                self.get_visible_range.copy_(visible_range_calc(self.get_xyz[mask],scale,rotation,rotation_r))






    def get_marginal_t(self, timestamp, scaling_modifier=1):  # Standard
        sigma = self.get_cov_t(scaling_modifier)
        if self.prefilter_var > 0.0:
            sigma += self.prefilter_var
        return torch.exp(
            -0.5 * (self.get_t - timestamp) ** 2 / sigma
        )  # / torch.sqrt(2*torch.pi*sigma)

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(
            self.get_scaling, scaling_modifier, self._rotation
        )

    def get_current_covariance_and_mean_offset(self, scaling_modifier=1, timestamp=0.0):
        return self.covariance_activation(
            self.get_scaling_xyzt,
            scaling_modifier,
            self._rotation,
            self._rotation_r,
            dt=timestamp - self.get_t,
        )

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1
        elif self.max_sh_degree_t and self.active_sh_degree_t < self.max_sh_degree_t:
            self.active_sh_degree_t += 1

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        spatial_lr_scale = float(spatial_lr_scale)
        self.spatial_lr_scale = spatial_lr_scale

        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = (
            torch.zeros((fused_color.shape[0], self.get_max_sh_channels, 3))
            .float()
            .cuda()
        )
        features[:, 0, 0:3] = fused_color

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])
        if pcd.scales is not None:
            if pcd.scales.shape[1] == 1:
                dist2 = torch.clamp(torch.from_numpy(pcd.scales).float().cuda(), 0.0000001,0.1)
                scales = self.scaling_inverse_activation(torch.sqrt(dist2)*2.0)[..., None].repeat(1, 3)
            else:
                # 3d scale provided, just use it
                scales = self.scaling_inverse_activation(torch.from_numpy(pcd.scales).float().cuda())
        else:
            dist2 = torch.clamp_min(
                distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()),
                0.0000001,
            )
            scales = self.scaling_inverse_activation(torch.sqrt(dist2)*2.0)[..., None].repeat(1, 3)

        if pcd.rotations is not None:
            # we've been given a 3d rotation, use it
            rots = torch.from_numpy(pcd.rotations).float().cuda()
            rots = self.rotation_activation(rots)
        else:
            # no 3d rotation by default
            rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
            rots[:, 0] = 1
        if self.gaussian_dim == 4:
            if pcd.times is None:
                fused_times = (
                    torch.rand(fused_point_cloud.shape[0], 1, device="cuda") * 1.2 - 0.1
                ) * (
                    self.time_duration[1] - self.time_duration[0]
                ) + self.time_duration[
                    0
                ]
            else:
                fused_times = torch.from_numpy(pcd.times).cuda().float()
            if pcd.durations is None:
            # dist_t = torch.clamp_min(distCUDA2(fused_times.repeat(1,3)), 1e-10)[...,None]
                dist_t = (
                    torch.zeros_like(fused_times, device="cuda")
                    + (self.time_duration[1] - self.time_duration[0]) / 5
                )
                #            scales_t = torch.log(torch.ones(dist_t.shape[0],device="cuda") * 100.0)
                scales_t = torch.log(torch.sqrt(dist_t))
            else:
                durations = torch.from_numpy(pcd.durations).cuda().float()
                fused_times = fused_times + durations / 2.0
                scales_t = torch.log(durations)
            if self.rot_4d:
                # right rotations must be inverse of second for 4d 
                rots_r = rots.clone()

        opacities = inverse_sigmoid(
            0.1
            * torch.ones(
                (fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"
            )
        )

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(
            features[:, 0:1, 0:3].contiguous().requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            features[:, 1:, 0:3].contiguous().requires_grad_(True)
        )
        self._scaling = nn.Parameter(scales.contiguous().requires_grad_(True))
        self._rotation = nn.Parameter(rots.contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(opacities.contiguous().requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

        if self.gaussian_dim == 4:
            self._t = nn.Parameter(fused_times.contiguous().requires_grad_(True))
            self._scaling_t = nn.Parameter(scales_t.contiguous().requires_grad_(True))
            if self.rot_4d:
                self._rotation_r = nn.Parameter(
                    rots_r.contiguous().requires_grad_(True)
                )

    def create_from_pth(self, path, spatial_lr_scale):
        spatial_lr_scale = float(spatial_lr_scale)
        assert self.gaussian_dim == 4 and self.rot_4d
        init_4d_gaussian = torch.load(path, mmap=True)
        fused_point_cloud = init_4d_gaussian["xyz"].cuda().contiguous()
        features_dc = init_4d_gaussian["features_dc"].cuda().contiguous()
        features_rest = init_4d_gaussian["features_rest"].cuda().contiguous()
        fused_times = init_4d_gaussian["t"].cuda().contiguous()
        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        scales = init_4d_gaussian["scaling"].cuda().contiguous()
        rots = init_4d_gaussian["rotation"].cuda().contiguous()
        scales_t = init_4d_gaussian["scaling_t"].cuda().contiguous()
        rots_r = init_4d_gaussian["rotation_r"].cuda().contiguous()

        opacities = init_4d_gaussian["opacity"].cuda().contiguous()

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(
            features_dc.transpose(1, 2).requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            features_rest.transpose(1, 2).requires_grad_(True)
        )
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

        self._t = nn.Parameter(fused_times.requires_grad_(True))
        self._scaling_t = nn.Parameter(scales_t.requires_grad_(True))
        self._rotation_r = nn.Parameter(rots_r.requires_grad_(True))

    def training_setup(
        self, training_args, reset_accumulated_gradients=True, batch_size_mult=1.0
    ):
        self.percent_dense = training_args.percent_dense
        for densifier in self.densifiers:
            densifier.training_setup(self, reset_accumulated_gradients)
        l = [
            {
                "params": [self._xyz],
                "lr": batch_size_mult
                * training_args.position_lr_init
                * self.spatial_lr_scale,
                "name": "xyz",
            },
            {
                "params": [self._features_dc],
                "lr": batch_size_mult * training_args.lowfeature_lr,
                "name": "f_dc",
            },
            {
                "params": [self._opacity],
                "lr": batch_size_mult * training_args.opacity_lr,
                "name": "opacity",
            },
            {
                "params": [self._scaling],
                "lr": batch_size_mult * training_args.scaling_lr,
                "name": "scaling",
            },
            {
                "params": [self._rotation],
                "lr": batch_size_mult * training_args.rotation_lr,
                "name": "rotation",
            },
        ]

        sh_l = [
            {
                "params": [self._features_rest],
                "lr": batch_size_mult * training_args.highfeature_lr / 20.0,
                "name": "f_rest",
            }
        ]

        if self.gaussian_dim == 4:
            if training_args.position_t_lr_init < 0:
                training_args.position_t_lr_init = (
                    batch_size_mult * training_args.position_lr_init
                )
            l.append(
                {
                    "params": [self._t],
                    "lr": batch_size_mult
                    * training_args.position_t_lr_init
                    * self.spatial_lr_scale,
                    "name": "t",
                }
            )
            l.append(
                {
                    "params": [self._scaling_t],
                    "lr": batch_size_mult * training_args.scaling_lr,
                    "name": "scaling_t",
                }
            )
            if self.rot_4d:
                l.append(
                    {
                        "params": [self._rotation_r],
                        "lr": batch_size_mult * training_args.rotation_lr,
                        "name": "rotation_r",
                    }
                )

        if self.optimizer_type == "default":
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
            self.shoptimizer = torch.optim.Adam(sh_l, lr=0.0, eps=1e-15)
        #            self.optimizer = torch.optim.Adam(l + sh_l, lr=0.0, eps=1e-15)
        #    self.shoptimizer = None
        elif self.optimizer_type == "sparse_adam":
            self.optimizer = SparseGaussianAdam(l + sh_l, lr=0.0, eps=1e-15)
            self.shoptimizer = None
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )

    def mark_dynamic_tensors_for_compile(self):
        # mark all parameters as dynamic in gaussian count so that they
        # compile nicely with torch.compile
        for x in [
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._opacity,
            self._scaling,
            self._rotation,
            self._t,
            self._scaling_t,
            self._rotation_r]:
            if x is not None:
                torch._dynamo.mark_dynamic(x,0)
        


    def optimizer_step(self, iteration, radii=None):
        if self.optimizer is not None:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        if self.shoptimizer is not None:
            self.shoptimizer.step()
            self.shoptimizer.zero_grad(set_to_none=True)

        # ''' An optimization schdeuler. The goal is similar to the sparse Adam of taming 3dgs.'''

        # if self.optimizer_type == "default":
        #     if iteration <= 15000:
        #         self.optimizer.step()
        #         self.optimizer.zero_grad(set_to_none = True)
        #         self.shoptimizer.step()
        #         self.shoptimizer.zero_grad(set_to_none = True)
        #     elif iteration <= 20000:
        #         if iteration % 32 ==0:
        #             self.optimizer.step()
        #             self.optimizer.zero_grad(set_to_none = True)
        #             self.shoptimizer.step()
        #             self.shoptimizer.zero_grad(set_to_none = True)
        #     else:
        #         if iteration % 64 ==0:
        #             self.optimizer.step()
        #             self.optimizer.zero_grad(set_to_none = True)
        #             self.shoptimizer.step()
        #             self.shoptimizer.zero_grad(set_to_none = True)
        # elif self.optimizer_type == "sparse_adam":
        #     visible = radii > 0
        #     self.optimizer.step(visible,radii.shape[0])

    def update_learning_rate(self, iteration, total_iterations):
        """Learning rate scheduling per step"""
        # n.b. if we are batched, we use total_iterations not iteration
        # to calculate learning rates
        # and multiply learning rate by batch size
        if total_iterations > 0:
            batch_size = iteration / total_iterations
        else:
            batch_size = 1.0
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = batch_size * self.xyz_scheduler_args(iteration)
                param_group["lr"] = lr
                return lr
            # if param_group["name"] == "t" and self.gaussian_dim == 4:
            #     lr = self.xyz_scheduler_args(iteration)
            #     param_group['lr'] = lr
            #     return lr

    def reset_opacity(self, max_val=0.1, min_val=0):
        print(f"Resetting opacity of all points to max {max_val} at iteration")

        opacities_new = self.inverse_opacity_activation(
            torch.clamp(self.get_opacity, min_val, max_val)
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        optimizers = []
        if self.optimizer:
            optimizers.append(self.optimizer)
        if self.shoptimizer:
            optimizers.append(self.shoptimizer)
        if len(optimizers) == 0:
            return {name: tensor}
        for opt in optimizers:
            for group in opt.param_groups:
                if group["name"] == name:
                    stored_state = self.optimizer.state.get(group["params"][0], None)
                    if stored_state== None:
                        stored_state={}
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                    del self.optimizer.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    self.optimizer.state[group["params"][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer_single_tensor(self, mask, name):
        retval = None
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group["params"][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                    stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                    #                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(
                        (group["params"][0][mask].detach().requires_grad_(True))
                    )
                    self.optimizer.state[group["params"][0]] = stored_state
                    retval = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        group["params"][0][mask].detach().requires_grad_(True)
                    )
                    retval = group["params"][0]
        return retval

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        optimizers = [self.optimizer]
        if self.shoptimizer:
            optimizers.append(self.shoptimizer)

        for opt in optimizers:
            for group in opt.param_groups:
                stored_state = opt.state.get(group["params"][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                    stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                    del opt.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(
                        (group["params"][0][mask].requires_grad_(True))
                    )
                    opt.state[group["params"][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        group["params"][0][mask].requires_grad_(True)
                    )
                    optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        if self.training:
            optimizable_tensors = self._prune_optimizer(valid_points_mask)

            self._xyz = optimizable_tensors["xyz"]
            self._features_dc = optimizable_tensors["f_dc"]
            self._features_rest = optimizable_tensors["f_rest"]
            self._opacity = optimizable_tensors["opacity"]
            self._scaling = optimizable_tensors["scaling"]
            self._rotation = optimizable_tensors["rotation"]

            if self.gaussian_dim == 4:
                self._t = optimizable_tensors["t"]
                self._scaling_t = optimizable_tensors["scaling_t"]
                if self.rot_4d:
                    self._rotation_r = optimizable_tensors["rotation_r"]

            for densifier in self.densifiers:
                densifier.prune_points(self, mask)
        else:
            # pruning without optimizer step, for inference only
            self._xyz = self._xyz[valid_points_mask]
            self._features_dc = self._features_dc[valid_points_mask]
            self._features_rest = self._features_rest[valid_points_mask]
            self._opacity = self._opacity[valid_points_mask]
            self._scaling = self._scaling[valid_points_mask]
            self._rotation = self._rotation[valid_points_mask]
            if self.gaussian_dim == 4:
                self._t = self._t[valid_points_mask]
                self._scaling_t = self._scaling_t[valid_points_mask]
                if self.rot_4d:
                    self._rotation_r = self._rotation_r[valid_points_mask]

    def make_combined_tensor(self, t1, t2):
        requires_grad = t1.requires_grad
        combined = torch.cat((t1.detach(), t2.detach()), dim=0).requires_grad_(requires_grad)
        return combined

    def cat_one_tensor_to_optimizer(self, tensor, name):
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group["params"][0], None)
                if stored_state is not None:                    
                    stored_state["exp_avg"] = self.make_combined_tensor(self, stored_state["exp_avg"], torch.zeros_like(tensor))
                    stored_state["exp_avg_sq"] = self.make_combined_tensor(self, stored_state["exp_avg_sq"], torch.zeros_like(tensor))
                    
                    group["params"][0] = nn.Parameter(
                        self.make_combined_tensor(group["params"][0], tensor)
                    )
                    self.optimizer.state[group["params"][0]] = stored_state

                    return group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        self.make_combined_tensor(group["params"][0], tensor)
                    )
                    return group["params"][0]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        optimizers = [self.optimizer]
        if self.shoptimizer:
            optimizers.append(self.shoptimizer)

        for opt in optimizers:
            for group in opt.param_groups:
                assert len(group["params"]) == 1
                extension_tensor = tensors_dict[group["name"]]
                stored_state = opt.state.get(group["params"][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = self.make_combined_tensor( stored_state["exp_avg"], torch.zeros_like(extension_tensor))
                    stored_state["exp_avg_sq"] = self.make_combined_tensor(stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor))

                    del opt.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(
                        self.make_combined_tensor(group["params"][0], extension_tensor)
                    )
                    opt.state[group["params"][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        self.make_combined_tensor(group["params"][0], extension_tensor)
                    )
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_opacities,
        new_scaling,
        new_rotation,
        new_t,
        new_scaling_t,
        new_rotation_r,
    ):
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }
        if self.gaussian_dim == 4:
            d["t"] = new_t
            d["scaling_t"] = new_scaling_t
            if self.rot_4d:
                d["rotation_r"] = new_rotation_r

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.gaussian_dim == 4:
            self._t = optimizable_tensors["t"]
            self._scaling_t = optimizable_tensors["scaling_t"]
            if self.rot_4d:
                self._rotation_r = optimizable_tensors["rotation_r"]

        for densifier in self.densifiers:
            densifier.densification_postfix(self)

    def prune_by_spatio_temporal_score(
        self, spatial_contribs, timestamps, score_threshold
    ):
        """Prune 4D Gaussians by combined spatio-temporal importance score (Eq. 7).

        The spatial score (Eq. 4) is the aggregated pixel contribution obtained by
        rendering each training view with compute_contrib=True and summing the
        per-Gaussian contributions.  The temporal score (Eq. 5-6) measures temporal
        coverage.  Their product is the spatio-temporal score; Gaussians below
        score_threshold are removed.

        Args:
            spatial_contribs: 1-D float tensor of shape (N,) with accumulated pixel
                contributions across all training views.
            timestamps: List/tensor of unique training timestamps used to evaluate
                the temporal score.
            score_threshold: Gaussians with spatio_temporal_score < score_threshold
                are pruned.
        """
        if self.gaussian_dim != 4:
            return
        with torch.no_grad():
            spatial_score = spatial_contribs.to("cuda")
            temporal_score = self.compute_temporal_score(timestamps)
            st_score = spatial_score * temporal_score
            prune_mask = st_score < score_threshold
        num_pruned = prune_mask.sum().item()
        print(
            f"\n[Spatio-temporal prune] score_threshold={score_threshold:.2e}  "
            f"removing {num_pruned}/{prune_mask.shape[0]} Gaussians"
        )
        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def generate_prefilter_masks(self, timestamps, threshold=0.05):
        """Compute per-timestamp active Gaussian masks for prefiltering during rendering.

        For each timestamp, a boolean mask is computed indicating which Gaussians have
        a marginal temporal weight above the given threshold. These masks can be saved
        and used to skip inactive Gaussians during inference.

        Args:
            timestamps: Iterable of float timestamps to generate masks for.
            threshold: Marginal temporal weight threshold (default 0.05, matching renderer).

        Returns:
            dict mapping each timestamp (float) to a 1-D boolean numpy array of shape
            (num_gaussians,) where True marks Gaussians active at that timestamp.
        """
        if self.gaussian_dim != 4:
            return {}
        masks = {}
        with torch.no_grad():
            for ts in timestamps:
                marginal_t = self.get_marginal_t(ts)
                mask = (marginal_t[:, 0] > threshold).cpu().numpy()
                masks[float(ts)] = mask
        return masks

    def add_densification_stats(
        self,
        *,
        iteration,
        viewspace_point_tensor,
        update_filter,
        radii,
        avg_t_grad=None,
    ):
        for densifier in self.densifiers:
            densifier.add_densification_stats(
                self,
                iteration=iteration,
                viewspace_point_tensor=viewspace_point_tensor,
                update_filter=update_filter,
                radii=radii,
                avg_t_grad=avg_t_grad,
                filter_mask = self._filtered_visibility
            )

    def add_densification_stats_grad(
        self, *, iteration, viewspace_point_grad, update_filter, radii, avg_t_grad=None
    ):
        for densifier in self.densifiers:
            densifier.add_densification_stats_grad(
                gaussians=self,
                iteration=iteration,
                viewspace_point_grad=viewspace_point_grad,
                update_filter=update_filter,
                radii=radii,
                avg_t_gradient=avg_t_grad,
                filter_mask = self._filtered_visibility
            )

    def run_densifiers(self, iteration, scene, radii, pipe, bg):
        self.clear_filter()
        for densifier in self.densifiers:
            options = densifier.needs_densification_or_pruning(self, iteration)
            if options is not None:
                densifier.densify_and_prune(
                    iteration, scene, self, radii, pipe, bg, options=options,
                                    filter_mask = self._filtered_visibility

                )

    def call_densifier_per_iteration(self, iteration, scene, radii, pipe, bg):
        for densifier in self.densifiers:
            densifier.per_iteration(iteration, scene, self, radii, pipe, bg)
