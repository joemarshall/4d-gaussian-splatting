import pytest
import torch
import math
from .diff_gaussian_rasterization import *
from tqdm import tqdm
import numpy as np

C0 = 0.28209479177387814

def flow_loss(flow, target_flow,alpha):
    return torch.mean(torch.abs(flow - target_flow)*alpha)

def getWorld2View(R, t):
    Rt = torch.zeros((4, 4),device=R.device)
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return Rt


def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def getProjectionMatrixCenterShift(znear, zfar, cx, cy, fl_x, fl_y, w, h):
    top = cy / fl_y * znear
    bottom = -(h-cy) / fl_y * znear
    
    left = -(w-cx) / fl_x * znear
    right = cx / fl_x * znear

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P



def project_points(points, projmatrix, viewmatrix):
    """Project 3D points to normalized image coordinates in the [0, 1] range."""
    points_h = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    clip = points_h @ projmatrix
#    clip = (points_h @ viewmatrix) @ projmatrix
    clip_w = clip[..., 3:4]
    safe_w = torch.where(
        clip_w.abs() > 1e-8, clip_w, torch.full_like(clip_w, 1e-8)
    )
    ndc = clip[..., :2] / safe_w
    return torch.stack(((ndc[..., 0] + 1) * 0.5,
                        (ndc[..., 1]+1) * 0.5), dim=-1)

def _RGB2SH(rgb):
    return (rgb - 0.5) / C0

def inverse_sigmoid(x):
    return torch.log(x/(1-x))


def print_tensors(*args):
    for arg in args:
        if type(arg) == torch.Tensor:
            if arg.numel()==1:
                print(arg.item(),end=" ")
            else:
                print(arg.detach().cpu().numpy(),end="")
        else:
            print(arg,end=" ")
    print("")

def make_4d_rotation_quaternions(axis1, axis2, angle1, angle2, device="cuda"):
    """Create a 4D rotation with independent angles in its invariant planes.

    Coordinates are scalar-first quaternion components [0, 1, 2, 3]. The
    returned pair acts as q_left * vector * q_right, with angle1 and angle2
    specifying the rotations represented by the left and right quaternions.
    """
    if axis1 not in (0, 1, 2, 3) or axis2 not in (0, 1, 2, 3) or axis1 == axis2:
        raise ValueError("Rotation requires two distinct axes from 0, 1, 2, 3.")
    angle1 = torch.as_tensor(angle1, dtype=torch.float32, device=device)
    angle2 = torch.as_tensor(angle2, dtype=torch.float32, device=device)
    if axis1 > axis2:
        axis1, axis2 = axis2, axis1
        angle1, angle2 = -angle2, -angle1

    if axis1 == 0:
        axis = ("x", "y", "z")[axis2 - 1]
        return (make_axis_quaternion(axis, angle1, device),
                make_axis_quaternion(axis, angle2, device))

    axis, sign = {(1, 2): ("z", 1), (1, 3): ("y", -1),
                  (2, 3): ("x", 1)}[(axis1, axis2)]
    return (make_axis_quaternion(axis, sign * angle1, device),
            make_axis_quaternion(axis, sign * angle2, device))



def make_axis_quaternion(axis, angle, device="cuda"):
    """Create a scalar-first quaternion for an angle in radians around x, y, or z."""
    axis = axis.lower()
    if axis not in ("x", "y", "z"):
        raise ValueError("A quaternion's rotation axis must be x, y, or z; w is its scalar component.")

    half_angle = torch.as_tensor(angle, dtype=torch.float32, device=device) / 2
    vector = torch.zeros(3, dtype=torch.float32, device=device)
    vector[{"x": 0, "y": 1, "z": 2}[axis]] = torch.sin(half_angle)
    return torch.cat((torch.cos(half_angle).reshape(1), vector))


def make_quaternion(w, x, y, z, device="cuda"):
    """Create a scalar-first quaternion tensor in [w, x, y, z] order."""
    return torch.tensor([w, x, y, z], dtype=torch.float32, device=device)




def get_image_centroid(img):
    # img is [C,H,W]
    _, H, W = img.shape
    # compute centroid of image based on brightness
    brightness = img.mean(dim=0)
    total_brightness = brightness.sum()
    if total_brightness == 0:
        return torch.tensor([W/2, H/2], dtype=torch.float32, device=img.device)
    x_coords = torch.arange(W, device=img.device,dtype=torch.float32).view(1, W).expand(H, W)
    y_coords = torch.arange(H, device=img.device,dtype=torch.float32).view(H, 1).expand(H, W)
    centroid_x = (brightness * x_coords).sum() / total_brightness
    centroid_y = (brightness * y_coords).sum() / total_brightness
    return torch.tensor([centroid_x, centroid_y,total_brightness], dtype=torch.float32, device=img.device)


class RendererTester:
    def __init__(self):
        self.make_rasterizer()

    def make_rasterizer(self):
        near, far = 0.01, 100.0
        # 60 degree FOV
        fov = 60.0 * math.pi / 180.0
        tan_half_fov = math.tan(fov / 2.0) 
        self.w, self.h = 16,16
        w, h = self.w, self.h
        focal = w*2.0 / tan_half_fov

        pixel_step_at_1m = (2.0 * tan_half_fov / w, 2.0 * tan_half_fov / h)
        unit_step_at_1m = (2.0 * tan_half_fov , 2.0 * tan_half_fov)

        
        projmatrix = getProjectionMatrixCenterShift(znear=near, zfar=far, cx=self.w/2, cy=self.h/2, fl_x=focal, fl_y=focal, w=self.w, h=self.h).transpose(0,1).to(device="cuda")
    #    viewMatrix = getWorld2View(R=torch.tensor([1.0,0,0,0],device="cuda"),t=torch.tensor([0.0,0,0],device="cuda"))

        viewmatrix=torch.eye(4,dtype=torch.float32,device="cuda")

        self.raster_settings = GaussianRasterizationSettings(
            image_height=self.w,
            image_width=self.h,
            tanfovx=tan_half_fov,
            tanfovy=tan_half_fov,
            bg=torch.zeros(3, dtype=torch.float32,device="cuda"),
            scale_modifier=1.0,
            viewmatrix=viewmatrix,
            projmatrix=projmatrix,
            sh_degree=0,
            sh_degree_t=0,
            campos=torch.zeros(3, dtype=torch.float32,device="cuda"),
            timestamp=torch.tensor(2.0, dtype=torch.float32,device="cuda"),
            time_duration=10.0,
            rot_4d=True,
            gaussian_dim=4,
            force_sh_3d=True,
            prefiltered=False,
            debug=True,
            metric_map=torch.empty([], dtype=torch.float32,device="cuda"),
        )

        self.rasterizer = GaussianRasterizer(self.raster_settings)

    def init_gaussians(self, positions=None,rotations=None,scales = None,timestamp = None):

        if rotations is None:
            rotations=[torch.tensor([[1,0.0,0.0,0.0]], dtype=torch.float32,device="cuda"),
                       torch.tensor([[1,0.0,0.0,0.0]], dtype=torch.float32,device="cuda")]

        rotations = [rotations[0].reshape(-1,4), rotations[1].reshape(-1,4)]

        if positions is None:
            positions = torch.tensor([[0.0, 0.0, 20.0]], dtype=torch.float32,device="cuda")

        positions = positions.reshape(-1,3)

        if timestamp is None:
            timestamp = torch.tensor(2.0, dtype=torch.float32,device="cuda")
        else:
            timestamp = torch.tensor(timestamp).to(device="cuda",dtype=torch.float32)

        timestamp = timestamp.reshape(-1)

        if scales is None:
            init_scales = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32,device="cuda")
            init_scales_t = torch.tensor([[10.0]], dtype=torch.float32,device="cuda")
        else:
            init_scales = torch.tensor(scales[0]).to(device="cuda",dtype=torch.float32)
            init_scales_t = torch.tensor(scales[1]).to(device="cuda",dtype=torch.float32)

        init_scales = init_scales.reshape(-1,3)
        init_scales_t = init_scales_t.reshape(-1,1)

        self.per_gaussian_flows = torch.zeros((1,2),device="cuda",dtype=torch.float32,requires_grad=True)

#        rotations = make_4d_rotation_quaternions(1,2,0.1,0.1,device="cuda")
        # right quaternion is pre-inverted for the rasterizer
        self.rot=rotations[0]
        self.rot_r=rotations[1]

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.rotation_activation = torch.nn.functional.normalize

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid



        self.means3D=positions.to(device="cuda").requires_grad_(True)
        self.means2D=torch.tensor([[0.0, 0.0,0.0]], dtype=torch.float32,device="cuda",requires_grad=True)
        self.opacities=self.inverse_opacity_activation(torch.ones((1,1),dtype=torch.float32,device="cuda")*.9).requires_grad_()
        self.scales=self.scaling_inverse_activation(init_scales).requires_grad_()
        self.rotations=self.rotation_activation(self.rot).requires_grad_()
        self.rotations_r=self.rotation_activation(self.rot_r).requires_grad_()
        self.ts=timestamp.requires_grad_(True)
        self.scales_t=self.scaling_inverse_activation(init_scales_t).requires_grad_()
        self.shs_dc=_RGB2SH(torch.tensor([[1.0,1.0,1.0]], dtype=torch.float32,device="cuda")).requires_grad_()
        self.shs_ac=torch.zeros((1,1,3), dtype=torch.float32,device="cuda",requires_grad=True)
        #print([self.means3D,self.means2D,self.opacities,self.scales,self.rotations,self.rotations_r,self.ts,self.scales_t,self.shs_dc,self.shs_ac])
        self.optimizer = torch.optim.Adam([self.means3D,self.means2D,self.opacities,self.scales,self.rotations,self.rotations_r,self.ts,self.scales_t,self.shs_dc,self.shs_ac], lr=0.01)

    def run_rasterizer_once(self, positions=None,rotations=None,timestamp = None,scales = None):
        self.init_gaussians(positions=positions,rotations=rotations,timestamp=timestamp,scales=scales)
        return self.rasterizer_step()

    def rasterizer_step(self):
        retval = {}
        (retval["color"],
        retval["radii"],
        retval["depth"],
        retval["alpha"],
        retval["flow"],
        retval["covs_com"],
        retval["out_metric_counts"],
        retval["out_means3D"],
        retval["geomBuffer"],
        retval["binningBuffer"],
        retval["imgBuffer"],
        retval["num_rendered"]) = self.rasterizer(
            means3D=self.means3D,
            means2D=self.means2D,
            opacities=self.opacity_activation(self.opacities),
            scales=self.scaling_activation(self.scales),
            scales_t=self.scaling_activation(self.scales_t),
            rotations=self.rotation_activation(self.rotations),
            rotations_r=self.rotation_activation(self.rotations_r),
            ts=self.ts,
            shs_dc=self.shs_dc,
            shs_ac=self.shs_ac,
            flow_2d=self.per_gaussian_flows,
            prefilter_var=-1.0,
        )
        retval["per_gaussian_flows"] = self.per_gaussian_flows
        retval["means2D"] = self.means2D
        return retval

    def step_optimizer(self):
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.per_gaussian_flows.grad = None

    def _print_params(self, **kwargs):
        for name, value in kwargs.items():
            if isinstance(value, torch.Tensor):
                if value.grad is not None:
                    print(f"{name}: {value.detach().cpu().numpy()} grad={value.grad.detach().cpu().numpy()}")
                else:
                    print(f"{name}: {value.detach().cpu().numpy()}")
            else:
                print(f"{name}: {value}")

    def get_scales(self):
        return [self.scaling_activation(self.scales).detach(), self.scaling_activation(self.scales_t).detach()]

    def get_rotations(self):
        return [self.rotation_activation(self.rotations).detach(), self.rotation_activation(self.rotations_r).detach()]

    def get_positions(self):
        return self.means3D.detach()

    def dump_state(self):
        print("DUMPING STATE")
        print("==============")
        self._print_params(
            means3D=self.means3D,
            means2D=self.means2D,
            opacities=self.opacity_activation(self.opacities),
            scales=self.scaling_activation(self.scales),
            scales_t=self.scaling_activation(self.scales_t),
            rotations=self.rotation_activation(self.rotations),
            rotations_r=self.rotation_activation(self.rotations_r),
            ts=self.ts,
            shs_dc=self.shs_dc,
            shs_ac=self.shs_ac,
            flow_2d=self.per_gaussian_flows,
            prefilter_var=-1.0,
        )
        print("==============")


    def get_2d_flow_vs_real_difference(self, positions=None,rotations=None,timestamps = None, scales = None):
        if timestamps is None:
            timestamps = [2.0,3.0]
        dt = timestamps[1] - timestamps[0]

        rasterizer_out_t0 = self.run_rasterizer_once(positions=positions,rotations=rotations,timestamp = timestamps[0],scales=scales)
        rasterizer_out_t1 = self.run_rasterizer_once(positions=positions,rotations=rotations,timestamp = timestamps[1],scales=scales)

        flow_t0 = rasterizer_out_t0["per_gaussian_flows"][0]
        flow_t1 = rasterizer_out_t1["per_gaussian_flows"][0]
        pos_3d_t0 = rasterizer_out_t0["out_means3D"][0]
        pos_3d_t1 = rasterizer_out_t1["out_means3D"][0]



        pos_2d_t0 = project_points(pos_3d_t0, self.raster_settings.projmatrix, self.raster_settings.viewmatrix)*torch.tensor([self.raster_settings.image_width*2.0,self.raster_settings.image_height*2.0],device="cuda")
        pos_2d_t1 = project_points(pos_3d_t1, self.raster_settings.projmatrix, self.raster_settings.viewmatrix)*torch.tensor([self.raster_settings.image_width*2.0,self.raster_settings.image_height*2.0],device="cuda")

        print("3d pos t0:",pos_3d_t0,"pos t1:",pos_3d_t1)
        print("2d pos t0:",pos_2d_t0,"pos t1:",pos_2d_t1)

        real_2d_flow = (pos_2d_t1 - pos_2d_t0) / dt

        rendered_flow_min = torch.amin(rasterizer_out_t0["flow"],dim=(1,2))
        rendered_flow_max = torch.amax(rasterizer_out_t0["flow"],dim=(1,2))
        rendered_flow_max_abs = torch.where(rendered_flow_max > torch.abs(rendered_flow_min), rendered_flow_max, rendered_flow_min)

        return flow_t0, flow_t1, real_2d_flow,rendered_flow_max_abs



        
def test_2d_flow_generation():
    """
    Check 2d flow a) is generated for the gaussian, b) is the same as when the timestamp is shifted, and c) is output correctly into the output flow map"""
    renderer_tester = RendererTester()
    # if gaussian is axis aligned then 2d flow should be zero
    # (default gaussian has no rotation)
    render_out = renderer_tester.run_rasterizer_once()

    print("FLOW:",render_out["per_gaussian_flows"],renderer_tester.w,renderer_tester.h)
    renderer_tester.dump_state()


    assert torch.allclose(render_out["per_gaussian_flows"], torch.zeros_like(render_out["per_gaussian_flows"]), atol=1e-5)
    assert torch.allclose(render_out["flow"], torch.zeros_like(render_out["flow"]), atol=1e-5)
    assert torch.all(render_out["radii"]>0.0)
    rots = make_4d_rotation_quaternions(1,2,.78,0.78,device="cuda")

    flow_outputs = renderer_tester.get_2d_flow_vs_real_difference(rotations=rots,timestamps=[2.0,3.0])

    print("FLOW:",flow_outputs)
    assert(torch.allclose(flow_outputs[0], flow_outputs[2], atol=1e-5))
    assert(torch.allclose(flow_outputs[1], flow_outputs[2], atol=1e-5))
    assert(torch.allclose(flow_outputs[2], flow_outputs[3], atol=1e-5))


def test_2d_flow_derivatives():
    renderer_tester = RendererTester()
    rots = make_4d_rotation_quaternions(1,2,-.78,-0.78,device="cuda")
    renderer_tester.init_gaussians(rotations=rots,timestamp=2.0)
    rasterizer_out = renderer_tester.rasterizer_step()
    rasterizer_out["flow"].retain_grad()
    loss_flow =flow_loss(rasterizer_out["flow"], torch.zeros_like(rasterizer_out["flow"]),rasterizer_out["alpha"])
    loss_flow.backward()
    flow_grad_total = torch.sum(rasterizer_out["flow"].grad)
    grad = rasterizer_out["per_gaussian_flows"].grad[0]
    flow = rasterizer_out["flow"]
    print("FLOWGRAD:",rasterizer_out["flow"].grad[0],"\nFGT:",flow_grad_total)
    print(flow[0])

    print("Flow:",rasterizer_out["per_gaussian_flows"][0],"dFlow:",grad)
    assert(torch.all(grad!=0.0))


def test_2d_flow_training():
    TRAIN_ITERATIONS = 100
    renderer_tester = RendererTester()
    rots = make_4d_rotation_quaternions(1,2,.78,-0.78,device="cuda")

    # first test that flow tends to zero when the target flow is zero
    renderer_tester.init_gaussians(rotations=rots,timestamp=3.0)
    renderer_tester.dump_state()
    print("2d flow vs real:",renderer_tester.get_2d_flow_vs_real_difference(positions = renderer_tester.get_positions(),rotations=renderer_tester.get_rotations(),scales=renderer_tester.get_scales(),timestamps=[2.0,3.0]))


    reference_image = None
    target_flow = torch.zeros((2,renderer_tester.h,renderer_tester.w),device="cuda",dtype=torch.float32)
    for x in range(TRAIN_ITERATIONS):
        rasterizer_out = renderer_tester.rasterizer_step()
        if reference_image is None:
            reference_image = rasterizer_out["color"].detach().clone()
        if rasterizer_out["radii"][0]<=0.0:
            print("Radii is negative, dumping state")
            renderer_tester.dump_state()
        assert(rasterizer_out["radii"][0]>0.0)
        # TODO - manually calculate target flow vs flow difference so we can see what it
        # should come into the error function as
        loss_flow = flow_loss(rasterizer_out["flow"], target_flow,rasterizer_out["alpha"])
        loss_colour = torch.mean((reference_image - rasterizer_out["color"])**2)
        loss = loss_flow
        loss.backward()
        grad = rasterizer_out["per_gaussian_flows"].grad[0]
        renderer_tester.step_optimizer()
        if x%10==0:
        #print("POS:",rasterizer_out["out_means3D"][0])
            print("Step",x,"Loss:",loss.item(),"Flow:",rasterizer_out["per_gaussian_flows"][0].cpu().detach().numpy(),"dFlow:",grad.cpu().detach().numpy())
            print("flows:",torch.min(rasterizer_out["flow"]).cpu().detach().numpy())
    # this should have rotated or scaled to make flow close to zero
    print("Final pos1:",rasterizer_out["out_means3D"][0],"Flow:",rasterizer_out["per_gaussian_flows"][0])
    print("2d flow vs real:",renderer_tester.get_2d_flow_vs_real_difference(positions = renderer_tester.get_positions(),rotations=renderer_tester.get_rotations(),scales=renderer_tester.get_scales(),timestamps=[2.0,3.0]))

    renderer_tester.dump_state()
    assert(torch.allclose(rasterizer_out["per_gaussian_flows"], torch.zeros_like(rasterizer_out["per_gaussian_flows"]), atol=1e-1))


    # now try testing that flow can train to a target non-zero value

    target_flow[0,:,:] = 4.0
    rots = make_4d_rotation_quaternions(1,2,0.0,0,device="cuda")
    renderer_tester.init_gaussians(rotations=rots,timestamp=2.0)
    reference_image=None
    for x in range(TRAIN_ITERATIONS):
        rasterizer_out = renderer_tester.rasterizer_step()
        if reference_image is None:
            reference_image = rasterizer_out["color"].detach().clone()
        if rasterizer_out["radii"][0]<=0.0:
            print("Radii is negative, dumping state")
            renderer_tester.dump_state()
        assert(rasterizer_out["radii"][0]>0.0)
        loss_flow = flow_loss(rasterizer_out["flow"], target_flow,rasterizer_out["alpha"])
        loss_colour = torch.mean((reference_image - rasterizer_out["color"])**2)
        loss = loss_flow
        loss.backward()
        grad = rasterizer_out["per_gaussian_flows"].grad[0]
        renderer_tester.step_optimizer()
        if x%10==0:
            print("Step",x,"Loss:",loss.item(),"Flow:",rasterizer_out["per_gaussian_flows"][0].cpu().detach().numpy(),"dFlow:",grad.cpu().detach().numpy())
    print("Final pos2:",rasterizer_out["out_means3D"][0],"Flow:",rasterizer_out["per_gaussian_flows"][0])
    # this should have rotated to output the target flow 
    renderer_tester.dump_state()
    print(target_flow)
    assert(torch.allclose(rasterizer_out["per_gaussian_flows"], torch.tensor([[4.0,0.0]],device="cuda"), atol=1e-1))

    # now test training flow and image together, with target image based on the first image
    # i.e. we expect the result gaussian to rotate and move in tandem
    target_flow[0,:,:] = 4.0
    rots = make_4d_rotation_quaternions(1,2,0.0,0,device="cuda")
    renderer_tester.init_gaussians(rotations=rots,timestamp=2.0)

    reference_image=None
    for x in range(TRAIN_ITERATIONS):
        rasterizer_out = renderer_tester.rasterizer_step()
        if reference_image is None:
            reference_image = rasterizer_out["color"].detach().clone()
        if rasterizer_out["radii"][0]<=0.0:
            print("Radii is negative, dumping state")
            renderer_tester.dump_state()
        assert(rasterizer_out["radii"][0]>0.0)
        loss_flow = flow_loss(rasterizer_out["flow"], target_flow,rasterizer_out["alpha"])
        loss_colour = torch.mean((reference_image - rasterizer_out["color"])**2)
        loss = loss_flow
        loss += loss_colour
        loss.backward()
        grad = rasterizer_out["per_gaussian_flows"].grad[0]
        renderer_tester.step_optimizer()
        if x%10==0:
            print("Step",x,"Loss:",loss.item(),"Flow:",rasterizer_out["per_gaussian_flows"][0].cpu().detach().numpy(),"dFlow:",grad.cpu().detach().numpy())
    print("Final pos2:",rasterizer_out["out_means3D"][0],"Flow:",rasterizer_out["per_gaussian_flows"][0])
    # this should have rotated to output the target flow 
    renderer_tester.dump_state()
    assert(False)
    assert(torch.allclose(rasterizer_out["per_gaussian_flows"], torch.tensor([[4.0,0.0]],device="cuda"), atol=1e-1))





