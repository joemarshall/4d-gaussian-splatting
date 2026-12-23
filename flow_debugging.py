from PIL import Image
import torch
import matplotlib.pyplot as plt

from utils import build_depth
from torchvision.transforms.functional import pil_to_tensor



img_num = 563
cam_num= 3

#img_num = 563
#cam_num= 10

depth1 = torch.load(f"output/esper_ball/images/cam{cam_num}_{img_num:05d}.depth")
depth2 = torch.load(f"output/esper_ball/images/cam{cam_num}_{img_num+1:05d}.depth")

flow1 = torch.load(f"output/esper_ball/images/cam{cam_num}_{img_num:05d}.flow")
flow2 = torch.load(f"output/esper_ball/images/cam{cam_num}_{img_num+1:05d}.flow")

img1 = Image.open(f"output/esper_ball/images/cam{cam_num}_{img_num:05d}.png")
img2 = Image.open(f"output/esper_ball/images/cam{cam_num}_{img_num+1:05d}.png")

img1 = pil_to_tensor(img1).to(dtype=torch.float32,device="cuda")/255.0
img2 = pil_to_tensor(img2).to(dtype=torch.float32,device="cuda")/255.0

img1 = build_depth.transform_tensor_to_depth_size(img1)
img2 = build_depth.transform_tensor_to_depth_size(img2)

def show_flow(ax,flow_img,src_img):
    flow_img = flow_img.reshape(2, flow_img.shape[-2],flow_img.shape[-1])
    flow_img= flow_img*(1.0/20.0)+ 0.5
    src_img_permuted = src_img.permute(1,2,0)
    rgb_flow = torch.zeros((flow_img.shape[-2], flow_img.shape[-1], 3), device=flow_img.device)
    print(flow_img[0].shape,rgb_flow[:, :, 0].shape)
    rgb_flow[:, :, 0] = flow_img[0]
    rgb_flow[:,:, 1] = flow_img[1]
    rgb_flow[:,:,2] = src_img_permuted[:,:,0]

    def format_coord(x,y):
        if x>0 and x<=flow_img.shape[-1] and y>0 and y<=flow_img.shape[-2]:
            x = int(x)
            y = int(y)
            flow = (flow_img[:,y,x] - 0.5) * 20.0
            return f"x={x},y={y},flow=({flow[0].item():.3f},{flow[1].item():.3f})"

    ax.imshow(rgb_flow.cpu().numpy())
    ax.format_coord = format_coord

ax=plt.subplot(2, 2, 1)
show_flow(ax,flow1,img1)
ax=plt.subplot(2, 2, 3)
ax.imshow(depth1.cpu().numpy())
ax=plt.subplot(2, 2, 2)
show_flow(ax,flow2,img2)
ax=plt.subplot(2, 2, 4)
ax.imshow(depth2.cpu().numpy())
plt.show()