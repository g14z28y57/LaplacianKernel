import torch
import torch.nn as nn
from torchvision.transforms import ToTensor
from PIL import Image
import numpy as np


def create_laplacian_kernel(in_channels: int, out_channels: int) -> torch.Tensor:
    # 2D拉普拉斯算子核
    kernel_np = np.array([
        [1, 2, 1],
        [2, -12, 2],
        [1, 2, 1]
    ], dtype=np.float32)

    # kernel_np = np.array([
    #     [0, 1, 0],
    #     [1, -4, 1],
    #     [0, 1, 0]
    # ], dtype=np.float32)

    # 扩展到 PyTorch 卷积层所需的形状: [out_channels, in_channels, height, width]
    # 在这里，out_channels = 1，in_channels = channels
    kernel_tensor = torch.from_numpy(kernel_np).unsqueeze(0).unsqueeze(0)

    # 复制到所有输入通道
    kernel_tensor = kernel_tensor.repeat(out_channels, in_channels, 1, 1)

    return kernel_tensor


class LaplacianEdgeDetector(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super(LaplacianEdgeDetector, self).__init__()
        # 创建拉普拉斯核并将其注册为模型的参数，但设置为不可训练
        laplacian_kernel = create_laplacian_kernel(in_channels, out_channels)
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,  # 输出一个通道的边缘图
            kernel_size=3,
            padding=0,
            bias=False
        )
        self.conv.weight.data = laplacian_kernel
        self.conv.weight.requires_grad = False  # 确保核是固定的，不可训练
        self.pooling = nn.MaxPool2d(kernel_size=2, stride=2)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pooling(x)
        x = self.pooling(x)
        x = self.conv(x)
        x = torch.nn.functional.pad(x, [1, 1, 1, 1])
        return x


# --- 示例用法 ---
def main(image_path):
    # 1. 加载并预处理图像
    image = Image.open(image_path)  # 转换为灰度图以简化示例
    print(f"Loaded image from {image_path}, size: {image.size}")

    transform = ToTensor()
    image_tensor = transform(image).unsqueeze(0)  # 添加 batch 维度
    channels = image_tensor.shape[1]

    # 2. 初始化模型
    edge_detector = LaplacianEdgeDetector(in_channels=channels, out_channels=channels)
    print("Laplacian edge detector model created.")

    # 3. 进行边缘检测
    with torch.no_grad():  # 在推理时，关闭梯度计算以节省内存和计算
        edge_output = edge_detector(image_tensor)
        edge_output = edge_output.squeeze(0)
        edge_output = torch.permute(edge_output, dims=[1, 2, 0])

    print(f"Input tensor shape: {image_tensor.shape}")
    print(f"Output tensor shape: {edge_output.shape}")

    # 4. 可视化结果（可选）
    edge_map_np = edge_output.numpy()

    # 将值范围归一化到 [0, 255] 以便保存为图像
    edge_map_np = np.abs(edge_map_np)
    edge_map_np = (edge_map_np / edge_map_np.max() * 255).astype(np.uint8)

    result_image = Image.fromarray(edge_map_np, mode="RGB")
    result_image_path = "laplacian_edge_map.png"
    result_image.save(result_image_path)
    print(f"Edge map saved to {result_image_path}")


if __name__ == '__main__':
    main(image_path="img.png")