"""
LeNet-5模型定义：按照原论文架构实现
"""
import torch.nn as nn
from config import MODEL_CONFIG


class LeNet5(nn.Module):
    """LeNet-5卷积神经网络"""

    def __init__(self):
        super(LeNet5, self).__init__()

        # C1层：卷积层
        self.conv1 = nn.Conv2d(
            in_channels=MODEL_CONFIG["input_channels"],
            out_channels=MODEL_CONFIG["c1_filters"],
            kernel_size=5
        )

        # S2层：池化层
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 28x28 -> 14x14

        # C3层：卷积层
        self.conv2 = nn.Conv2d(
            in_channels=MODEL_CONFIG["c1_filters"],
            out_channels=MODEL_CONFIG["c3_filters"],
            kernel_size=5
        )  # 14x14 -> 10x10

        # S4层：池化层
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 10x10 -> 5x5

        # F5层：全连接层（实际上用卷积实现）
        self.fc1 = nn.Linear(
            16 * 5 * 5,
            MODEL_CONFIG["f5_neurons"]
        )

        # F6层：全连接层
        self.fc2 = nn.Linear(
            MODEL_CONFIG["f5_neurons"],
            MODEL_CONFIG["f6_neurons"]
        )

        # 输出层
        self.fc3 = nn.Linear(
            MODEL_CONFIG["f6_neurons"],
            MODEL_CONFIG["output_classes"]
        )

        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        """前向传播"""
        # C1 + S2
        x = self.relu(self.conv1(x))
        x = self.pool1(x)

        # C3 + S4
        x = self.relu(self.conv2(x))
        x = self.pool2(x)

        # 展平
        x = x.view(x.size(0), -1)

        # F5 + F6 + 输出层
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x

    def get_layer_outputs(self, x):
        """获取各层输出（用于可视化）"""
        outputs = {}

        outputs["input"] = x
        outputs["C1"] = self.relu(self.conv1(x))
        outputs["S2"] = self.pool1(outputs["C1"])
        outputs["C3"] = self.relu(self.conv2(outputs["S2"]))
        outputs["S4"] = self.pool2(outputs["C3"])

        # 展平
        flat = outputs["S4"].view(outputs["S4"].size(0), -1)
        outputs["F5"] = self.relu(self.fc1(flat))
        outputs["F6"] = self.relu(self.fc2(outputs["F5"]))
        outputs["output"] = self.fc3(outputs["F6"])

        return outputs