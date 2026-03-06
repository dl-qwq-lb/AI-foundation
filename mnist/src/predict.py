"""
预测模块：对单张手写数字图片进行预测
"""
import torch
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from model import LeNet5
from config import MODEL_SAVE_PATH


class DigitPredictor:
    def __init__(self, model_path=MODEL_SAVE_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载模型
        self.model = LeNet5().to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.Pad(2, fill=0),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    def predict_image(self, image_path):
        """预测单张图片"""
        # 加载图片
        image = Image.open(image_path).convert('L')  # 转换为灰度图

        # 预处理
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # 预测
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            prediction = output.argmax(dim=1).item()
            confidence = probabilities[0][prediction].item()

        # 可视化
        self.visualize_prediction(image, prediction, confidence, probabilities)

        return prediction, confidence

    def visualize_prediction(self, image, prediction, confidence, probabilities):
        """可视化预测结果"""
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        # 显示图片
        axes[0].imshow(image, cmap='gray')
        axes[0].set_title(f'输入图片')
        axes[0].axis('off')

        # 显示预测概率
        probs = probabilities.cpu().numpy().squeeze()
        axes[1].bar(range(10), probs)
        axes[1].set_xlabel('数字')
        axes[1].set_ylabel('概率')
        axes[1].set_title(f'预测: {prediction} (置信度: {confidence:.2%})')
        axes[1].set_xticks(range(10))
        axes[1].set_ylim(0, 1)

        # 高亮预测结果
        axes[1].patches[prediction].set_facecolor('red')

        plt.tight_layout()
        plt.show()

    def predict_from_array(self, image_array):
        """从numpy数组预测"""
        image = Image.fromarray(image_array).convert('L')
        return self.predict_image_from_pil(image)


def main():
    """预测示例"""
    predictor = DigitPredictor()

    # 示例：预测test_samples文件夹中的图片
    import glob
    test_images = glob.glob("test_samples/*.png")

    for img_path in test_images:
        print(f"\n预测图片: {img_path}")
        pred, conf = predictor.predict_image(img_path)
        print(f"结果: 数字 {pred}, 置信度: {conf:.2%}")


if __name__ == "__main__":
    main()