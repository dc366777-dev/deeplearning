import torch

from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

from config.settings import MODEL_NAME, DEVICE


class PlantDiseasePredictor:

    def __init__(self):

        print("正在加载预训练模型...")

        self.device = torch.device(DEVICE)

        self.processor = AutoImageProcessor.from_pretrained(
            MODEL_NAME
        )

        self.model = AutoModelForImageClassification.from_pretrained(
            MODEL_NAME
        )

        self.model.to(self.device)
        self.model.eval()

        # 读取模型自带类别名称
        self.id2label = self.model.config.id2label

        self.class_names = [
            self.id2label[i]
            for i in range(self.model.config.num_labels)
        ]

        print("模型加载成功")
        print("类别数量:", len(self.class_names))
        print("运行设备:", self.device)

    def predict(self, image):

        if isinstance(image, str):
            image = Image.open(image)

        image = image.convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0]

        top_values, top_indices = torch.topk(
            probabilities,
            k=min(3, len(self.class_names))
        )

        results = []

        for score, index in zip(
            top_values.tolist(),
            top_indices.tolist()
        ):

            results.append({
                "label": self.id2label[index],
                "confidence": float(score)
            })

        return results

    def get_class_names(self):
        return self.class_names