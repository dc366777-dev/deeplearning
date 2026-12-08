import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from tqdm import tqdm

from src.utils import normalize_label, save_json, save_csv

from config.settings import (
    MAX_TEST_SAMPLES,
    FIGURE_DIR
)


def evaluate_model(predictor, test_dataset, dataset_classes):

    model_classes = predictor.get_class_names()

    # 检查模型标签与数据集标签能否匹配
    model_label_map = {
        normalize_label(name): name
        for name in model_classes
    }

    dataset_label_map = {
        normalize_label(name): name
        for name in dataset_classes
    }

    if set(model_label_map.keys()) != set(
        dataset_label_map.keys()
    ):

        missing = set(dataset_label_map) - set(model_label_map)
        extra = set(model_label_map) - set(dataset_label_map)

        raise ValueError(
            "模型与数据集类别不匹配，停止评价。\n"
            f"数据集独有类别: {sorted(missing)}\n"
            f"模型独有类别: {sorted(extra)}"
        )

    labels = sorted(dataset_label_map.keys())

    y_true = []
    y_pred = []
    prediction_records = []

    total = len(test_dataset)

    if MAX_TEST_SAMPLES is not None:
        total = min(total, MAX_TEST_SAMPLES)

    print("开始测试，共", total, "张图片")

    for i in tqdm(range(total)):

        sample = test_dataset[i]

        image = sample["image"].convert("RGB")

        true_name = dataset_classes[
            int(sample["label"])
        ]

        predictions = predictor.predict(image)

        pred_name = predictions[0]["label"]

        true_key = normalize_label(true_name)
        pred_key = normalize_label(pred_name)

        y_true.append(true_key)
        y_pred.append(pred_key)

        prediction_records.append({
            "image_index": i,
            "true_label": true_name,
            "predicted_label": pred_name,
            "confidence": predictions[0]["confidence"],
            "correct": true_key == pred_key
        })

    # 计算指标
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    metrics = {
        "test_samples": total,
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }

    print("\n===== 实验评价结果 =====")

    for key, value in metrics.items():
        print(key, ":", value)

    # 分类报告
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=[
            dataset_label_map[key]
            for key in labels
        ],
        output_dict=True,
        zero_division=0
    )

    save_json(metrics, "metrics.json")
    save_json(report, "classification_report.json")
    save_csv(prediction_records, "predictions.csv")

    # 绘制混淆矩阵
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            dataset_label_map[key]
            for key in labels
        ]
    )

    fig, ax = plt.subplots(figsize=(18, 18))

    display.plot(
        ax=ax,
        xticks_rotation=90,
        cmap="Blues",
        colorbar=False
    )

    plt.title("Plant Disease Classification Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("评价结果已保存到 results 文件夹")

    return metrics