from datasets import load_dataset

from config.settings import (
    DATASET_NAME,
    DATASET_CONFIG
)


def load_test_dataset():

    print("正在加载 PlantVillage 数据集...")

    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG
    )

    print("数据集加载完成")
    print(dataset)

    if "test" not in dataset:
        raise ValueError("数据集中没有 test 划分")

    test_data = dataset["test"]

    print("测试集图片数量:", len(test_data))

    # 读取真实类别名称
    feature = test_data.features["label"]
    class_names = feature.names

    print("类别数量:", len(class_names))

    return test_data, class_names