import argparse

from src.predictor import PlantDiseasePredictor
from src.dataset_loader import load_test_dataset
from src.evaluator import evaluate_model
from src.robustness import run_robustness_test


def main():

    parser = argparse.ArgumentParser(
        description="Plant Disease Recognition System"
    )

    parser.add_argument(
        "--mode",
        choices=["predict", "evaluate", "robustness", "all"],
        default="all"
    )

    parser.add_argument(
        "--image",
        type=str,
        default=None
    )

    args = parser.parse_args()

    predictor = PlantDiseasePredictor()

    if args.mode == "predict":

        if not args.image:
            raise ValueError(
                "预测模式必须提供 --image 图片路径"
            )

        results = predictor.predict(args.image)

        print("\n预测结果：")

        for item in results:

            print(
                item["label"],
                f'{item["confidence"]:.2%}'
            )

        return

    test_dataset, class_names = load_test_dataset()

    if args.mode in ["evaluate", "all"]:

        evaluate_model(
            predictor,
            test_dataset,
            class_names
        )

    if args.mode in ["robustness", "all"]:

        run_robustness_test(
            predictor,
            test_dataset,
            sample_count=100
        )


if __name__ == "__main__":
    main()