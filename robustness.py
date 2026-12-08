import random
import pandas as pd

from PIL import Image, ImageEnhance, ImageFilter

from tqdm import tqdm

from config.settings import REPORT_DIR
from src.utils import normalize_label


def change_brightness(image):
    return ImageEnhance.Brightness(image).enhance(1.5)


def rotate_image(image):
    return image.rotate(
        20,
        resample=Image.Resampling.BILINEAR
    )


def blur_image(image):
    return image.filter(
        ImageFilter.GaussianBlur(radius=1.5)
    )


def run_robustness_test(
    predictor,
    test_dataset,
    sample_count=100
):

    sample_count = min(
        sample_count,
        len(test_dataset)
    )

    random.seed(42)

    indices = random.sample(
        range(len(test_dataset)),
        sample_count
    )

    transformations = {
        "original": lambda x: x,
        "brightness": change_brightness,
        "rotation": rotate_image,
        "blur": blur_image
    }

    records = []

    for index in tqdm(indices):

        sample = test_dataset[index]

        original = sample["image"].convert("RGB")

        true_label = normalize_label(
            test_dataset.features["label"].names[
                int(sample["label"])
            ]
        )

        for transform_name, transform in transformations.items():

            image = transform(original)

            prediction = predictor.predict(image)[0]

            predicted_label = normalize_label(
                prediction["label"]
            )

            records.append({
                "image_index": index,
                "transformation": transform_name,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "confidence": prediction["confidence"],
                "correct": predicted_label == true_label
            })

    df = pd.DataFrame(records)

    summary = (
        df.groupby("transformation")
        .agg(
            accuracy=("correct", "mean"),
            mean_confidence=("confidence", "mean"),
            samples=("correct", "count")
        )
        .reset_index()
    )

    output_path = REPORT_DIR / "robustness_results.csv"

    summary.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== 鲁棒性实验结果 =====")
    print(summary)

    return summary