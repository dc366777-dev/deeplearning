import re
import json
import pandas as pd

from config.settings import REPORT_DIR


def normalize_label(label):

    """
    统一类别名称格式，方便不同来源的标签比较。
    """

    label = str(label).strip().lower()

    label = re.sub(r"\s+", "_", label)

    return label


def save_json(data, filename):

    path = REPORT_DIR / filename

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4
        )

    return path


def save_csv(data, filename):

    path = REPORT_DIR / filename

    df = pd.DataFrame(data)

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    return path