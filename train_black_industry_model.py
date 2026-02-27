"""黑产识别模型示例（基于结构化特征的二分类）。

说明：
- 使用 `scikit-learn` 构建完整训练流水线（预处理 + 模型 + 评估 + 导出）。
- 适用于“账号/设备/行为”类风控特征，目标标签为：
  - 1: 黑产样本
  - 0: 正常样本

运行：
    python train_black_industry_model.py --data data.csv --label is_black --model-out model.joblib
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练黑产识别模型")
    parser.add_argument("--data", type=Path, required=True, help="CSV 数据路径")
    parser.add_argument("--label", type=str, required=True, help="标签列名（0/1）")
    parser.add_argument("--model-out", type=Path, default=Path("black_industry_model.joblib"), help="模型导出路径")
    parser.add_argument("--test-size", type=float, default=0.2, help="测试集比例")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子")
    return parser.parse_args()


def build_pipeline(df: pd.DataFrame, label_col: str) -> Pipeline:
    feature_cols = [c for c in df.columns if c != label_col]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )

    # HistGradientBoosting 对非线性关系和特征交互较鲁棒，适合风控场景的结构化数据。
    classifier = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=8,
        max_iter=300,
        l2_regularization=1.0,
        random_state=42,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return model


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data)

    if args.label not in df.columns:
        raise ValueError(f"标签列 {args.label!r} 不存在，请检查输入数据")

    X = df.drop(columns=[args.label])
    y = df[args.label]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    model = build_pipeline(df, args.label)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    print("=== 分类报告 ===")
    print(classification_report(y_test, pred, digits=4))
    print("=== AUC ===")
    print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_out)
    print(f"模型已保存到: {args.model_out}")


if __name__ == "__main__":
    main()
