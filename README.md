# 黑产识别模型（示例）

这是一个用于**黑产识别（二分类）**的 Python 示例工程，包含：

- 训练脚本：`train_black_industry_model.py`
- 示例数据：`example_black_industry_data.csv`

## 1) 安装依赖

```bash
pip install pandas scikit-learn joblib
```

## 2) 训练模型

```bash
python train_black_industry_model.py \
  --data example_black_industry_data.csv \
  --label is_black \
  --model-out artifacts/black_industry_model.joblib
```

脚本会输出：

- 分类报告（precision/recall/f1）
- ROC-AUC
- 导出的模型文件路径

## 3) 如何替换为你的真实业务数据

确保 CSV 至少包含：

- 标签列（例如：`is_black`，值为 0/1）
- 数值特征（如失败登录次数、交易频次、设备风险分）
- 类别特征（如渠道、IP 地域、设备类型）

脚本会自动：

- 对缺失值做填充
- 对类别特征做 One-Hot 编码
- 对数值特征做标准化
- 使用 `HistGradientBoostingClassifier` 完成训练

> 生产实践建议：
>
> - 使用时间切分（防止信息穿越）
> - 增加样本重加权/重采样处理类别不平衡
> - 做阈值调优（按业务损益最优化）
> - 加入特征稳定性与漂移监控
