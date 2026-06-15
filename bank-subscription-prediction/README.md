\# Bank Subscription Prediction



银行客户认购产品预测 — LightGBM + CatBoost 双模型集成学习。



\## 赛题背景



\[阿里云天池金融数据分析赛题](https://tianchi.aliyun.com/competition/entrance/531993/information)，基于银行电话营销真实数据（17,500 训练样本、21 维特征、强非均衡），预测客户是否认购定期存款产品。



\## 核心方法



\- \*\*业务驱动极限特征工程\*\*：通话效率、时间衰减、宏观经济复合指数等跨维度衍生特征

\- \*\*LightGBM + CatBoost 双模型融合\*\*（权重 0.4:0.6），5 折分层交叉验证

\- \*\*动态阈值寻优\*\*：基于 Accuracy 最大化网格搜索最优截断点



\## 最终结果



| 指标 | 数值 |

|------|------|

| OOF AUC | \*\*0.892\*\* |

| OOF Accuracy | \*\*88.57%\*\*（阈值 0.79） |

| 认购转化率 | 13.11% → \*\*61.00%\*\* |



\## 技术栈



`LightGBM` `CatBoost` `scikit-learn` `Pandas` `NumPy`



\## 项目结构

├── main.py                 # 进阶版本：双模型融合 + 极限特征工程

├── main.ipynb              # 简化版本：LightGBM 单模型

├── eda\_plots.py            # 数据探索可视化

├── data/

│   ├── train.csv / test.csv    # 赛题公开数据

│   └── plot\_\*.png              # EDA 图表

├── submission.csv           # 预测输出

└── feature\_importance.png   # 特征重要性



```bash

pip install -r requirements.txt

python main.py

# 

