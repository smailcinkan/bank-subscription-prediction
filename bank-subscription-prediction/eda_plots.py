import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体与高清绘图
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
sns.set_theme(style="whitegrid", font='SimHei')

# 加载数据
train = pd.read_csv('data/train.csv')
train['subscribe'] = train['subscribe'].map({'yes': 1, 'no': 0})

# ==========================================
# 图表 1：严重不平衡的目标变量分布 (Pie Chart)
# ==========================================
plt.figure(figsize=(8, 6), dpi=150)
labels = ['未认购 (No)', '成功认购 (Yes)']
sizes = train['subscribe'].value_counts()
colors = ['#ff9999','#66b3ff']
plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90, shadow=True, explode=(0, 0.1))
plt.title('图1：银行客户产品认购比例分布 (样本极度不平衡)', fontsize=14, fontweight='bold')
plt.savefig('data/plot_1_target_distribution.png', bbox_inches='tight')
print("[√] 图1 已生成")

# ==========================================
# 图表 2：核心业务特征 - 通话时长与认购意愿的核密度分布
# ==========================================
plt.figure(figsize=(10, 6), dpi=150)
sns.kdeplot(train[train['subscribe']==0]['duration'], label='未认购 (No)', fill=True, color='red', alpha=0.3)
sns.kdeplot(train[train['subscribe']==1]['duration'], label='成功认购 (Yes)', fill=True, color='blue', alpha=0.3)
plt.xlim(0, 3000)
plt.xlabel('上一次联系的时长 (秒)', fontsize=12)
plt.ylabel('核密度 (Density)', fontsize=12)
plt.title('图2：通话时长 (Duration) 对认购结果的显著影响', fontsize=14, fontweight='bold')
plt.legend()
plt.savefig('data/plot_2_duration_kde.png', bbox_inches='tight')
print("[√] 图2 已生成")

# ==========================================
# 图表 3：宏观经济指标相关性热力图
# ==========================================
econ_cols = ['emp_var_rate', 'cons_price_index', 'cons_conf_index', 'lending_rate3m', 'nr_employed', 'subscribe']
econ_data = train[econ_cols].copy()
corr_matrix = econ_data.corr()

plt.figure(figsize=(10, 8), dpi=150)
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('图3：宏观经济指标与客户认购行为的相关性热力图', fontsize=14, fontweight='bold')
plt.savefig('data/plot_3_econ_correlation.png', bbox_inches='tight')
print("[√] 图3 已生成")