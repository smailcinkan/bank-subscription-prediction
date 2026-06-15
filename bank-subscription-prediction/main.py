import pandas as pd
import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. 数据加载
# ==========================================
print("[-] 正在加载数据...")
try:
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
except FileNotFoundError:
    print("[!] 错误: 找不到 data/train.csv")
    exit()

test_id = test['id']
target_col = 'subscribe'
train[target_col] = train[target_col].map({'yes': 1, 'no': 0})

train_len = len(train)
all_data = pd.concat([train.drop(['id', target_col], axis=1), test.drop(['id'], axis=1)], axis=0).reset_index(drop=True)

# ==========================================
# 2. 暴力特征工程
# ==========================================
print("[-] 正在进行极限特征交叉...")

# 1. 业务逻辑衍生：通话效率
all_data['duration_per_camp'] = all_data['duration'] / (all_data['campaign'] + 1)
all_data['total_calls'] = all_data['campaign'] + all_data['previous']
all_data['duration_x_previous'] = all_data['duration'] * all_data['previous']

# 2. 历史行为强特征
all_data['is_first_time'] = (all_data['pdays'] == 999).astype(int)
all_data['pdays_weight'] = np.where(all_data['pdays'] == 999, 0, 1 / (all_data['pdays'] + 1))

# 3. 宏观经济指标交叉
all_data['econ_index_1'] = all_data['emp_var_rate'] * all_data['cons_price_index']
all_data['econ_index_2'] = all_data['cons_conf_index'] / (all_data['lending_rate3m'] + 0.1)

# 4. 年龄分箱 (扩大范围防止溢出产生nan)
all_data['age_bin'] = pd.cut(all_data['age'], bins=[0, 30, 60, 150], labels=['young', 'middle', 'senior'])

# 5. 类别特征处理
categorical_cols = all_data.select_dtypes(include=['object', 'category']).columns.tolist()
for col in categorical_cols:
    # 第一层防线：全局清洗
    all_data[col] = all_data[col].astype(str).replace(['nan', 'NaN', 'None', '<NA>'], 'unknown')
    all_data[col] = all_data[col].astype('category')

X_train = all_data.iloc[:train_len].reset_index(drop=True)
y_train = train[target_col]
X_test = all_data.iloc[train_len:].reset_index(drop=True)

# ==========================================
# 3. 双模型 5-Fold 交叉验证
# ==========================================
print("[-] 正在启动 双模型融合 训练...")

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)

oof_lgb = np.zeros(len(X_train))
oof_cat = np.zeros(len(X_train))
test_lgb = np.zeros(len(X_test))
test_cat = np.zeros(len(X_test))

# --- LightGBM 参数 ---
lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.03,
    'num_leaves': 63,
    'max_depth': 7,
    'feature_fraction': 0.8,
    'is_unbalance': True,
    'verbose': -1,
    'random_state': 2026,
    'n_jobs': -1
}

# --- CatBoost 参数 ---
cat_params = {
    'iterations': 1500,
    'learning_rate': 0.03,
    'depth': 6,
    'eval_metric': 'AUC',
    'auto_class_weights': 'Balanced',
    'random_seed': 2026,
    'verbose': False,
    'thread_count': -1
}

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
    X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
    X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

    print(f"\n>>> 正在训练 Fold {fold + 1} ...")

    # --- 1. 训练 LightGBM ---
    trn_data = lgb.Dataset(X_tr, label=y_tr, categorical_feature=categorical_cols)
    val_data = lgb.Dataset(X_va, label=y_va, reference=trn_data, categorical_feature=categorical_cols)

    model_lgb = lgb.train(
        lgb_params, trn_data, num_boost_round=2000,
        valid_sets=[trn_data, val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)]
    )
    oof_lgb[val_idx] = model_lgb.predict(X_va, num_iteration=model_lgb.best_iteration)
    test_lgb += model_lgb.predict(X_test, num_iteration=model_lgb.best_iteration) / kf.n_splits

    # --- 2. 训练 CatBoost ---
    X_tr_cat = X_tr.copy()
    X_va_cat = X_va.copy()
    X_test_cat = X_test.copy()

    # 第二层防线：喂给 CatBoost 前的终极清洗
    for col in categorical_cols:
        # 强制转换为纯字符串，并把所有可能的空值字符串替换为 unknown
        X_tr_cat[col] = X_tr_cat[col].astype(str).replace(['nan', 'NaN', 'None', '<NA>'], 'unknown')
        X_va_cat[col] = X_va_cat[col].astype(str).replace(['nan', 'NaN', 'None', '<NA>'], 'unknown')
        X_test_cat[col] = X_test_cat[col].astype(str).replace(['nan', 'NaN', 'None', '<NA>'], 'unknown')

    train_pool = Pool(X_tr_cat, y_tr, cat_features=categorical_cols)
    val_pool = Pool(X_va_cat, y_va, cat_features=categorical_cols)
    test_pool = Pool(X_test_cat, cat_features=categorical_cols)

    model_cat = CatBoostClassifier(**cat_params)
    model_cat.fit(train_pool, eval_set=val_pool, early_stopping_rounds=100, verbose=False)

    oof_cat[val_idx] = model_cat.predict_proba(val_pool)[:, 1]
    test_cat += model_cat.predict_proba(test_pool)[:, 1] / kf.n_splits

    fold_blend_pred = oof_lgb[val_idx] * 0.4 + oof_cat[val_idx] * 0.6
    fold_auc = roc_auc_score(y_va, fold_blend_pred)
    print(f"    Fold {fold + 1} 融合后 AUC: {fold_auc:.5f}")

# ==========================================
# 4. 模型融合与指标计算
# ==========================================
oof_blend = oof_lgb * 0.4 + oof_cat * 0.6
test_blend = test_lgb * 0.4 + test_cat * 0.6

final_auc = roc_auc_score(y_train, oof_blend)
print("\n" + "=" * 40)
print(f"[*] 全局 OOF AUC 终极得分: {final_auc:.5f}")
print("=" * 40)

# ==========================================
# 5. 寻找最佳 Accuracy 截断阈值并预测
# ==========================================
print("\n[-] 正在寻找最佳 Accuracy 截断阈值...")
best_threshold = 0.5
best_acc = 0

for thresh in np.arange(0.3, 0.81, 0.01):
    acc = accuracy_score(y_train, (oof_blend >= thresh).astype(int))
    if acc > best_acc:
        best_acc = acc
        best_threshold = thresh

print(f"[*] 找到最佳融合阈值: {best_threshold:.2f}")
print(f"[*] 该阈值下训练集 OOF Accuracy: {best_acc:.5f}")

print("\n[*] 全局分类报告 (基于最佳阈值):")
print(classification_report(y_train, (oof_blend >= best_threshold).astype(int)))

final_predictions = np.where(test_blend >= best_threshold, 'yes', 'no')
submission = pd.DataFrame({'id': test_id, 'subscribe': final_predictions})
submission.to_csv('data/extreme_submission.csv', index=False)
print("\n[√] 冲榜版文件 data/extreme_submission.csv 已生成！")