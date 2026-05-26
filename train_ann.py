import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# 設定圖片字型與中文字體支援（防止 Windows 系統畫圖時中文顯示成框框）
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']  # 微軟正黑體
plt.rcParams['axes.unicode_minus'] = False                # 正常顯示負號

# 取得目前檔案所在的資料夾
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, 'investor_behavior_5features.csv')

# ==========================================
# 1. 載入並檢視數據集 (EDA)
# ==========================================
if not os.path.exists(data_path):
    raise FileNotFoundError(f"找不到數據集：{data_path}，請先執行 generate_data.py 生成資料。")

print("[Step 1] 正在載入並分析投資人行為數據...")
df = pd.read_csv(data_path)

print(f"[Info] 數據量大小：{df.shape[0]} 筆樣本，包含 {df.shape[1]-1} 個輸入特徵與 1 個輸出標籤。")
print("\n[Info] 數據前五筆展示：")
print(df.head())

# 分離特徵 (X) 與標籤 (Y)
X = df.drop(columns=['cognitive_state'])
Y = df['cognitive_state']

# ==========================================
# 2. 資料集分割與特徵工程 (Feature Scaling)
# ==========================================
print("\n[Step 2] 正在進行資料預處理與特徵工程...")

# 將資料切分為 80% 訓練集與 20% 測試集
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=888, stratify=Y)
print(f"   - 訓練集樣本數：{X_train.shape[0]} 筆")
print(f"   - 測試集樣本數：{X_test.shape[0]} 筆")

# 進行標準化特徵縮放 (StandardScaler)
# 非常關鍵：持股天數與大盤波動度的數值量級差異極大，必須標準化以利類神經網路梯度下降！
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 將 Scaler 存檔，以便日後在 FastAPI 後端進行即時預處理
scaler_save_path = os.path.join(current_dir, 'scaler.joblib')
joblib.dump(scaler, scaler_save_path)
print(f"   - 特徵縮放器已儲存至：{scaler_save_path}")

# ==========================================
# 3. 搭建並訓練類神經網路 (ANN - Multi-Layer Perceptron)
# ==========================================
print("\n[Step 3] 正在搭建類神經網路 (ANN) 模型並啟動訓練...")
print("   - 輸入層：5 個神經元 (損益, 持股天數, APP次數, 波動度, 歷史停損)")
print("   - 隱藏層第一層：32 個神經元，啟用函數為 ReLU")
print("   - 隱藏層第二層：16 個神經元，啟用函數為 ReLU")
print("   - 輸出層：3 個神經元 (對應三種心理狀態：0=理性, 1=鴕鳥, 2=落袋)，Softmax 機率輸出")

# 建立 MLPClassifier 類神經網路分類器
# 這是一個標準的前饋神經網路 (Feedforward Neural Network)
mlp = MLPClassifier(
    hidden_layer_sizes=(32, 16),      # 隱藏層架構 (32, 16)
    activation='relu',                # 啟用函數
    solver='adam',                    # 最佳化器使用 Adam
    alpha=0.0001,                     # L2 正則化懲罰項（防止過擬合）
    batch_size=32,                    # Batch Size
    learning_rate_init=0.001,         # 初始學習率
    max_iter=500,                     # 最大迭代 Epoch 次數
    random_state=888,                 # 確保結果可重複
    early_stopping=True,              # 啟用早停機制 (防止過擬合)
    validation_fraction=0.1,          # 自訓練集撥出 10% 做 Validation 驗證
    n_iter_no_change=15,              # 驗證集 Loss 連續 15 次沒下降即停止訓練
    verbose=False                     # 不列印詳細收斂細節
)

# 開始訓練模型
mlp.fit(X_train_scaled, Y_train)
print("   - 類神經網路訓練完畢！")
print(f"   - 實際訓練代數 (Epochs)：{len(mlp.loss_curve_)}")
print(f"   - 最終訓練 Loss 值：{mlp.loss_:.4f}")

# ==========================================
# 4. 模型效能評估 (Evaluation)
# ==========================================
print("\n[Step 4] 評估測試集效能（凸顯類神經網路分類效果）...")

# 對測試集進行預測
Y_pred = mlp.predict(X_test_scaled)
accuracy = accuracy_score(Y_test, Y_pred)
print(f"   - 測試集整體預測準確率 (Accuracy)：{accuracy * 100:.2f}%")

# 分類報告 (Precision, Recall, F1-Score)
target_names = ['0: 理性狀態 (Rational)', '1: 鴕鳥心態 (Ostrich)', '2: 過早落袋 (Premature)']
print("\n[Info] 詳細分類效能報告：")
print(classification_report(Y_test, Y_pred, target_names=target_names))

# ==========================================
# 5. 繪製圖表：訓練損失曲線與混淆矩陣
# ==========================================
print("\n[Step 5] 正在生成模型評估圖表...")

# (1) 繪製訓練損失曲線 (Loss Curve)
plt.figure(figsize=(8, 4))
plt.plot(mlp.loss_curve_, label='Training Loss', color='#1f77b4', linewidth=2)
plt.title('類神經網路訓練損失下降曲線 (Loss Curve)', fontsize=14, pad=10)
plt.xlabel('訓練代數 (Epochs)', fontsize=12)
plt.ylabel('損失值 (Loss)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=10)
loss_img_path = os.path.join(current_dir, 'training_loss_curve.png')
plt.savefig(loss_img_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"   - 訓練損失曲線已存至：{loss_img_path}")

# (2) 繪製混淆矩陣 (Confusion Matrix)
cm = confusion_matrix(Y_test, Y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title('測試集混淆矩陣 (Confusion Matrix)', fontsize=14, pad=15)
plt.xlabel('模型預測標籤', fontsize=12)
plt.ylabel('真實心理標籤', fontsize=12)
plt.xticks(rotation=15)
plt.yticks(rotation=0)
cm_img_path = os.path.join(current_dir, 'confusion_matrix.png')
plt.savefig(cm_img_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"   - 混淆矩陣熱力圖已存至：{cm_img_path}")

# 儲存訓練好的神經網路模型
model_save_path = os.path.join(current_dir, 'best_ann_model.joblib')
joblib.dump(mlp, model_save_path)
print(f"   - 類神經網路模型已成功儲存至：{model_save_path}")

# ==========================================
# 6. 真實性新數據驗證 (Holdout Validation)
# ==========================================
print("\n[Step 6] 啟動真實性「全新未見數據」驗證檢測...")
print("   - 模擬系統對接後，當天從真實券商與行情 API 抓取下來的全新 500 位投資人數據。")

# 生成全新未見過的 500 筆驗證數據 (與訓練集完全獨立)
np.random.seed(777) # 換個隨機種子以確保數據全新
num_holdout = 500

val_pnl = np.random.laplace(loc=-1.5, scale=9.0, size=num_holdout)
val_pnl = np.clip(val_pnl, -50.0, 50.0)

val_panic_sells = np.random.negative_binomial(n=2, p=0.45, size=num_holdout)
val_panic_sells = np.clip(val_panic_sells, 0, 10)

val_holding_scale = 45.0 + np.where(
    val_pnl < 0, 
    abs(val_pnl) * 2.0 + val_panic_sells * 5.0, 
    -np.sqrt(np.abs(val_pnl)) * 5.0
)
val_holding_scale = np.clip(val_holding_scale, 5, 200)
val_holding_days = np.random.exponential(scale=val_holding_scale)
val_holding_days = np.clip(val_holding_days, 1, 365).astype(int)

val_volatility = np.random.beta(a=2.0, b=5.0, size=num_holdout)

val_latent = np.random.normal(loc=0.5, scale=0.15, size=num_holdout) + (val_panic_sells / 25.0)
val_latent = np.clip(val_latent, 0, 1)

val_app_opens_base = 3 + (val_volatility * 12) + (val_latent * 8) + np.where(val_pnl < 0, np.sqrt(abs(val_pnl)) * 2.5, 0)
val_app_opens = np.random.poisson(lam=val_app_opens_base)
val_app_opens = np.clip(val_app_opens, 0, 50).astype(int)

# 依公式生成真實心理標籤 (作為標準答案)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

val_ostrich_score = -6.0 - (0.12 * val_pnl) + (0.012 * val_holding_days) + (0.08 * val_app_opens) + (0.3 * val_panic_sells) + (3.0 * val_latent)
val_premature_score = -7.0 + (0.18 * val_pnl) - (0.02 * val_holding_days) + (4.0 * val_volatility) + (0.06 * val_app_opens) + (0.25 * val_panic_sells)

val_prob_ostrich = sigmoid(val_ostrich_score)
val_prob_premature = sigmoid(val_premature_score)

val_labels = np.zeros(num_holdout, dtype=int)
for i in range(num_holdout):
    is_ostrich = np.random.binomial(1, val_prob_ostrich[i])
    is_premature = np.random.binomial(1, val_prob_premature[i])
    if is_ostrich and is_premature:
        val_labels[i] = np.random.choice([1, 2])
    elif is_ostrich:
        val_labels[i] = 1
    elif is_premature:
        val_labels[i] = 2
    else:
        val_labels[i] = 0

# 新驗證數據的 X 與 Y
X_holdout = pd.DataFrame({
    'unrealized_pnl': val_pnl.round(2),
    'holding_days': val_holding_days,
    'daily_app_opens': val_app_opens,
    'market_volatility': val_volatility.round(3),
    'historical_panic_sells': val_panic_sells
})
Y_holdout = val_labels

# 載入儲存的 Scaler 進行特徵轉換（完全模擬真實後端 API 的邏輯）
loaded_scaler = joblib.load(scaler_save_path)
X_holdout_scaled = loaded_scaler.transform(X_holdout)

# 載入模型並預測
loaded_mlp = joblib.load(model_save_path)
Y_holdout_pred = loaded_mlp.predict(X_holdout_scaled)

holdout_accuracy = accuracy_score(Y_holdout, Y_holdout_pred)
print(f"\n[Info] === 全新模擬真實數據驗證報告 ===")
print(f"   - 對全新的 {num_holdout} 位投資人進行線上偏誤分析，準確度為：{holdout_accuracy * 100:.2f}%")
print(f"   - 各狀態的預測統計：")
pred_counts = pd.Series(Y_holdout_pred).value_counts().rename(index={0: '理性狀態', 1: '鴕鳥心態', 2: '過早落袋'})
print(pred_counts)
print("====================================")

print("\n[Done] 學術數據與類神經網路實作階段圓滿成功！所有模型與評估圖表已就緒。")