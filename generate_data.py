import pandas as pd
import numpy as np
import os

num_samples = 5000
np.random.seed(999)

# 1. 生成 5 個輸入特徵 (X)
# (1) 帳面損益 %: 尖峰肥尾
unrealized_pnl = np.random.laplace(loc=-2.0, scale=10.0, size=num_samples)
unrealized_pnl = np.clip(unrealized_pnl, -50.0, 50.0)

# (2) 歷史衝動停損次數: 模擬個人心理抗壓度 (0 到 10)
# 偏向低次數，但少數人抗壓極低
historical_panic_sells = np.random.negative_binomial(n=2, p=0.4, size=num_samples)
historical_panic_sells = np.clip(historical_panic_sells, 0, 10)

# (3) 持股天數 (處置效應影響): 虧損死撐、獲利急賣，且個人心理素質越差(歷史停損高)死撐時間越極端
holding_scale = 45.0 + np.where(
    unrealized_pnl < 0, 
    abs(unrealized_pnl) * 2.0 + historical_panic_sells * 5.0, # 虧損且抗壓差 -> 死抱不放 (鴕鳥)
    -np.sqrt(np.abs(unrealized_pnl)) * 5.0
)
holding_scale = np.clip(holding_scale, 5, 200)
holding_days = np.random.exponential(scale=holding_scale)
holding_days = np.clip(holding_days, 1, 365).astype(int)

# (4) 大盤波動度: Beta 分佈
market_volatility = np.random.beta(a=2.0, b=5.0, size=num_samples)

# 潛在焦慮體質 (隱藏變數，不寫入 CSV)
latent_anxiety = np.random.normal(loc=0.5, scale=0.15, size=num_samples) + (historical_panic_sells / 25.0)
latent_anxiety = np.clip(latent_anxiety, 0, 1)

# (5) 當日查看APP次數: 損益越慘、波動越大、歷史衝動越高 -> 查看次數越多
app_opens_base = 3 + (market_volatility * 12) + (latent_anxiety * 8) + np.where(unrealized_pnl < 0, np.sqrt(abs(unrealized_pnl)) * 2.5, 0)
app_opens = np.random.poisson(lam=app_opens_base)
app_opens = np.clip(app_opens, 0, 50).astype(int)

# 2. 透過 Sigmoid 計算非線性決策機率 (Y)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Label 1 鴕鳥心態分數: 嚴重的帳面虧損、持股極久、狂看APP、抗壓極低
ostrich_score = -6.0 \
                - (0.12 * unrealized_pnl) \
                + (0.012 * holding_days) \
                + (0.08 * app_opens) \
                + (0.3 * historical_panic_sells) \
                + (3.0 * latent_anxiety)

# Label 2 過早落袋分數: 帳面微幅獲利、大盤高波動、狂看APP、高抗壓差（歷史停損多代表沉不住氣）
premature_score = -7.0 \
                  + (0.18 * unrealized_pnl) \
                  - (0.02 * holding_days) \
                  + (4.0 * market_volatility) \
                  + (0.06 * app_opens) \
                  + (0.25 * historical_panic_sells)

prob_ostrich = sigmoid(ostrich_score)
prob_premature = sigmoid(premature_score)

# 3. 標籤化與注入噪聲
labels = np.zeros(num_samples, dtype=int)
for i in range(num_samples):
    is_ostrich = np.random.binomial(1, prob_ostrich[i])
    is_premature = np.random.binomial(1, prob_premature[i])
    
    if is_ostrich and is_premature:
        labels[i] = np.random.choice([1, 2])
    elif is_ostrich:
        labels[i] = 1
    elif is_premature:
        labels[i] = 2
    else:
        labels[i] = 0

# 隨機噪聲：3% 隨機決策 (模擬投資人當天心情起伏或隨機跟風交易)
noise_mask = np.random.rand(num_samples) < 0.03
labels[noise_mask] = np.random.choice([0, 1, 2], size=np.sum(noise_mask))

# 4. 儲存 CSV
data = pd.DataFrame({
    'unrealized_pnl': unrealized_pnl.round(2),
    'holding_days': holding_days,
    'daily_app_opens': app_opens,
    'market_volatility': market_volatility.round(3),
    'historical_panic_sells': historical_panic_sells,
    'cognitive_state': labels
})

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, 'investor_behavior_5features.csv')
data.to_csv(csv_path, index=False)

print("[Success] 成功生成專題專用 5 特徵行為數據庫！")
print(f"檔案已儲存至絕對路徑：{csv_path}")
print("各標籤分佈狀況：\n", data['cognitive_state'].value_counts(normalize=True).round(3))