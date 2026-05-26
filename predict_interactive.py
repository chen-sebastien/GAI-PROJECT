import os
import joblib
import pandas as pd
import numpy as np

# 取得目前檔案所在的資料夾
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'best_ann_model.joblib')
scaler_path = os.path.join(current_dir, 'scaler.joblib')

# ==========================================
# 載入模型與縮放器
# ==========================================
if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    print("[Error] 找不到已訓練的模型或縮放器檔案！請先運行 train_ann.py 進行模型訓練。")
    exit(1)

# 載入
scaler = joblib.load(scaler_path)
mlp = joblib.load(model_path)

state_names = {
    0: "理性狀態 (Rational State)",
    1: "鴕鳥心態 (Ostrich Effect Bias)",
    2: "過早落袋 (Premature Selling Bias)"
}

state_descriptions = {
    0: "您的交易心理非常健康、理性，能客觀面對目前的市場狀況與帳戶損益，沒有出現明顯的認知偏差。",
    1: "您目前帳戶虧損較重，且頻繁打開 APP 查看卻抗拒做決策。這表現出典型的「鴕鳥效應」——用拒絕面對真實虧損來逃避焦慮，建議您閉眼暫離螢幕，制定客觀的紀律停損單。",
    2: "您目前處於微幅獲利中，但大盤的高波動引發了您的極度恐慌，導致您急於將獲利落袋為安。這會讓您錯失大波段利潤，建議採用「分批出場」或「移動止盈」來安撫情緒。"
}

print("=" * 60)
print("🧠 歡迎使用：類神經網路 (ANN) 投資人交易偏誤即時診斷系統 🧠")
print("  請輸入您當下的庫存與市場指標，神經網路將為您診斷心理偏誤狀態")
print("=" * 60)

while True:
    try:
        print("\n--- 請輸入以下 5 個特徵指標 (輸入 q 退出) ---")
        
        # 1. 帳面損益
        pnl_in = input("1. 帳面損益 % (範圍 -50 到 50，例如 -25 代表賠 25%): ")
        if pnl_in.lower() == 'q': break
        pnl = float(pnl_in)
        if not (-50 <= pnl <= 50):
            print("[警告] 損益建議在 -50% 到 50% 之間，這能獲得最精準的診斷。")
            
        # 2. 持股天數
        days_in = input("2. 持股天數 (範圍 1 到 365 天): ")
        if days_in.lower() == 'q': break
        days = int(days_in)
        
        # 3. 當日查看APP次數
        opens_in = input("3. 當日查看 APP 次數 (範圍 0 到 50 次，代表焦慮度): ")
        if opens_in.lower() == 'q': break
        opens = int(opens_in)
        
        # 4. 大盤波動度
        vol_in = input("4. 大盤波動度 (範圍 0.0 到 1.0，0 代表平靜，1 代表極度恐慌暴跌/暴漲): ")
        if vol_in.lower() == 'q': break
        vol = float(vol_in)
        
        # 5. 歷史衝動停損次數
        panic_in = input("5. 歷史衝動停損次數 (範圍 0 到 10 次，代表個人抗壓性): ")
        if panic_in.lower() == 'q': break
        panic = int(panic_in)
        
        # 整理為 DataFrame 格式（特徵順序必須與訓練時完全一致）
        input_data = pd.DataFrame([{
            'unrealized_pnl': pnl,
            'holding_days': days,
            'daily_app_opens': opens,
            'market_volatility': vol,
            'historical_panic_sells': panic
        }])
        
        # 進行與訓練時相同的標準化特徵縮放
        input_scaled = scaler.transform(input_data)
        
        # 送入神經網路進行前向傳播 (Forward Propagation) 推論
        pred_class = mlp.predict(input_scaled)[0]
        pred_probs = mlp.predict_proba(input_scaled)[0] # 取得各分類的機率
        
        # 輸出診斷結果
        print("\n" + "=" * 50)
        print("🔮 【神經網路診斷報告】 🔮")
        print("=" * 50)
        print(f"▶ 診斷狀態：{state_names[pred_class]}")
        print(f"▶ 機率分佈：")
        print(f"   - 理性狀態 (Label 0)：{pred_probs[0]*100:.2f}%")
        print(f"   - 鴕鳥心態 (Label 1)：{pred_probs[1]*100:.2f}%")
        print(f"   - 過早落袋 (Label 2)：{pred_probs[2]*100:.2f}%")
        print("-" * 50)
        print(f"▶ 行為金融學診斷分析：")
        print(state_descriptions[pred_class])
        print("=" * 50)
        
    except ValueError:
        print("[Error] 輸入格式錯誤！請輸入正確的數字。")
    except Exception as e:
        print(f"[Error] 診斷過程出錯: {e}")

print("\n感謝使用交易心理偏誤即時診斷系統！")
