import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 引入真實串接與量化分析模組
import broker_integration

# 取得目前檔案所在的資料夾，確保能讀取模型與縮放器
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'best_ann_model.joblib')
scaler_path = os.path.join(current_dir, 'scaler.joblib')

# 初始化 FastAPI
app = FastAPI(
    title="基於行為金融學與類神經網路 (ANN) 之交易偏誤即時診斷 API",
    description="結合 Yahoo Finance 大盤波動率、永豐金證券 Shioaji API 庫存與 APP 行為側錄日誌，提供即時推論與共情干預中繼服務。",
    version="2.0.0"
)

# 啟用 CORS 跨域支援
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 載入已訓練完成的模型與標準化縮放器
if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    raise RuntimeError("[Error] 找不到已訓練的模型或縮放器檔案！請先執行 train_ann.py。")

mlp = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# 定義請求與回傳資料格式
class PredictRequest(BaseModel):
    unrealized_pnl: float          # 帳面損益 (%)
    holding_days: int              # 持股天數
    daily_app_opens: int           # 當日查看APP次數
    market_volatility: float       # 大盤波動度
    historical_panic_sells: int    # 歷史衝動停損次數

class PredictResponse(BaseModel):
    state: int                     # 診斷狀態 (0, 1, 2)
    state_name: str                # 狀態中文名稱
    probabilities: list[float]     # 各狀態的機率分佈 (理性, 鴕鳥, 落袋)
    diagnose_text: str             # 行為金融學診斷語
    intervention_type: str         # 共情干預類型 (none, ostrich_shield, premature_strategy)

state_names = {
    0: "理性狀態 (Rational)",
    1: "鴕鳥心態 (Ostrich Effect)",
    2: "過早落袋 (Premature Selling)"
}

state_descriptions = {
    0: "您的交易心理目前非常健康、理性，能冷靜面對目前的市場波動與損益，請繼續保持目前的客觀步調。",
    1: "診斷發現您有典型的「鴕鳥效應」偏誤！您面臨了較重大的帳面虧損，且頻繁點開 APP（高焦慮）卻抗拒做出理性的倉位管理。您試圖以「拒絕面對」來逃避痛苦。建議您立即啟動心理防護，退場休息，切勿盲目死扛。",
    2: "診斷發現您有「過早落袋為安」偏誤！由於目前處於小幅獲利中，加上大盤高波動，讓您過度焦慮並急於賣出以尋求安全感。這會使您無法賺取大波段的利潤。建議您制訂移動止盈，理智控制倉位。"
}

# ==========================================
# API 路由 1: 類神經網路預測接口
# ==========================================
@app.post("/api/predict", response_model=PredictResponse)
def predict_cognitive_state(req: PredictRequest):
    try:
        # 1. 將前端輸入資料打包成 DataFrame
        input_data = pd.DataFrame([{
            'unrealized_pnl': req.unrealized_pnl,
            'holding_days': req.holding_days,
            'daily_app_opens': req.daily_app_opens,
            'market_volatility': req.market_volatility,
            'historical_panic_sells': req.historical_panic_sells
        }])
        
        # 2. 進行標準化特徵縮放
        input_scaled = scaler.transform(input_data)
        
        # 3. 使用類神經網路模型進行預測與機率計算
        pred_class = int(mlp.predict(input_scaled)[0])
        pred_probs = mlp.predict_proba(input_scaled)[0].tolist()
        
        # 4. 根據預測狀態設定共情干預觸發類型
        if pred_class == 1 and pred_probs[1] >= 0.65:
            intervention_type = "ostrich_shield"       # 觸發鴕鳥心態防護罩
        elif pred_class == 2 and pred_probs[2] >= 0.50:
            intervention_type = "premature_strategy"   # 觸發過早落袋策略器
        else:
            intervention_type = "none"                 # 理性狀態
            
        return PredictResponse(
            state=pred_class,
            state_name=state_names[pred_class],
            probabilities=pred_probs,
            diagnose_text=state_descriptions[pred_class],
            intervention_type=intervention_type
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"API 預測失敗: {str(e)}")

# ==========================================
# API 路由 2: APP 行為日誌無感側錄接口 (True Telemetry)
# ==========================================
@app.post("/api/telemetry/app-open")
def record_app_open():
    """
    每次使用者打開 APP 或刷新頁面時，前端自動調用此 API。
    後端會在本機 telemetry_db.json 中記錄累加今日查看次數，並回傳最新的總次數。
    """
    try:
        new_count = broker_integration.record_and_get_app_opens()
        return {
            "status": "success",
            "date": str(broker_integration.datetime.date.today()),
            "daily_app_opens": new_count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"側錄日誌寫入失敗: {str(e)}")

# ==========================================
# API 路由 3: 證券商一鍵綁定 & 行情真串接接口 (True Broker Sync)
# ==========================================
@app.get("/api/broker-sync")
def broker_sync():
    """
    100% 真實串接與量化回溯！
    - 持股損益 & 持股天數：串接永豐金證券 Shioaji API (或本地高擬真沙盒)
    - 歷史衝動停損次數：分析歷史委託成交明細，透過回溯過濾器計算
    - 大盤年化波動度：動態串接 Yahoo Finance 下載台灣加權指數 (^TWII) 計算標準差
    - 今日查看 APP 次數：讀取本地側錄日誌
    """
    try:
        print("[API] 啟動真實第三方資料同步流程...")
        
        # A. 串接永豐金證券 / 本地沙盒拉取持股與回溯數據
        broker_data = broker_integration.fetch_broker_data()
        
        # B. 串接 Yahoo Finance 即時計算大盤歷史波動度
        market_vol = broker_integration.calculate_real_market_volatility()
        
        # C. 讀取側錄日誌取得今日查看次數
        app_opens = broker_integration.get_current_app_opens()
        # 若為0次（如首度登入），則給予基礎側錄值 1 次
        if app_opens == 0:
            app_opens = broker_integration.record_and_get_app_opens()
            
        synced_data = {
            "unrealized_pnl": broker_data["unrealized_pnl"],
            "holding_days": broker_data["holding_days"],
            "daily_app_opens": app_opens,
            "market_volatility": market_vol,
            "historical_panic_sells": broker_data["historical_panic_sells"]
        }
        
        return {
            "status": "success",
            "message": "已成功對接永豐金證券 API、Yahoo Finance 與行為日誌，數據同步完成！",
            "data": synced_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"第三方數據同步失敗: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("[API] 正在啟動升級版 FastAPI 後端伺服器...")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
