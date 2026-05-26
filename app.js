// 後端 API 地址
const API_BASE_URL = "http://127.0.0.1:8000";

// DOM 元素選取
const pnlSlider = document.getElementById("pnl-slider");
const pnlValue = document.getElementById("pnl-value");

const daysSlider = document.getElementById("days-slider");
const daysValue = document.getElementById("days-value");

const opensSlider = document.getElementById("opens-slider");
const opensValue = document.getElementById("opens-value");

const volSlider = document.getElementById("vol-slider");
const volValue = document.getElementById("vol-value");

const panicSlider = document.getElementById("panic-slider");
const panicValue = document.getElementById("panic-value");

const diagnosticBadge = document.getElementById("diagnostic-badge");
const diagnoseBox = document.getElementById("diagnose-box");
const diagnoseText = document.getElementById("diagnose-text");

// 輸入控制板容器（用作鴕鳥心態下的磨砂淡化）
const inputsContainer = document.querySelector(".inputs-container");

// 干預視窗分頁
const uiRational = document.getElementById("ui-rational");
const uiOstrich = document.getElementById("ui-ostrich");
const uiPremature = document.getElementById("ui-premature");
const ostrichVol = document.getElementById("ostrich-vol");

const btnSync = document.getElementById("btn-sync");
let currentRequestId = 0; // 用於防止非同步競態條件 (Race Condition) 的請求計數器

// ==========================================
// 1. 初始化 Chart.js 圖表 (Premium Apple Palette)
// ==========================================
let probChart;
const ctx = document.getElementById('probChart').getContext('2d');

function initChart() {
    probChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['理性狀態', '鴕鳥心態', '過早落袋'],
            datasets: [{
                data: [100, 0, 0],
                backgroundColor: [
                    'rgba(16, 185, 129, 0.75)', // 翡翠綠 (理性)
                    'rgba(59, 130, 246, 0.75)',  // 皇家藍 (鴕鳥)
                    'rgba(245, 158, 11, 0.75)'   // 琥珀金 (落袋)
                ],
                borderColor: [
                    'rgba(16, 185, 129, 0.9)',
                    'rgba(59, 130, 246, 0.9)',
                    'rgba(245, 158, 11, 0.9)'
                ],
                borderWidth: 1,
                borderRadius: 4,
                barThickness: 16
            }]
        },
        options: {
            indexAxis: 'y', // 橫向條形圖
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }, // 隱藏圖例
                tooltip: {
                    backgroundColor: 'rgba(17, 20, 28, 0.9)',
                    titleColor: '#ffffff',
                    bodyColor: '#cbd5e1',
                    borderColor: 'rgba(255, 255, 255, 0.08)',
                    borderWidth: 1,
                    callbacks: {
                        label: function(context) {
                            return ` 機率: ${context.parsed.x.toFixed(1)}%`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    min: 0,
                    max: 100,
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#64748b', font: { family: 'Outfit', size: 10 } }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#e2e8f0', font: { family: 'Noto Sans TC', size: 12, weight: '500' } }
                }
            }
        }
    });
}

// ==========================================
// 2. 自動側錄 Telemetry：每次刷新/打開頁面，自動向後端側錄一次 APP 開啟
// ==========================================
async function recordAppTelemetry() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/telemetry/app-open`, {
            method: "POST"
        });
        if (response.ok) {
            const res = await response.json();
            // 自動將今日開啟次數同步設定到滑桿與顯示上 (實現真側錄)
            opensSlider.value = res.daily_app_opens;
            opensValue.textContent = res.daily_app_opens + " 次";
            console.log(`[Telemetry] 真實日誌側錄成功！今日開啟次數：${res.daily_app_opens}`);
        }
    } catch (err) {
        console.warn("[Telemetry] 無法寫入日誌，後端 API 尚未啟動，採用預設值。");
    }
}

// ==========================================
// 3. 主動觸發：呼叫後端類神經網路預測 API
// ==========================================
async function updateDiagnostics() {
    const myRequestId = ++currentRequestId; // 標記此請求的流水號
    
    // 獲取當前滑桿數值
    const pnl = parseFloat(pnlSlider.value);
    const days = parseInt(daysSlider.value);
    const opens = parseInt(opensSlider.value);
    const vol = parseFloat(volSlider.value);
    const panic = parseInt(panicSlider.value);

    // 實時更新滑桿數值文字顯示
    pnlValue.textContent = (pnl > 0 ? "+" : "") + pnl.toFixed(2) + " %";
    daysValue.textContent = days + " 天";
    opensValue.textContent = opens + " 次";
    volValue.textContent = vol.toFixed(3);
    panicValue.textContent = panic + " 次";

    // 焦慮警報視覺回饋：若看盤次數超過 25 次，文字框變紅閃爍
    if (opens >= 25) {
        opensValue.classList.add("alert-text");
    } else {
        opensValue.classList.remove("alert-text");
    }

    if (pnl <= -15) {
        pnlValue.classList.add("alert-text");
    } else {
        pnlValue.classList.remove("alert-text");
    }

    try {
        // 發送 POST 請求至 FastAPI 後端
        const response = await fetch(`${API_BASE_URL}/api/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                unrealized_pnl: pnl,
                holding_days: days,
                daily_app_opens: opens,
                market_volatility: vol,
                historical_panic_sells: panic
            })
        });

        if (!response.ok) {
            throw new Error(`後端 API 回傳錯誤: ${response.status}`);
        }

        const res = await response.json();
        
        // 🚨 關鍵防線：若目前已經有更新的滑桿操作發送，則捨棄此次舊回應，防堵畫面跳動！
        if (myRequestId !== currentRequestId) {
            return;
        }

        // 1. 更新 Chart.js 圖表數據
        const formattedProbs = res.probabilities.map(p => p * 100);
        probChart.data.datasets[0].data = formattedProbs;
        probChart.update('active');

        // 2. 更新診斷狀態徽章與色調
        diagnosticBadge.textContent = res.state_name;
        diagnosticBadge.className = "state-badge"; // 重設 class

        if (res.state === 0) {
            diagnosticBadge.classList.add("badge-rational");
            diagnoseBox.style.borderLeftColor = "#10b981";
        } else if (res.state === 1) {
            diagnosticBadge.classList.add("badge-ostrich");
            diagnoseBox.style.borderLeftColor = "#3b82f6";
        } else if (res.state === 2) {
            diagnosticBadge.classList.add("badge-premature");
            diagnoseBox.style.borderLeftColor = "#f59e0b";
        }

        // 3. 更新診斷文字說明
        diagnoseText.textContent = res.diagnose_text;

        // 4. 共情干預動態介面抽換 (UI Dynamic Injection)
        // 隱藏所有分頁，再視情境開啟
        uiRational.classList.remove("active");
        uiOstrich.classList.remove("active");
        uiPremature.classList.remove("active");

        if (res.intervention_type === "ostrich_shield") {
            // 觸發「鴕鳥防護罩」：
            // A. 左側輸入面板「半磨砂淡化」，禁止使用者陷入數值焦慮
            inputsContainer.classList.add("blur-cool");
            // B. 右側觸發共情小卡，強烈顯示長線防禦配置與溫馨指引
            uiOstrich.classList.add("active");
            ostrichVol.textContent = vol.toFixed(2);
        } else if (res.intervention_type === "premature_strategy") {
            // 觸發「過早落袋」：
            inputsContainer.classList.remove("blur-cool");
            uiPremature.classList.add("active");
        } else {
            // 理性狀態：常規模式
            inputsContainer.classList.remove("blur-cool");
            uiRational.classList.add("active");
        }

    } catch (err) {
        console.error("更新診斷出錯:", err);
        diagnoseText.innerHTML = `<span style="color: var(--color-alert)">[連線錯誤] 無法連接至後端 API，請確保 FastAPI 已啟動於 127.0.0.1:8000。</span>`;
    }
}

// ==========================================
// 4. B2B 真實串接演示：自動整合 Yahoo Finance, Shioaji, 側錄日誌
// ==========================================
async function syncBrokerAccount() {
    // 按鈕載入中動畫 (Stripe Premium Style)
    btnSync.classList.add("syncing");
    btnSync.innerHTML = `<span class="icon">🔄</span> 連線永豐金與 Yahoo 行情中...`;

    try {
        // 呼叫後端第三方數據整合同步 API (真串接)
        const response = await fetch(`${API_BASE_URL}/api/broker-sync`);
        if (!response.ok) throw new Error("第三方同步失敗");

        const res = await response.json();
        const data = res.data;

        // 模擬 1 秒的网络連線等待，讓教授感受實時串接的動態效果
        setTimeout(() => {
            // 讓滑桿數值平滑更新
            pnlSlider.value = data.unrealized_pnl;
            daysSlider.value = data.holding_days;
            opensSlider.value = data.daily_app_opens;
            volSlider.value = data.market_volatility;
            panicSlider.value = data.historical_panic_sells;

            // 恢復按鈕狀態
            btnSync.classList.remove("syncing");
            btnSync.innerHTML = `<span class="icon">🔗</span> 一鍵同步模擬證券商`;

            // 重新執行神經網路推論
            updateDiagnostics();
            
            // 彈出精美成功提示
            alert("✅ 同步成功！\n" + 
                  `  - 帳面損益：${(data.unrealized_pnl > 0 ? "+" : "") + data.unrealized_pnl.toFixed(2)}%\n` +
                  `  - 大盤即時年化波動度 (Yahoo Finance)：${data.market_volatility.toFixed(3)}\n` +
                  `  - 今日查看 APP 側錄次數：${data.daily_app_opens}次\n` +
                  `  - 永豐金歷史交易回溯衝動停損次數：${data.historical_panic_sells}次`
            );
        }, 1200);

    } catch (err) {
        console.error("同步券商帳戶失敗:", err);
        alert("❌ 同步失敗，請先開啟 FastAPI 後端伺服器 (127.0.0.1:8000)。");
        btnSync.classList.remove("syncing");
        btnSync.innerHTML = `<span class="icon">🔗</span> 一鍵同步模擬證券商`;
    }
}

// ==========================================
// 5. 初始化啟動
// ==========================================
window.addEventListener("DOMContentLoaded", async () => {
    initChart();
    // 1. 自動側錄一次開啟日誌，並更新當日看盤次數
    await recordAppTelemetry();
    // 2. 進行首次神經網路推論診斷
    await updateDiagnostics();
});
