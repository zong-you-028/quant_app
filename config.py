# -*- coding: utf-8 -*-
"""
config.py - 集中管理所有可調參數(paths / MACD / 五分類 / 特徵欄位 / 倉位對照)
所有模組都從這裡讀參數,維持低耦合、單一來源(single source of truth)。
"""
import os
import sys
import json
import datetime as _dt

# ---------------------------------------------------------------------------
# 路徑設定 (paths)
# 打包(flet pack / PyInstaller)後 __file__ 位於每次啟動都不同的臨時解壓目錄,
# 資料庫必須改放「執行檔旁」的穩定位置,否則紀錄/行情每次開啟都會消失。
# ---------------------------------------------------------------------------
if getattr(sys, "frozen", False):                                # 打包後的 .exe
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:                                                            # 一般開發模式
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# `APP_DATA_DIR` lets a hosted deployment put its SQLite database on a
# persistent volume. Keeping the local default preserves desktop behaviour.
DATA_DIR = os.environ.get("APP_DATA_DIR", os.path.join(BASE_DIR, "data"))
DB_PATH = os.path.join(DATA_DIR, "market.db")                   # SQLite 資料庫檔
os.makedirs(DATA_DIR, exist_ok=True)                            # 確保 data 目錄存在

# ---------------------------------------------------------------------------
# 資料來源 (data source)
#   "finmind"   -> 抓真實台股(FinMind 免費 API,免 token 即可少量使用)
#   "synthetic" -> 產生合成資料(離線/無網路時用)
# 真實資料抓取失敗(代號錯誤、無網路、超過免費額度)時,
# 若 FALLBACK_TO_SYNTHETIC=True 會自動退回合成資料,確保系統不中斷。
# ---------------------------------------------------------------------------
DATA_SOURCE = "finmind"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "")   # 有 token 額度更高;留空亦可
FINMIND_START = "2015-01-01"                            # 抓取起始日(越長訓練越穩)
FALLBACK_TO_SYNTHETIC = False                           # 真實行情失敗時回報，避免合成價格進入選股

# ---------------------------------------------------------------------------
# 還原股價 / 公司行動調整 (back-adjustment for corporate actions)
#   免費版 FinMind 只給「未還原」股價(TaiwanStockPrice),除權息/股票分割/減資
#   會在除權息日造成價格大幅跳空,污染 MACD 特徵與報酬(ret)。
#   台股單日漲跌幅上限 ±10%,故任何「收盤對收盤」跳動超過此門檻者,
#   一定是公司行動(或資料錯誤)而非真實交易 -> 以比例回溯還原歷史價格,
#   讓報酬序列連續(最新價維持市場原值,只調整歷史價)。
# ---------------------------------------------------------------------------
CA_JUMP_THRESHOLD = 0.11      # 收盤對收盤跳動超過 ±11% 視為公司行動(>台股 ±10% 上限)

# ---------------------------------------------------------------------------
# MACD 參數 (12 / 26 / 9 為市場慣例)
# ---------------------------------------------------------------------------
MACD_FAST = 12      # 快速 EMA 期數
MACD_SLOW = 26      # 慢速 EMA 期數
MACD_SIGNAL = 9     # DEA(signal line)的 EMA 期數

# ---------------------------------------------------------------------------
# 標籤(label)相關參數
# ---------------------------------------------------------------------------
FUTURE_N = 20           # 未來 N 日報酬視窗(僅用於貼標籤,絕不可進特徵)
                        # 20 ≈ 1 個月:訓練模型預測「約一個月」的波段方向,
                        # 配合短持有(關閉順勢濾網)做 1~2 月的短期波段。
RANK_WINDOW = 120       # 價格位階的 rolling 百分位視窗(約半年交易日)
RET_HIGH_Q = 0.7        # 報酬高分位門檻(>= 此分位視為強勢)
RET_LOW_Q = 0.3         # 報酬低分位門檻(<= 此分位視為弱勢)
POS_HIGH = 0.7          # 價格高位階門檻(rolling 百分位)
POS_LOW = 0.3           # 價格低位階門檻(rolling 百分位)

# ---------------------------------------------------------------------------
# 特徵欄位順序(固定!train 與 predict 必須完全一致,避免欄位錯位)
# 全部來自「當下或過去」資訊,不含任何未來報酬,避免 data leakage。
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "dif",              # MACD 的 DIF = EMA12 - EMA26
    "dea",              # DEA = EMA9(DIF)
    "osc",             # OSC(柱狀體) = DIF - DEA
    "dif_slope",        # DIF 斜率(diff)
    "dea_slope",        # DEA 斜率(diff)
    "osc_slope",        # OSC 斜率(diff)
    "osc_sign",         # OSC 正負號(1 / -1 / 0)
    "dif_above_dea",    # DIF 是否站上 DEA(1 / 0)
    "chip_ratio",       # 集保大戶集中度 = big_shares / total_shares
    "chip_ratio_chg",   # 集中度週變化率 pct_change()
    "chip_ratio_mom",   # 集中度 4 週動能(rolling 變化)
    # --- 動能 / 趨勢 / 波動 / 量能(2024 補強:讓模型學會順勢)---
    "mom_5",            # 5 日動能(短期報酬)
    "mom_20",           # 20 日動能(月線報酬)
    "mom_60",           # 60 日動能(季線報酬)
    "rsi_14",           # RSI(14)相對強弱(0~100,/100 正規化前)
    "sma_gap",          # 收盤相對 60 日均線乖離 = close/SMA60 - 1
    "trend",            # 趨勢強度 = SMA_fast/SMA_slow - 1(>0 多頭排列)
    "trend_up",         # 多頭排列旗標(SMA_fast > SMA_slow,1/0)
    "vol_20",           # 20 日報酬波動度(風險狀態)
    "bb_pos",           # 布林通道位置 %b =(close-MA20)/(2σ)
    "vol_ratio",        # 量能比 = volume/SMA(volume,20) - 1
]

# ---------------------------------------------------------------------------
# 五元分類(0~4)定義:名稱、台股慣例顏色(紅漲綠跌)
# SIGNAL_MAP[code] = (中文名稱, 十六進位顏色)
# ---------------------------------------------------------------------------
SIGNAL_MAP = {
    4: ("強烈買進", "#D32F2F"),   # 深紅:最強多方
    3: ("偏多佈局", "#F4511E"),   # 橘紅:偏多
    2: ("中性觀望", "#9E9E9E"),   # 灰:中性
    1: ("逢高獲利", "#43A047"),   # 綠:偏空(台股綠=跌)
    0: ("強烈賣出", "#1B5E20"),   # 深綠:最強空方
}

# ---------------------------------------------------------------------------
# 倉位對照(position mapping):訊號碼 -> 目標倉位動作
# 1 與 2 為「路徑相依(path-dependent)」,需在回測迴圈中依當前倉位計算,
# 故此處標記為特殊字串,實際數值在 backtest_engine 內處理。
# ---------------------------------------------------------------------------
POSITION_MAP = {
    4: 1.0,          # 強烈買進 -> 滿倉
    3: 0.5,          # 偏多佈局 -> 半倉
    2: "hold",       # 中性觀望 -> 維持當前倉位(path-dependent)
    1: "halve",      # 逢高獲利 -> 當前倉位砍半(path-dependent)
    0: 0.0,          # 強烈賣出 -> 平倉(allow_short 時可反手作空)
}

# ---------------------------------------------------------------------------
# 倉位模式 (position mode):分批進出,避免「全買 / 全賣」
#   "incremental":每個訊號只「加碼 / 減碼」一個級距(分批進出、金字塔式),
#                 倉位在 [POSITION_MIN, POSITION_MAX] 間漸進移動,不會一次全進全出。
#   "target":     舊行為(直接跳到目標倉位:4->滿、0->空)。
# POSITION_STEP[訊號] = 當日倉位變動量(正=加碼、負=減碼、0=不動)。
# ---------------------------------------------------------------------------
POSITION_MODE = "incremental"
POSITION_STEP = {
    4: 0.50,         # 強烈買進 -> 加碼 50%
    3: 0.25,         # 偏多佈局 -> 加碼 25%
    2: 0.0,          # 中性觀望 -> 不動
    1: -0.25,        # 逢高獲利 -> 減碼 25%
    0: -0.50,        # 強烈賣出 -> 減碼 50%
}
POSITION_MAX = 1.0   # 最大倉位(滿倉;不開槓桿)
POSITION_MIN = 0.0   # 最小倉位(allow_short=True 時改用 -1.0 放空)

# 最大持有天數(短期波段):一筆持倉超過 N 個交易日強制平倉,並鎖倉到訊號退燒。
# 約 1~2 個月 = 20~44 交易日;取 40(~2 個月)為上限,避免單筆抱成數個月。
# 設為 0 或 None 則不啟用(回到趨勢跟隨可長抱)。
# 註:實測在強趨勢股(如 2308 一年漲 5 倍)會 77% 時間空手、完全錯過漲幅 ——
#     短波段的代價就是錯過大趨勢。要「吃到漲幅」改 0(關閉)+ 開順勢濾網續抱。
MAX_HOLD_DAYS = 0    # 0=讓贏家續抱(捕捉趨勢);40=強制 1~2 月短波段(會錯過大漲)

# ---------------------------------------------------------------------------
# 績效評估視窗 (evaluation window)
#   模型需要長歷史(2015~)訓練才穩,但「展示給使用者的 KPI / 權益曲線」
#   應該對齊「實際操作的時間尺度」。做短期波段(持有 1~2 月)時,用 5~10 年
#   去年化報酬會把早年的長期複利混進來,失真。
#   故 KPI(年化報酬 / 最大回撤 / 勝率)與圖表一律只取「最近 EVAL_LOOKBACK_DAYS 天」
#   重新計算(權益曲線在視窗起點重新歸一為 1.0),讓數字與短線操作一致。
#   設為 0 或 None 則沿用全期(長抱趨勢跟隨者改回 0 即可看完整歷史)。
EVAL_LOOKBACK_DAYS = 365   # 短期波段:只看近一年績效(與圖表同視窗)

# ---------------------------------------------------------------------------
# 勝率掃描 / 預期點位 (screener)
# ---------------------------------------------------------------------------
# 觀察清單:掃描這些標的,依回測勝率排序取前 SCAN_TOP_K 支。
# (台股權值股代號;可自行增減。TEST 為合成資料,不放入掃描。)
WATCHLIST = [
    "2330", "2317", "2454", "2308", "2303",
    "2412", "2882", "2881", "1301", "2603",
]
SCAN_TOP_K = 5             # 取勝率最高的前幾支
STRONG_BUY_SIGNAL = 4      # 「強烈買進」訊號碼;掃描只挑此訊號的標的

# ---------------------------------------------------------------------------
# 相對強弱輪動 (cross-sectional momentum rotation) —— 主策略骨幹
#   實測(10 檔權值股 2015~,含成本):每 ROTATION_REBAL_DAYS 天把資金等權
#   配置到「ROTATION_MOM_DAYS 日動能最強的前 ROTATION_TOP_K 檔」,
#   CAGR 37% vs 大盤代理(等權買進持有)17.8%,最大回撤相當(~-27%)。
#   單檔擇時(ML/均值回歸/動能)長線打不贏死抱;輪動靠「永遠押當下最強的幾檔」
#   賺相對強弱溢酬,是正統打敗指數的方式,且每月換股≈短波段(持有 1~2 月)。
# ---------------------------------------------------------------------------
ROTATION_MOM_DAYS = 60      # 動能視窗(60 日≈季線報酬;實測最穩健)
# 跳過最近 N 日(短期反轉):排名用 P[t-skip]/P[t-mom_days] - 1,最近 skip 日的
# 漲跌視為雜訊不計入。signal_lab 實測:skip10 在 40/60/80/120 四種回看視窗全部
# 優於不跳(去偏池 Sharpe 1.00→1.13、OOS 1.21→1.43),且為文獻經典作法(12-2 動能)。
# 注意:絕對動能「閘門」仍用不跳的原始動能(與實驗設定一致)。設 0 = 關閉。
ROTATION_SKIP_DAYS = 10
# App 統一使用 core.strategy_models.ACTIVE_MODEL_ID 的低換手多視窗模型。
# 歷史候選只保留於研究重播，不提供模式切換。
# 持有檔數:分散 8 檔搭「廣泛 50 檔池」是「可靠贏大盤」的版本(動能 factor 浮得出來、
# 不被個股雜訊蓋過)。實測 k=8:MDD -36.6%、12 年贏大盤 9 年。用零股即可小資金鋪滿。
# (想集中賭 3 支高變異,改 ROTATION_TOP_K=3 + ROTATION_USE_UNIVERSE=False。)
ROTATION_TOP_K = 8          # 同時持有最強的前幾檔(等權;分散版)
ROTATION_EXECUTION_LAG = 2  # Data t -> available t+1 -> execute at t+2 open
ROTATION_REBAL_DAYS = 20    # 換股週期(交易日;20≈1 個月)
ROTATION_SLOT_AMOUNT = 30000  # 每檔建議投入金額(等權;新台幣)
ROTATION_STOP_PCT = 0.08      # 固定%停損(僅作 ATR 算不出時的退路)
ROTATION_TAKE_PCT = 0.20      # 固定%停利(僅作 ATR 算不出時的退路)
# 波動式停損停利(ATR):取代固定 %。動能股波動大,固定 -8% 會被單日雜訊洗掉;
# 改成「停損 = 現價 − STOP_ATR_MULT × ATR」,波動大的股票停損自動放寬、小的收緊。
#   ATR(平均真實區間)= 近 N 日「最高-最低/跳空」的平均,代表這檔「平常一天動多少」。
ROTATION_ATR_WINDOW = 14
ROTATION_STOP_ATR_MULT = 3.0  # 停損 = 3×ATR(Chandelier 經典值,給趨勢喘息空間)
ROTATION_TAKE_ATR_MULT = 6.0  # 停利 = 6×ATR(動能宜讓贏家跑;設 0 或 None = 不設停利)
# 絕對動能閘門(雙動能):2022 空頭實測證實有效防禦且幾乎不犧牲多頭。
#   選中(相對最強前 K)的標的若「絕對動能 <= 門檻」-> 該檔轉現金、不進場。
#   實測:預設參數空頭 -8.1%(vs 滿倉 -10.6%、大盤 -21.2%),全期僅 +3070%->+2402%。
ROTATION_ABS_MOM = True       # 是否啟用絕對動能閘門
ROTATION_ABS_THRESH = 0.0     # 絕對動能門檻(0=動能須為正才進場)
# 防禦模式(融資濾網):從動能前 K×POOL_MULT 強裡,挑「融資使用率最低」(散戶最不擠)
# 的 K 檔。實測:2022 空頭 -16.7%→-4.1%、MDD -42.8%→-38.9%,但 CAGR 砍半(28→14%)。
# 預設關(衝報酬);怕空頭時打開(用報酬換防禦)。需 data/chip_cache.pkl(跑 core.chip_data)。
ROTATION_DEFENSIVE = False
ROTATION_DEFENSIVE_POOL_MULT = 2   # 候選池 = 動能前 K×此倍數,再依融資使用率挑 K 檔
# 外資急賣出場閘門(「大戶買慢賣快」假說的有效半邊):大戶買=動能(冗餘),
# 大戶「跑得快」才有訊息。選中的標的若「外資持股比 5 日驟降」(z<門檻,z=5日變化
# 除以自身近一年5日變化的波動)-> 該 slot 轉現金。實測:MDD -42.8%→-37.0%、
# Sharpe 1.13→1.16、CAGR 幾乎不犧牲;鄰域門檻(-1.0/-2.0/10日)MDD 全數改善。
ROTATION_FASTSELL_GATE = True   # 啟用外資急賣出場閘門
ROTATION_FASTSELL_Z = -1.5      # 急賣 z 門檻(越負越嚴)
ROTATION_FASTSELL_WIN = 5       # 急賣觀察窗(日)
ROTATION_FASTSELL_BACKFILL = True  # 外資急賣屬個股警訊：先剔除後由後續強勢股遞補，避免多頭資金閒置
# 費半(SOX)市場燈:台股動能盤幾乎全是半導體,SOX 是「領先的外部指標」(美股先收,
# 台股開盤前就知道)。SOX 跌破 N 日均線 -> 整批轉現金(RISK OFF)。
# ★ 重要(時序):台股盤後資料落後一天,且 RISK OFF 隔天台股開盤就跳空跟跌、閃不掉,
#   故回測用 ROTATION_SOX_LAG=2(誠實的可執行時序)。實測:快線(100MA)在此時序下
#   反而輸基準(那 1.60 Sharpe 是執行幻覺);慢線(200MA)才活得下來 ——
#   200MA·lag2:Sharpe 1.14→1.18、CAGR≈持平、MDD -43%→-31%。慢線抓的是「幾個月的
#   半導體空頭循環」,晚一兩天進出無妨,不是賭單日。
ROTATION_SOX_GATE = True       # 啟用費半市場燈(RISK OFF 時整批轉現金)
ROTATION_SOX_MA = 200          # SOX 均線(慢線才耐得住一天資料落差;100 是執行幻覺)
ROTATION_SOX_HYSTERESIS = 0.02 # 均線 ±2% 遲滯緩衝帶：減少均線震盪反覆洗盤與無效換手
ROTATION_SOX_LAG = 2           # 訊號到實際出場的延遲(交易日;誠實反映台股隔日跳空)
ROTATION_SOX_SYMBOL = "^SOX"   # 費城半導體指數
# 市場波動率階梯控管（006208 20 日年化波動率）：平時滿倉，高波動恐慌期以 25% 級距平滑降倉
ROTATION_BENCHMARK_VOL_TARGET = 0.20  # 目標大盤年化波動率（設 0 或 None 關閉）
ROTATION_BENCHMARK_VOL_WINDOW = 20    # 滾動波動率視窗（交易日）
ROTATION_BENCHMARK_VOL_FLOOR = 0.25   # 多頭高波動期最低保留倉位下限
# 殘差動能 + 外資中期吸籌複合因子（RC_85r_15fZ60）：
# 扣除 006208 滾動 120 日 Beta（延遲 1 日保因果性）後的 60/120/252 日殘差動能佔 85%，
# 搭配外資 60 日持股比變化 Z-score 百分位排名佔 15%。
ROTATION_USE_RESIDUAL_MOM = True
ROTATION_RESIDUAL_BETA_WIN = 120
ROTATION_FOREIGN_ACCUM_WEIGHT = 0.15
ROTATION_FOREIGN_ACCUM_WIN = 60

# 原50池只保留作已封存研究的參考；app只有一個候選池／一個模型。
LEGACY_UNIVERSE = [
    "2330", "2317", "2454", "2308", "2303", "2412", "2882", "2881", "1301", "2603",
    "2891", "3711", "2002", "2886", "2884", "1303", "2327", "2357", "3008", "2382",
    "2395", "5871", "2880", "2892", "2885", "1216", "2207", "2379", "3045", "2912",
    "1101", "2887", "4938", "5880", "2883", "2890", "2345", "3037", "2301", "3034",
    "2105", "9910", "2474", "1402", "2409", "2354", "2360", "6505", "3443", "3017",
]
# 固定當前有有效收盤的普通股「估算市值」快照，不冒稱歷史PIT成分。
# 啟動只更新行情，不自動重排池；新成分版本要另外驗證／封存。
with open(os.path.join(BASE_DIR, "data_seed", "universe_150.json"), encoding="utf-8") as _pool_file:
    _pool_snapshot = json.load(_pool_file)
UNIVERSE = _pool_snapshot["symbols"]
if (len(UNIVERSE) != 150 or len(set(UNIVERSE)) != 150
        or not _pool_snapshot.get("quote_scoped_pool_complete")
        or _pool_snapshot.get("scope") != "priced_ordinary"):
    raise ValueError("150檔估算市值候選快照不完整，停止啟動")
_pool_rows = _pool_snapshot["top150"]
_pool_date = _dt.date.fromisoformat(_pool_snapshot["asof"])
if ([r["symbol"] for r in _pool_rows] != UNIVERSE
        or any(r["market"] not in ("twse", "tpex") for r in _pool_rows)
        or any(_dt.date.fromisoformat(r["listed_date"]) > _pool_date for r in _pool_rows)
        or any(len(s) != 4 or not s.isdigit() or s.startswith("0") for s in UNIVERSE)):
    raise ValueError("150檔市場別／掛牌日期／代號資料不完整，停止啟動")
UNIVERSE_KIND = "market_cap"
UNIVERSE_ASOF = _pool_snapshot["asof"]
UNIVERSE_MARKETS = {r["symbol"]: r["market"] for r in _pool_snapshot["top150"]}
UNIVERSE_LISTING_DATES = {r["symbol"]: r["listed_date"] for r in _pool_snapshot["top150"]}
UNIVERSE_PROVISIONAL = True
ROTATION_USE_UNIVERSE = True   # 150候選、最多8持股；16是續抱排名緩衝
ROTATION_MIN_OBS = 80          # 一檔至少要有這麼多筆收盤才納入(動能可算 + 夠穩健)
VOL_WINDOW = 20            # 估算波動度的近 N 日報酬標準差視窗
BAND_SIGMA = 1.0           # 預期區間寬度(±幾倍期間波動 sigma)
# 訊號強度 -> 方向偏移(以「期間 sigma」為單位):
#   4 強烈買進 +1.0、3 偏多 +0.5、2 中性 0、1 逢高 -0.5、0 強烈賣出 -1.0
SIGNAL_BIAS = {4: 1.0, 3: 0.5, 2: 0.0, 1: -0.5, 0: -1.0}

# ---------------------------------------------------------------------------
# 建議單筆金額 (suggested trade amount)
#   個股預測後,依「訊號強度 + 近一年勝率信心」換算成一個實際的新台幣金額,
#   讓使用者知道這次大概該「投入(買)」或「收回(賣)」多少錢。
#   金額落在 [TRADE_AMOUNT_MIN, TRADE_AMOUNT_MAX] 之間:
#     score = STRENGTH_W × 訊號強度 + CONF_W × 勝率信心
#     金額  = MIN + (MAX-MIN) × score,四捨五入到最接近的 TRADE_AMOUNT_ROUND。
#   訊號強度 = |訊號-2|/2(0=中性觀望、0.5=偏多/逢高、1.0=強烈買/賣)。
#   中性(訊號 2)不建議進出,金額視為 0(觀望)。
# ---------------------------------------------------------------------------
TRADE_AMOUNT_MIN = 10000        # 建議金額下限(新台幣)
TRADE_AMOUNT_MAX = 40000        # 建議金額上限(新台幣)
TRADE_AMOUNT_ROUND = 1000       # 金額四捨五入單位(湊整,好下單)
TRADE_STRENGTH_W = 0.65         # 金額權重:訊號強度佔比(主)
TRADE_CONF_W = 0.35             # 金額權重:勝率信心佔比(輔)

# ---------------------------------------------------------------------------
# 交易成本 / 訊號遲滯 (costs & hysteresis)
# ---------------------------------------------------------------------------
# 每單位換手(|倉位變動|)成本:台股手續費 0.1425% + 賣方證交稅 0.3%,
# 來回約 0.585% / 換手 2.0 -> 每單位約 0.2925%,取 0.003 略保守。
COST_PER_TURNOVER = 0.003
# 訊號遲滯:新訊號需「連續 N 個交易日」維持同向才換倉,避免每日翻單造成過度交易。
# 1 = 不遲滯(每日依訊號換倉);調大可大幅降低換手。
# 以最大化年化報酬為目標(不開槓桿):2 比 3/5 反應更快、能更早參與上漲,
# 搭配 "growth" 順勢風格實測 CAGR 最高(換手略增,但報酬淨額較佳)。
SIGNAL_CONFIRM_DAYS = 2

# ---------------------------------------------------------------------------
# 趨勢過濾 (trend regime filter) —— 「順勢交易」核心
#   診斷:原策略在多頭趨勢中過早出場,長期輸給買進持有。
#   解法(經典 200 日 / 均線濾網,Faber 風格):
#     多頭排列(SMA_fast > SMA_slow)時:不准賣(0/1 視為續抱),且中性轉偏多 ->
#       充分參與上漲;空頭排列時:壓低買進強度(4->3、3->2),避免接刀。
# ---------------------------------------------------------------------------
# 順勢濾網(預設開啟,捕捉趨勢、吃到漲幅):
#   多頭排列時「強迫續抱」,讓贏家在整段上漲全程持有(實測 2308 完整吃下 5.68 倍,
#   而關閉時 77% 時間空手、末值僅 1.6 倍)。這是單檔分析要「吃到漲幅」的關鍵。
#   想改回「1~2 月短波段」(會錯過大趨勢)時:改 False + MAX_HOLD_DAYS=40。
USE_TREND_FILTER = True   # 是否啟用順勢濾網(趨勢跟隨開啟=吃漲幅;短波段關閉)
TREND_FAST = 20            # 趨勢快線(月線)
TREND_SLOW = 60            # 趨勢慢線(季線);fast>slow=多頭排列

# 順勢風格(實測於 10 檔權值股,2015~,不開槓桿):
#   "defensive" 擇時避開回檔 -> 勝率(贏過抱住)高、回撤最小,但年化略低。
#   "aggressive" 多頭近乎滿倉 -> 年化貼近買進持有,但勝率低、回撤較大。
#   "growth"(預設,追求年化報酬):多頭充分參與上漲(中性即轉滿),
#     空頭「不再硬性壓低」強訊號,而是「誠實跟隨模型訊號」(3->3、4->4)——
#     原本把空頭強訊號壓到 2(續抱)反而在多頭回檔中被洗出、錯過反彈;
#     放手讓 3/4 在拉回時續抱、讓 0/1 在真正轉弱時減倉,實測年化最高
#     (CAGR 19.1% vs 買進持有 15.1%,10 檔全勝;最大回撤 -39% 仍優於買進持有 -50%)。
# 訊號 0~4 在「多頭排列 / 空頭排列」下的目標訊號對照(再交給 backtest 轉倉位)。
TREND_STYLE = "growth"
TREND_MAPS = {
    "defensive":  {"up": {0: 2, 1: 2, 2: 3, 3: 4, 4: 4},
                   "dn": {0: 0, 1: 1, 2: 2, 3: 2, 4: 2}},
    "aggressive": {"up": {0: 2, 1: 3, 2: 4, 3: 4, 4: 4},
                   "dn": {0: 0, 1: 1, 2: 2, 3: 2, 4: 2}},
    "growth":     {"up": {0: 2, 1: 3, 2: 4, 3: 4, 4: 4},
                   "dn": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}},
}

# ML 模型參數
RF_N_ESTIMATORS = 300      # 隨機森林樹數量
RF_MAX_DEPTH = 8           # 樹最大深度(特徵變多,略放寬以免欠擬合)
RF_RANDOM_STATE = 42       # 固定亂數種子,結果可重現
TRAIN_RATIO = 0.8          # 時序切分:前 80% 訓練,後 20% 驗證(不 shuffle)

# ===========================================================================
# 模組二:橫截面特徵 + LightGBM 基層模型 (Cross-Sectional + LightGBM)
# ===========================================================================
# 橫截面排名:每個交易日,把這些「時序特徵」在觀察清單(全市場代理)中換算成
# 百分位排名(0~1),作為相對強弱特徵。只用「同日」跨股資訊 → 無未來洩漏。
# 產生的新欄位為 {col}_cs_rank。
CS_RANK_COLS = [
    "mom_5", "mom_20", "mom_60",     # 相對動能(短/中/季)
    "rsi_14", "sma_gap", "trend",    # 相對強弱 / 乖離 / 趨勢
    "vol_20", "vol_ratio",           # 相對波動 / 相對量能
]
CS_FEATURE_COLS = [c + "_cs_rank" for c in CS_RANK_COLS]
# 基層模型實際使用的完整特徵集(時序 + 橫截面);固定順序,train/predict 一致。
ALL_FEATURE_COLS = FEATURE_COLS + CS_FEATURE_COLS

# 單調性約束 (Monotonic Constraints):特徵 -> {+1 遞增/-1 遞減/0 不約束}。
# 只對「方向語意明確」者施加(動能/趨勢/相對強弱/籌碼吸籌越強 -> 越偏多)。
# 經由 LightGBM 迴歸(方向分數)施加,語意嚴謹(多分類施加會跨類別失真,故不用)。
MONOTONE_FEATURES = {
    "mom_5": 1, "mom_20": 1, "mom_60": 1,
    "rsi_14": 1, "sma_gap": 1, "trend": 1, "trend_up": 1,
    "osc": 1, "dif_above_dea": 1,
    "chip_ratio_chg": 1, "chip_ratio_mom": 1,
    # 橫截面排名同向(相對越強 -> 越偏多)
    "mom_5_cs_rank": 1, "mom_20_cs_rank": 1, "mom_60_cs_rank": 1,
    "rsi_14_cs_rank": 1, "sma_gap_cs_rank": 1, "trend_cs_rank": 1,
}

# LightGBM(迴歸方向分數)超參數
LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 30,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}
# 把基層模型的「連續方向分數」切成 0/2/4 的分位門檻(以「訓練集」分數估計,
# 套到 OOS 不洩漏):分數 ≤ 低分位 -> 0、≥ 高分位 -> 4、其餘 -> 2。
BASE_SIGNAL_LOW_Q = 0.33
BASE_SIGNAL_HIGH_Q = 0.67

# ===========================================================================
# 模組三:Meta-Labeling(元標籤雙層)+ Kelly 倉位
# ===========================================================================
# Meta-Model 只在「基層模型發出可執行多單訊號(=META_TARGET_SIGNAL)」的樣本上訓練,
# 二元目標 y = (事件實現報酬 ret_event > 0 ? 1 : 0),即「跟著基層做多會不會賺」。
# 特徵 = ALL_FEATURE_COLS + 基層方向分數 dir_score(第一層輸出當作 Meta 的強特徵)。
META_TARGET_SIGNAL = 4            # 視為「可執行多單」的基層訊號
META_PARAMS = {                  # XGBoost 二元分類器
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "random_state": 42,
    "n_jobs": -1,
}
# 改良版凱利:倉位 = clip(KELLY_FRACTION × f*, 0, KELLY_CAP),
#   f* = p − (1−p)/b(p=Meta 成功機率;b=賠率=平均獲利幅度/平均虧損幅度,訓練集估)。
# 取「分數凱利」(KELLY_FRACTION<1)降低破產風險與估計誤差敏感度。
KELLY_FRACTION = 0.5             # 分數凱利(0.5=半凱利)
KELLY_CAP = 1.0                  # 單檔最大倉位(不開槓桿)
KELLY_MIN_B = 0.2                # 賠率下限(避免除以過小值)
KELLY_DEFAULT_B = 1.0            # 訓練樣本不足時的預設賠率

# ===========================================================================
# 模組四:市場狀態識別 (Regime Switching, HMM)
# ===========================================================================
# 對「大盤代理(觀察清單等權)」的 [日報酬, 滾動波動] 配適高斯 HMM,
# 取「多頭狀態(平均報酬最高的狀態)」的機率作為平滑乘數,動態調節模組三倉位。
# ★ 因果性:回測/實盤用「前向濾波 P(state_t | obs_1..t)」,不用 hmmlearn 預設的
#   前後向平滑(smoothing 會看未來),避免 look-ahead 洩漏。
REGIME_N_STATES = 2              # 狀態數(2=多頭/空頭;可設 3 加震盪)
REGIME_VOL_WINDOW = 20           # 計算大盤滾動波動的視窗
REGIME_COV_TYPE = "full"         # 高斯共變異型態
REGIME_N_ITER = 100              # EM 疊代次數
REGIME_RANDOM_STATE = 42         # 固定亂數種子,結果可重現
REGIME_FLOOR = 0.0               # 乘數下限(設 >0 可避免完全清倉)

# ===========================================================================
# Walk-Forward 回測引擎 (WFA Pipeline)
# ===========================================================================
# 滾動時間序列交叉驗證:訓練段配適「基層+Meta+HMM」,於緊接的「驗證段(OOS)」預測,
# 串接所有 fold 的 OOS 淨報酬成一條曲線,最後出模組五三階段報表。
WFA_TRAIN_MIN_DAYS = 500         # 第一個驗證段前至少需要的訓練天數
WFA_TEST_DAYS = 120              # 每個 fold 的驗證段長度(交易日;不重疊)
WFA_EXPANDING = True             # True=錨定擴張訓練;False=固定窗滾動
WFA_TRAIN_WINDOW = 750           # 固定窗模式的訓練天數(WFA_EXPANDING=False 時用)
WFA_MIN_TRAIN_SAMPLES = 200      # 訓練樣本(跨股堆疊後)低於此則跳過該 fold
# ★ Purge(淨化):三欄標籤用到未來 FUTURE_N 天,故訓練段尾端 FUTURE_N 天的標籤
#   會與驗證段重疊 → 必須隔離(embargo),否則洩漏。
WFA_PURGE_DAYS = FUTURE_N        # 訓練/驗證之間的淨化間隔(= 標籤水平 20 天)
BENCHMARK_SYMBOL = "006208"      # 對標 ETF(富邦台50);抓不到時退回等權大盤代理

# ===========================================================================
# Prong A:輪動策略參數穩健性(動能視窗 × K × 換股週期 的 OOS 衰減)
# ===========================================================================
# 輪動本身是因果的(動能只用過去),風險在「參數過擬合」:挑到剛好最好的一組。
# 故掃整個參數網格,比較 In-Sample 選參 vs Out-of-Sample 表現,看衰減與穩健區。
ROT_ROBUST_MOM_GRID = [20, 40, 60, 120]      # 動能視窗候選
ROT_ROBUST_K_GRID = [2, 3, 4, 5]             # 持有檔數候選
ROT_ROBUST_REBAL_GRID = [10, 20, 40]         # 換股週期候選(交易日)
ROT_ROBUST_IS_FRACTION = 0.6                 # 前 60% 為 IS,後 40% 為 OOS

# ===========================================================================
# Prong B:Combinatorial Purged CV + 特徵精簡 + 強正規化(把 Rank IC 推離 0)
# ===========================================================================
CPCV_N_GROUPS = 6                # 把時間切成 N 個連續區塊
CPCV_TEST_GROUPS = 2             # 每次取 k 個區塊當驗證 -> C(N,k) 條路徑
CPCV_EMBARGO_DAYS = 2 * FUTURE_N # 拉長禁制帶(淨化 FUTURE_N + 額外 embargo)
N_SELECTED_FEATURES = 8          # 每個 fold 只留訓練段 |Rank IC| 最高的前 N 個特徵
# 強正規化 LGBM(對抗過擬合:淺樹、大葉樣本、強 L1/L2、子採樣)
LGBM_PARAMS_REG = {
    "n_estimators": 200,
    "learning_rate": 0.02,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 100,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.6,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}

# ===========================================================================
# Conservative AI: 固定少量穩定特徵、淺樹、月度再平衡與嚴格 OOS 啟用門檻
# ===========================================================================
# 只保留中期動能、趨勢、乖離、波動與籌碼變化；不做每折動態特徵搜尋。
CONSERVATIVE_FEATURE_COLS = [
    "mom_20", "mom_60", "trend", "sma_gap", "vol_20", "chip_ratio_chg",
]
CONSERVATIVE_LGBM_PARAMS = {
    "n_estimators": 120,
    "learning_rate": 0.025,
    "num_leaves": 5,
    "max_depth": 2,
    "min_child_samples": 150,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.5,
    "reg_lambda": 8.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}
CONSERVATIVE_TOP_K = 3
CONSERVATIVE_REBALANCE_DAYS = 20
CONSERVATIVE_SIGNAL_LOW_Q = 0.20
CONSERVATIVE_SIGNAL_HIGH_Q = 0.80
CONSERVATIVE_MAX_TURNOVER = 18.0       # 每年總換手上限
CONSERVATIVE_MAX_SHARPE_DECAY = 0.50    # IS→OOS 夏普最多衰減 50%

# 相對超額報酬候選模型：以未來 20 日「個股 − 006208」報酬作為標籤。
ALPHA_FEATURE_COLS = [
    "mom_20", "mom_60", "trend", "sma_gap", "vol_20", "chip_ratio_chg",
    "mom_20_cs_rank", "mom_60_cs_rank",
]
ALPHA_LGBM_PARAMS = {
    **CONSERVATIVE_LGBM_PARAMS,
    "n_estimators": 160,
    "min_child_samples": 180,
}
