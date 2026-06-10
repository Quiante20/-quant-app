# ==============================================================================
#  核心依赖库导入
# ==============================================================================
import streamlit as st
import streamlit.components.v1 as components  
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import datetime
from backtesting import Backtest, Strategy

# ==============================================================================
#  核心策略库定义
# ==============================================================================
class MaCrossStrategy(Strategy):
    fast_period = 20; slow_period = 50
    def init(self):
        close = pd.Series(self.data.Close)
        self.fast_ma = self.I(lambda x: x.rolling(self.fast_period).mean(), close)
        self.slow_ma = self.I(lambda x: x.rolling(self.slow_period).mean(), close)
    def next(self):
        if self.fast_ma[-1] > self.slow_ma[-1] and self.fast_ma[-2] <= self.slow_ma[-2] and not self.position:
            self.buy()
        elif self.fast_ma[-1] < self.slow_ma[-1] and self.fast_ma[-2] >= self.slow_ma[-2] and self.position:
            self.position.close()

class MacdStrategy(Strategy):
    fast = 12; slow = 26; signal = 9
    def init(self):
        close = pd.Series(self.data.Close)
        ema_fast = close.ewm(span=self.fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow, adjust=False).mean()
        self.macd_line = self.I(lambda: ema_fast - ema_slow)
        self.signal_line = self.I(lambda: (ema_fast - ema_slow).ewm(span=self.signal, adjust=False).mean())
    def next(self):
        if self.macd_line[-1] > self.signal_line[-1] and self.macd_line[-2] <= self.signal_line[-2] and not self.position:
            self.buy()
        elif self.macd_line[-1] < self.signal_line[-1] and self.macd_line[-2] >= self.signal_line[-2] and self.position:
            self.position.close()

class BbandsStrategy(Strategy):
    period = 20; dev_multiplier = 2.0
    def init(self):
        close = pd.Series(self.data.Close)
        self.ma = self.I(lambda x: x.rolling(self.period).mean(), close)
        std = close.rolling(self.period).std()
        self.upper_band = self.I(lambda x: self.ma + self.dev_multiplier * std, close)
        self.lower_band = self.I(lambda x: self.ma - self.dev_multiplier * std, close)
    def next(self):
        current_price = self.data.Close[-1]
        if current_price < self.lower_band[-1] and not self.position:
            self.buy()
        elif current_price > self.upper_band[-1] and self.position:
            self.position.close()

class RsiStrategy(Strategy):
    period = 14; lower_thresh = 30; upper_thresh = 70
    def init(self):
        close = pd.Series(self.data.Close)
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.period).mean()
        rs = gain / (loss + 1e-9)
        self.rsi = self.I(lambda: 100 - (100 / (1 + rs)))
    def next(self):
        if self.rsi[-1] < self.lower_thresh and not self.position:
            self.buy()
        elif self.rsi[-1] > self.upper_thresh and self.position:
            self.position.close()


# ==============================================================================
#  Streamlit 仪表盘 UI 面板
# ==============================================================================
st.set_page_config(page_title="高级量化回测系统", layout="wide")
st.title("🎛️ 工业级双模美股量化回测综合系统")

st.sidebar.header("📁 基础账户环境配置")
ticker = st.sidebar.text_input("📈 美股代码", value="TSLA").upper()
init_cash = st.sidebar.number_input("💰 初始本金 ($)", min_value=1000, value=10000, step=1000)

# --- ✨【核心优化一】复刻原图：K线周期快捷实时切换面板 ✨ ---
st.sidebar.subheader("⏳ K线周期 (Resolution)")
interval_option = st.sidebar.radio(
    "选择图表级运行周期",
    ["5分钟 (5m)", "15分钟 (15m)", "1小时 (1h)", "日线 (1d)", "周线 (1w)"],
    index=3  # 默认停留在日线
)

# 映射为 yfinance 核心识别符
interval_map = {
    "5分钟 (5m)": "5m", "15分钟 (15m)": "15m", "1小时 (1h)": "1h", "日线 (1d)": "1d", "周线 (1w)": "1w"
}
yf_interval = interval_map[interval_option]

# --- 测试期选择 ---
st.sidebar.subheader("📅 测试期选择")
time_option = st.sidebar.selectbox(
    "选择历史回溯范围",
    ["范围来自图表 (默认从2024开始)", "过去7天", "过去30天", "过去90天", "过去365天", "整个历史 (1990年至今)", "自定义日期范围"]
)

today = datetime.date.today()
if time_option == "范围来自图表 (默认从2024开始)":
    start_date = datetime.date(2024, 1, 1); end_date = today
elif time_option == "过去7天":
    start_date = today - datetime.timedelta(days=7); end_date = today
elif time_option == "过去30天":
    start_date = today - datetime.timedelta(days=30); end_date = today
elif time_option == "过去90天":
    start_date = today - datetime.timedelta(days=90); end_date = today
elif time_option == "过去365天":
    start_date = today - datetime.timedelta(days=365); end_date = today
elif time_option == "整个历史 (1990年至今)":
    start_date = datetime.date(1990, 1, 1); end_date = today
elif time_option == "自定义日期范围":
    col1, col2 = st.sidebar.columns(2)
    with col1: start_date = st.date_input("开始日期", pd.to_datetime("2025-05-01"))
    with col2: end_date = st.date_input("结束日期", today)

st.sidebar.markdown("---")
st.sidebar.header("🧠 核心交易系统大框架")
system_framework = st.sidebar.selectbox("选择适配当前行情的系统", ["📈 慢牛趋势系统 (Trend Following)", "↔️ 高波动震荡系统 (Mean Reversion)"])

if "慢牛趋势系统" in system_framework:
    strategy_name = st.sidebar.selectbox("选择趋势因子", ["双均线追踪策略 (MA Cross)", "MACD动量爆发策略 (MACD Signal)"])
    if "双均线" in strategy_name:
        param_1 = st.sidebar.slider("🚀 快线周期 (Fast MA)", 5, 50, 20)
        param_2 = st.sidebar.slider("🐢 慢线周期 (Slow MA)", 30, 200, 50)
        selected_strategy_class = MaCrossStrategy
        strategy_kwargs = {'fast_period': param_1, 'slow_period': param_2}
    else:
        param_1 = st.sidebar.slider("⚡ 快线 EMA (Fast)", 5, 30, 12)
        param_2 = st.sidebar.slider("🐌 慢线 EMA (Slow)", 20, 100, 26)
        param_3 = st.sidebar.slider("📊 信号滑窗 (Signal)", 5, 20, 9)
        selected_strategy_class = MacdStrategy
        strategy_kwargs = {'fast': param_1, 'slow': param_2, 'signal': param_3}
else:
    strategy_name = st.sidebar.selectbox("选择震荡反转因子", ["布林带通道高抛低吸", "RSI强弱超买超卖"])
    if "布林带" in strategy_name:
        param_1 = st.sidebar.slider("⏱️ 轨道计算基期 (Period)", 5, 100, 20)
        param_2 = st.sidebar.slider("📐 波动宽度标准差 (Std Dev)", 1.0, 4.0, 2.0, step=0.1)
        selected_strategy_class = BbandsStrategy
        strategy_kwargs = {'period': param_1, 'dev_multiplier': param_2}
    else:
        param_1 = st.sidebar.slider("⏱️ RSI计算基期 (Period)", 5, 50, 14)
        param_2 = st.sidebar.slider("🛑 下限超卖抄底线 (Lower)", 10, 45, 30)
        param_3 = st.sidebar.slider("🎯 上限超买止盈线 (Upper)", 55, 90, 70)
        selected_strategy_class = RsiStrategy
        strategy_kwargs = {'period': param_1, 'lower_thresh': param_2, 'upper_thresh': param_3}

st.sidebar.markdown("---")
# ❌【核心优化二】彻底砍掉了原本的手动运行大按钮，全应用进入由数据驱动的“全自动响应模式”


# ==============================================================================
#  后端实时自动同步拉取数据与解算渲染（零延时）
# ==============================================================================
# 自动包装执行，只要侦测到任何控件改变，这里将自动被触发秒级更新
with st.spinner("🔄 量化引擎正在响应策略切换，实时解算中..."):
    try:
        session = requests.Session()
        session.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'})
        
        formatted_start = start_date.strftime('%Y-%m-%d')
        formatted_end = end_date.strftime('%Y-%m-%d')
        
        # 将用户点选的 yf_interval 动态注入数据下载器
        df = yf.download(ticker, start=formatted_start, end=formatted_end, interval=yf_interval, session=session)
        
        if df.empty:
            st.error(f"❌ 无法拉取数据。请注意雅虎限制：5m/15m高精度级别数据最多获取过去60天，1h最多获取2年。请缩短左侧“历史回溯范围”后自动重试。")
        else:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
            
            # 安全对齐时区
            if df.index.tz is not None:
                df.index = df.index.tz_convert(None)
            
            # 秒级清算策略
            bt = Backtest(df, selected_strategy_class, cash=init_cash, commission=0.002)
            stats = bt.run(**strategy_kwargs)
            trades_df = stats['_trades']  
            
            st.success(f"🎉 动态联动成功！周期：{interval_option} | 回测区间：{formatted_start} 至 {formatted_end}")
            
            # 指标渲染卡片
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("期末总资产值", f"${stats['Equity Final [$]']:,.2f}")
            m_col2.metric("当前策略净收益", f"{stats['Return [%]']:.2f}%")
            m_col3.metric("极限风控最大回撤", f"{stats['Max. Drawdown [%]']:.2f}%")
            
            win_rate_val = stats['Win Rate [%]']
            win_rate_str = f"{win_rate_val:.2f}%" if not np.isnan(win_rate_val) else "0.00%"
            m_col4.metric("交易频次 / 胜率", f"{stats['# Trades']}次 / {win_rate_str}")
            
            st.subheader(f"📊 TradingView 官方原版多空博弈高精 K 线面板 ({interval_option})")

            # --- ✨【核心优化三】跨语言高精度多时区时间轴格式对齐 ✨ ---
            df_js = df.reset_index()
            # 自动提取索引列名
            time_col = df_js.columns[0]
            
            # 如果是分钟线或小时线，必须向 TradingView JS 引擎投喂 Unix 时间戳（秒数）
            if yf_interval in ['5m', '15m', '1h']:
                df_js['time'] = df_js[time_col].apply(lambda x: int(x.timestamp()))
            else:
                df_js['time'] = df_js[time_col].dt.strftime('%Y-%m-%d')
                
            df_js = df_js.rename(columns={'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'})
            chart_data = df_js[['time', 'open', 'high', 'low', 'close', 'volume']].to_dict(orient='records')
            
            # 精准对齐买卖箭头标签的时间轴格式
            markers_js = []
            for _, trade in trades_df.iterrows():
                shares = int(abs(trade['Size']))
                pnl = trade['PnL']
                pnl_text = f"+${pnl:,.2f}" if pnl >= 0 else f"-${abs(pnl):,.2f}"
                
                if yf_interval in ['5m', '15m', '1h']:
                    entry_time_key = int(pd.to_datetime(trade['EntryTime']).timestamp())
                    exit_time_key = int(pd.to_datetime(trade['ExitTime']).timestamp())
                else:
                    entry_time_key = pd.to_datetime(trade['EntryTime']).strftime('%Y-%m-%d')
                    exit_time_key = pd.to_datetime(trade['ExitTime']).strftime('%Y-%m-%d')
                
                # 买入标签
                markers_js.append({
                    'time': entry_time_key, 'position': 'belowBar', 'color': '#00ff88', 'shape': 'arrowUp', 'text': f"买入 {shares}股 @ ${trade['EntryPrice']:.2f}"
                })
                # 平仓标签
                markers_js.append({
                    'time': exit_time_key, 'position': 'aboveBar', 'color': '#ff3366', 'shape': 'arrowDown', 'text': f"平仓 {shares}股 @ ${trade['ExitPrice']:.2f} ({pnl_text})"
                })
            markers_js = sorted(markers_js, key=lambda x: x['time'])

            # 纯正的黑金科技风 TradingView 静态极速 HTML 模版
            tv_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <script src="https://cdn.jsdelivr.net/npm/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
                <style>
                    body {{ margin: 0; padding: 0; background-color: #131722; overflow: hidden; }}
                    #chart {{ width: 100%; height: 720px; }}
                </style>
            </head>
            <body>
                <div id="chart"></div>
                <script>
                    const chart = LightweightCharts.createChart(document.getElementById('chart'), {{
                        width: window.innerWidth || 1200,
                        height: 720,
                        layout: {{ background: {{ color: '#131722' }}, textColor: '#d1d4dc' }},
                        grid: {{ vertLines: {{ color: 'rgba(42, 46, 57, 0.1)' }}, horzLines: {{ color: 'rgba(42, 46, 57, 0.1)' }} }},
                        rightPriceScale: {{ borderVisible: false, autoScale: true }},
                        timeScale: {{ borderVisible: false, rightOffset: 5, timeVisible: true, secondsVisible: false }},
                        crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }}
                    }});

                    const candleSeries = chart.addCandlestickSeries({{
                        upColor: '#26a69a', downColor: '#ef5350', borderVisible: false,
                        wickUpColor: '#26a69a', wickDownColor: '#ef5350'
                    }});

                    candleSeries.setData({chart_data});
                    candleSeries.setMarkers({markers_js});
                    
                    setTimeout(() => {{
                        chart.timeScale().fitContent();
                    }}, 50);

                    window.addEventListener('resize', () => {{
                        chart.resize(window.innerWidth, 720);
                    }});
                </script>
            </body>
            </html>
            """
            components.html(tv_html, height=740, scrolling=False)
            
    except Exception as e:
        st.error(f"量化引擎中断，技术拦截日志: {e}")
