"""
概念板块资金流向预测系统 — Dashboard  ·  禅意
启动: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

from config import HOT_CONCEPTS
from db.engine import get_session, init_db
from db.models import (
    ConceptIndexDaily, CompositeConceptScores, ConceptBacktestResult,
    NorthFlowDaily,
)

# ——— 禅意配色 ———
INK      = "#2c2416"
INK_MID  = "#4a3f2e"
INK_SOFT = "#8a7a60"
PAPER    = "#f8f4ec"
ACCENT   = "#7a8a7a"
BAMBOO   = "#8a9a6a"
GOLD     = "#c4a056"
WATER    = "#8aa8b8"
RED_INK  = "#c1554a"
STONE    = "#c8bfb0"
WHITE_C  = "#fefcf8"

ZEN_PALETTE = [ACCENT, BAMBOO, GOLD, WATER, RED_INK, "#9a8a7a", "#a8b0a0",
               "#b8a888", "#8a9a8a", "#a09888", "#7a8a90", "#b0a090"]

# 因子固定配色 —— 每项一眼可辨
FACTOR_COLORS = {
    "动量":   GOLD,
    "资金面": WATER,
    "情绪":   BAMBOO,
    "宏观":   ACCENT,
    "估值":   RED_INK,
}

# ——— CSS ———
def load_css():
    css_path = Path(__file__).resolve().parent / "style.css"
    if css_path.exists():
        with open(css_path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ——— Plotly 禅意模板 ———
ZEN_LAYOUT = dict(
    paper_bgcolor=PAPER,
    plot_bgcolor=WHITE_C,
    font=dict(family="Noto Sans SC, Microsoft YaHei, sans-serif", color=INK_SOFT),
    title=dict(font=dict(family="Noto Serif SC, serif", color=INK, size=16)),
    xaxis=dict(gridcolor=STONE, linecolor=STONE, zerolinecolor=STONE),
    yaxis=dict(gridcolor=STONE, linecolor=STONE, zerolinecolor=STONE),
    margin=dict(l=10, r=30, t=50, b=10),
    legend=dict(font=dict(color=INK_SOFT)),
)

BACKTEST_TOP_N = 5

st.set_page_config(
    page_title="观澜 · 概念板块",
    page_icon="🌿",
    layout="wide",
)

load_css()


# —————————————————————————— 数据加载 ——————————————————————————

@st.cache_data(ttl=3600)
def load_concept_scores():
    session = get_session()
    query = session.query(CompositeConceptScores).order_by(
        CompositeConceptScores.eval_date.desc()
    )
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    if df.empty:
        return pd.DataFrame()
    latest_date = df["eval_date"].max()
    return df[df["eval_date"] == latest_date].sort_values("rank")


@st.cache_data(ttl=3600)
def load_concept_score_history():
    session = get_session()
    query = session.query(CompositeConceptScores).order_by(CompositeConceptScores.eval_date)
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    return df


@st.cache_data(ttl=3600)
def load_concept_data():
    session = get_session()
    query = session.query(ConceptIndexDaily)
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    if not df.empty:
        df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


@st.cache_data(ttl=3600)
def load_concept_backtest():
    session = get_session()
    query = session.query(ConceptBacktestResult).order_by(ConceptBacktestResult.trade_date)
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    return df


@st.cache_data(ttl=3600)
def load_north_flow():
    session = get_session()
    query = session.query(NorthFlowDaily).order_by(NorthFlowDaily.trade_date)
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    if not df.empty:
        df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


# —————————————————————————— 图表函数 ——————————————————————————

def make_ranking_bar(scores: pd.DataFrame, col_name: str = "concept_name", top_n: int = 25):
    """综合评分排名柱状图 —— 从高到低"""
    scores = scores.nlargest(top_n, "total_score").sort_values("total_score", ascending=True)
    colors = [RED_INK if v < 0 else ACCENT for v in scores["total_score"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=scores[col_name],
        x=scores["total_score"],
        orientation="h",
        marker_color=colors,
        marker_line=dict(width=0),
        text=[f"{v:.2f}" for v in scores["total_score"]],
        textposition="outside",
        textfont=dict(color=INK_SOFT, size=11),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(**ZEN_LAYOUT)
    fig.update_layout(
        title="概念板块综合评分排名",
        height=720,
        xaxis_title="综合评分 (Z-score)",
    )
    return fig


def make_factor_bars(scores: pd.DataFrame, col_name: str = "concept_name", top_n: int = 20):
    """因子评分分组柱状图 —— 每项因子独立配色，标签置底"""
    factor_cols = ["momentum_score", "fund_flow_score", "sentiment_score"]
    labels = ["动量", "资金面", "情绪"]
    available = [(c, l) for c, l in zip(factor_cols, labels) if c in scores.columns]

    top = scores.nlargest(top_n, "total_score").sort_values("total_score", ascending=True)

    fig = go.Figure()
    for col, label in available:
        fig.add_trace(go.Bar(
            y=top[col_name],
            x=top[col],
            name=label,
            orientation="h",
            marker_color=FACTOR_COLORS.get(label, ACCENT),
            marker_line=dict(width=0),
            text=[f"{v:.2f}" for v in top[col]],
            textposition="outside",
            textfont=dict(size=10, color=INK_SOFT),
            hovertemplate=f"{label}: " + "%{x:.3f}<extra>%{{y}}</extra>",
        ))

    fig.update_layout(**ZEN_LAYOUT)
    fig.update_layout(
        barmode="group",
        bargap=0.25,
        bargroupgap=0.05,
        title="概念板块 × 因子评分 (Top 20)",
        height=620,
        xaxis_title="因子评分 (Z-score)",
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.18,
            xanchor="center", x=0.5,
            font=dict(size=12, color=INK_MID, family="Noto Serif SC"),
        ),
    )
    return fig


def make_rs_rotation(conc_data: pd.DataFrame):
    """概念板块轮动 RS 图"""
    if conc_data.empty or "close" not in conc_data.columns:
        fig = go.Figure()
        fig.update_layout(**ZEN_LAYOUT, title="RS 概念轮动图 (需先拉取数据)")
        return fig

    latest = conc_data["trade_date"].max()
    week_4 = latest - pd.Timedelta(weeks=4)
    week_12 = latest - pd.Timedelta(weeks=12)

    rs_data = []
    for name, grp in conc_data.groupby("concept_name"):
        grp = grp.sort_values("trade_date")
        close_0 = grp[grp["trade_date"] <= week_12]
        close_1 = grp[(grp["trade_date"] > week_12) & (grp["trade_date"] <= week_4)]
        close_2 = grp[grp["trade_date"] > week_4]

        if close_0.empty or close_1.empty or close_2.empty:
            continue
        ret_12w = close_1["close"].iloc[-1] / close_0["close"].iloc[-1] - 1
        ret_4w = close_2["close"].iloc[-1] / close_1["close"].iloc[-1] - 1
        rs_data.append({"concept_name": name, "ret_12w": ret_12w, "ret_4w": ret_4w})

    rs_df = pd.DataFrame(rs_data)
    if rs_df.empty:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rs_df["ret_12w"], y=rs_df["ret_4w"],
        mode="markers+text",
        text=rs_df["concept_name"],
        textposition="top center",
        textfont=dict(color=INK_SOFT, family="Noto Sans SC", size=9),
        marker=dict(size=14,
                    color=rs_df["ret_4w"] + rs_df["ret_12w"],
                    colorscale=[[0, RED_INK], [0.5, WHITE_C], [1, ACCENT]],
                    showscale=True, colorbar=dict(title="总动量"),
                    line=dict(width=1, color=INK)),
    ))
    fig.add_hline(y=0, line_dash="dash", line_color=INK_SOFT, line_width=1.2)
    fig.add_vline(x=0, line_dash="dash", line_color=INK_SOFT, line_width=1.2)
    fig.update_layout(**ZEN_LAYOUT)
    fig.update_layout(
        title="RS 概念轮动图 (X=12周动量, Y=4周动量)",
        xaxis_title="12周收益",
        yaxis_title="4周收益",
        height=600,
    )
    return fig


def make_performance_chart(bt_df: pd.DataFrame):
    """回测收益曲线"""
    if bt_df.empty:
        return go.Figure()

    bt_df = bt_df.copy()
    bt_df["port_cum"] = (1 + bt_df["portfolio_return"]).cumprod()
    bt_df["bench_cum"] = (1 + bt_df["benchmark_return"]).cumprod()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bt_df["trade_date"], y=bt_df["port_cum"],
        name=f"策略 (Top {BACKTEST_TOP_N})", line=dict(color=ACCENT, width=3)
    ))
    fig.add_trace(go.Scatter(
        x=bt_df["trade_date"], y=bt_df["bench_cum"],
        name="基准 (等权)", line=dict(color=STONE, width=2, dash="dash")
    ))
    fig.update_layout(**ZEN_LAYOUT)
    fig.update_layout(
        title="概念板块回测收益曲线",
        yaxis_title="累计净值",
        height=450,
        hovermode="x",
    )
    return fig


def get_available_concepts(conc_data: pd.DataFrame) -> list:
    """返回数据中可用的概念列表"""
    if conc_data.empty:
        return sorted(HOT_CONCEPTS)
    available = sorted(conc_data["concept_name"].unique())
    return available if available else sorted(HOT_CONCEPTS)


# —————————————————————————— 页面 ——————————————————————————

col_title, col_void = st.columns([6, 1])
with col_title:
    st.title("观 澜")
st.caption(f"水无常形，因势利导  ·  概念如云，聚散有时  ·  {datetime.now().strftime('%Y/%m/%d')}")


tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "概览", "观流", "轮动", "观象", "回測", "选股"
])

# ———— Tab 1: 概览 ————
with tab1:
    scores = load_concept_scores()

    if scores.empty:
        st.warning("暂无概念板块评分数据。请先运行 `python main.py fetch` 拉取数据，再运行 `python main.py score` 生成评分。")
    else:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.plotly_chart(make_ranking_bar(scores), use_container_width=True)
        with col2:
            st.plotly_chart(make_factor_bars(scores), use_container_width=True)

        st.subheader("因子权重配置 (概念板块)")
        w_df = pd.DataFrame({
            "因子": ["动量", "资金面", "情绪"],
            "权重": ["50%", "35%", "15%"],
        })
        cols_w = st.columns(3)
        for i, (_, row) in enumerate(w_df.iterrows()):
            cols_w[i].metric(row["因子"], row["权重"])

        st.subheader("Top 5 推荐概念")
        top5 = scores.nlargest(5, "total_score")[
            ["rank", "concept_name", "total_score",
             "momentum_score", "fund_flow_score", "sentiment_score"]
        ]
        top5_display = top5.copy()
        top5_display.columns = ["排名", "概念", "综合评分", "动量", "资金面", "情绪"]
        st.dataframe(top5_display.set_index("排名"), use_container_width=True)

# ———— Tab 2: 观流 ————
with tab2:
    conc_data = load_concept_data()
    north_df = load_north_flow()

    if conc_data.empty:
        st.warning("暂无概念板块数据，请先运行 `python main.py fetch`。")
    else:
        available = get_available_concepts(conc_data)
        # 默认选中综合评分排名前五的概念板块
        scores_tab2 = load_concept_scores()
        if not scores_tab2.empty:
            default_sel = list(scores_tab2.nlargest(5, "total_score")["concept_name"])
        else:
            default_sel = ["人工智能", "芯片概念", "新能源汽车", "光伏概念", "机器人概念"]
        default_sel = [d for d in default_sel if d in available][:5]

        selected_concepts = st.multiselect(
            "选择概念对比 (最多6个)", available,
            default=default_sel,
            max_selections=6,
        )

        if selected_concepts:
            cutoff = conc_data["trade_date"].max() - pd.Timedelta(days=180)
            recent = conc_data[(conc_data["trade_date"] >= cutoff) &
                              (conc_data["concept_name"].isin(selected_concepts))]

            # 走势对比
            fig_price = go.Figure()
            for i, name in enumerate(selected_concepts):
                grp = recent[recent["concept_name"] == name].sort_values("trade_date")
                if not grp.empty and "close" in grp.columns:
                    base = grp["close"].iloc[0]
                    if base > 0:
                        fig_price.add_trace(go.Scatter(
                            x=grp["trade_date"], y=grp["close"] / base - 1,
                            name=name, mode="lines",
                            line=dict(color=ZEN_PALETTE[i % len(ZEN_PALETTE)], width=2.5),
                        ))
            fig_price.update_layout(**ZEN_LAYOUT)
            fig_price.update_layout(
                title="概念板块相对走势 (近6个月, 归一化)",
                yaxis_tickformat=".1%",
                height=500,
            )
            st.plotly_chart(fig_price, use_container_width=True)

            # 成交额变化
            if "amount" in conc_data.columns:
                fig_amt = go.Figure()
                for i, name in enumerate(selected_concepts):
                    grp = recent[recent["concept_name"] == name].sort_values("trade_date")
                    if not grp.empty and grp["amount"].sum() > 0:
                        grp = grp.copy()
                        grp["amt_ma5"] = grp["amount"].rolling(5).mean()
                        fig_amt.add_trace(go.Bar(
                            x=grp["trade_date"], y=grp["amount"],
                            name=name, opacity=0.4,
                            marker_color=ZEN_PALETTE[i % len(ZEN_PALETTE)],
                        ))
                fig_amt.update_layout(**ZEN_LAYOUT)
                fig_amt.update_layout(
                    title="概念板块日成交额",
                    yaxis_title="成交额",
                    height=400,
                )
                st.plotly_chart(fig_amt, use_container_width=True)

        # 北向资金
        if not north_df.empty:
            st.subheader("北向资金净流入 (全市场)")
            fig_north = go.Figure()
            colors_n = [RED_INK if v < 0 else GOLD for v in north_df["net_inflow"]]
            fig_north.add_trace(go.Bar(
                x=north_df["trade_date"], y=north_df["net_inflow"],
                marker_color=colors_n, name="日净流入",
            ))
            if "balance" in north_df.columns:
                fig_north.add_trace(go.Scatter(
                    x=north_df["trade_date"], y=north_df["balance"],
                    name="累计净买入", yaxis="y2",
                    line=dict(color=INK_MID, width=2.5),
                ))
            fig_north.update_layout(**ZEN_LAYOUT)
            fig_north.update_layout(
                height=400,
                yaxis=dict(title="日净流入 (亿)", gridcolor=STONE),
                yaxis2=dict(title="累计 (亿)", overlaying="y", side="right"),
            )
            st.plotly_chart(fig_north, use_container_width=True)

# ———— Tab 3: 轮动 ————
with tab3:
    conc_data = load_concept_data()
    scores = load_concept_scores()

    if scores.empty:
        st.warning("暂无评分数据。")
    else:
        # —— 资金流 × 动量 象限图 (核心新增) ——
        st.subheader("资金预判 × 动量确认")

        col1, col2 = st.columns([2, 1])

        with col1:
            fig_quad = go.Figure()
            fig_quad.add_trace(go.Scatter(
                x=scores["fund_flow_score"].fillna(0),
                y=scores["momentum_score"].fillna(0),
                mode="markers+text",
                text=scores["concept_name"],
                textposition="top center",
                textfont=dict(color=INK_SOFT, family="Noto Sans SC", size=9),
                marker=dict(
                    size=14,
                    color=scores["total_score"].fillna(0),
                    colorscale=[[0, RED_INK], [0.5, WHITE_C], [1, ACCENT]],
                    showscale=True,
                    colorbar=dict(title="综合评分"),
                    line=dict(width=1, color=INK),
                ),
                hovertemplate="%{text}<br>资金流: %{x:.2f}<br>动量: %{y:.2f}<extra></extra>",
            ))
            # 象限分隔线
            fig_quad.add_hline(y=0, line_dash="dash", line_color=INK_SOFT, line_width=1.2)
            fig_quad.add_vline(x=0, line_dash="dash", line_color=INK_SOFT, line_width=1.2)
            # 象限标注
            fig_quad.add_annotation(x=2.5, y=3, text="已热<br>量价齐升", showarrow=False,
                                     font=dict(color=INK_SOFT, size=10))
            fig_quad.add_annotation(x=-2.5, y=3, text="蓄力 ⭐<br>资金已进价未动", showarrow=False,
                                     font=dict(color=ACCENT, size=10))
            fig_quad.add_annotation(x=2.5, y=-3, text="衰竭<br>无量空涨", showarrow=False,
                                     font=dict(color=RED_INK, size=10))
            fig_quad.add_annotation(x=-2.5, y=-3, text="冷门<br>无资金无动量", showarrow=False,
                                     font=dict(color=INK_SOFT, size=10))
            fig_quad.update_layout(**ZEN_LAYOUT)
            fig_quad.update_layout(
                title="资金流 × 动量 象限图 (X=资金预判, Y=动量确认)",
                xaxis_title="资金流评分 (Z-score)",
                yaxis_title="动量评分 (Z-score)",
                height=650,
            )
            st.plotly_chart(fig_quad, use_container_width=True)

        with col2:
            # RS 轮动图 (压缩)
            fig_rs = make_rs_rotation(conc_data)
            st.plotly_chart(fig_rs, use_container_width=True)

        # —— 完整资金流因子表 ——
        st.subheader("资金流因子明细")
        score_hist = load_concept_score_history()
        if not score_hist.empty:
            score_hist["eval_date"] = pd.to_datetime(score_hist["eval_date"])
            latest = score_hist[score_hist["eval_date"] == score_hist["eval_date"].max()]
            if not latest.empty:
                # 从 scores 取完整的资金流数据
                display = scores.copy()
                # 量价背离方向
                if "vol_price_divergence" in display.columns:
                    display["背离方向"] = display["vol_price_divergence"].apply(
                        lambda x: "蓄力 ⬆" if x > 0.1 else ("价先动 ⬇" if x < -0.1 else "均衡")
                    )
                # 流入加速方向
                if "inflow_accel" in display.columns:
                    display["资金趋势"] = display["inflow_accel"].apply(
                        lambda x: "加速 ↑" if x > 0.03 else ("减速 ↓" if x < -0.03 else "持平")
                    )
                # 北向确认
                if "north_confirmation" in display.columns:
                    display["北向"] = display["north_confirmation"].apply(
                        lambda x: "一致看多" if x > 0.5 else ("一致看空" if x < -0.5 else "分歧")
                    )

                show_cols = ["concept_name", "total_score", "fund_flow_score",
                           "momentum_score", "vol_price_divergence", "inflow_accel",
                           "背离方向", "资金趋势", "北向"]
                available = [c for c in show_cols if c in display.columns]
                table = display[available].sort_values("total_score", ascending=False)
                table.columns = [{"concept_name": "概念", "total_score": "综合评分",
                                  "fund_flow_score": "资金流", "momentum_score": "动量",
                                  "vol_price_divergence": "量价背离", "inflow_accel": "流入加速",
                                  "背离方向": "背离信号", "资金趋势": "资金趋势", "北向": "北向"}.get(c, c)
                                for c in available]
                st.dataframe(table.set_index("概念"), use_container_width=True, height=500)

        # —— 量价背离 Top 10 (蓄力中的概念) ——
        st.subheader("资金已进、价尚未动 — 蓄力中的概念")
        if "vol_price_divergence" in scores.columns:
            top_div = scores.nlargest(10, "vol_price_divergence")
            cols_div = st.columns(5)
            for i, (_, row) in enumerate(top_div.iterrows()):
                with cols_div[i % 5]:
                    div_val = row.get("vol_price_divergence", 0)
                    ff_val = row.get("fund_flow_score", 0)
                    color = ACCENT if div_val > 0.2 else INK_SOFT
                    st.metric(
                        row["concept_name"],
                        f"{div_val:+.2f}",
                        delta=f"资金流 {ff_val:+.2f}",
                        delta_color="normal" if ff_val > 0 else "inverse",
                    )

# ———— Tab 4: 观象 ————
with tab4:
    st.subheader("概念板块预警信号")

    scores = load_concept_scores()

    if scores.empty:
        st.info("暂无数据，请先运行评分。")
    else:
        from engine.signal import generate_concept_signals
        signals = generate_concept_signals()

        if not signals:
            st.info("当前无特殊预警信号。")

        high_sigs = [s for s in signals if s["urgency"] == "high"]
        med_sigs = [s for s in signals if s["urgency"] == "medium"]
        low_sigs = [s for s in signals if s["urgency"] == "low"]

        if high_sigs:
            st.error(f"高优先级信号 ({len(high_sigs)})")
            for s in high_sigs:
                st.markdown(f"- **{s['concept']}** — {s['type']}: {s['detail']}")

        if med_sigs:
            st.warning(f"中优先级信号 ({len(med_sigs)})")
            for s in med_sigs:
                st.markdown(f"- **{s['concept']}** — {s['type']}: {s['detail']}")

        if low_sigs:
            st.info(f"低优先级信号 ({len(low_sigs)})")
            for s in low_sigs:
                st.markdown(f"- **{s['concept']}** — {s['type']}: {s['detail']}")

        # 评分变化趋势
        st.subheader("评分趋势 (近3期)")
        score_hist = load_concept_score_history()
        if not score_hist.empty:
            score_hist["eval_date"] = pd.to_datetime(score_hist["eval_date"])
            dates = sorted(score_hist["eval_date"].unique())[-3:]
            if len(dates) >= 2:
                trend_data = []
                for d in dates:
                    period = score_hist[score_hist["eval_date"] == d]
                    for _, row in period.iterrows():
                        trend_data.append({
                            "eval_date": d,
                            "concept_name": row["concept_name"],
                            "total_score": row.get("total_score", 0),
                        })
                trend_df = pd.DataFrame(trend_data)
                if not trend_df.empty:
                    fig_trend = px.line(
                        trend_df, x="eval_date", y="total_score",
                        color="concept_name",
                        color_discrete_sequence=ZEN_PALETTE,
                        title="各概念综合评分变化趋势",
                    )
                    fig_trend.update_traces(line=dict(width=2.5))
                    fig_trend.update_layout(**ZEN_LAYOUT)
                    fig_trend.update_layout(height=500)
                    st.plotly_chart(fig_trend, use_container_width=True)

# ———— Tab 5: 回測 ————
with tab5:
    st.subheader("概念板块历史回测")

    bt_df = load_concept_backtest()

    if bt_df.empty:
        st.warning("暂无回测数据。请先运行 `python main.py backtest`。")
    else:
        bt_df["trade_date"] = pd.to_datetime(bt_df["trade_date"])

        # 绩效曲线
        st.plotly_chart(make_performance_chart(bt_df), use_container_width=True)

        # 绩效指标
        port = bt_df["portfolio_return"].values
        bench = bt_df["benchmark_return"].values

        port_cum = np.prod(1 + port) - 1
        bench_cum = np.prod(1 + bench) - 1
        years = len(port) / 12
        port_ann = (1 + port_cum) ** (1 / years) - 1 if years > 0 else 0
        bench_ann = (1 + bench_cum) ** (1 / years) - 1 if years > 0 else 0
        max_dd = np.min(np.cumprod(1 + port) / np.maximum.accumulate(np.cumprod(1 + port)) - 1)
        sharpe = np.mean(port) / np.std(port) * np.sqrt(12) if np.std(port) > 0 else 0
        win_rate = np.mean(port > bench)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("策略年化收益", f"{port_ann:.2%}")
        m2.metric("基准年化收益", f"{bench_ann:.2%}")
        m3.metric("超额收益", f"{port_ann - bench_ann:.2%}")
        m4.metric("夏普比率", f"{sharpe:.2f}")
        m5.metric("最大回撤", f"{max_dd:.2%}")
        m6.metric("月胜率", f"{win_rate:.1%}")

        # 完整排名表
        st.subheader("概念板块完整排名 (最新一期)")
        scores_all = load_concept_scores()
        if not scores_all.empty:
            st.dataframe(
                scores_all[["rank", "concept_name", "total_score",
                           "momentum_score", "fund_flow_score", "sentiment_score"]]
                .rename(columns={
                    "rank": "排名", "concept_name": "概念",
                    "total_score": "综合评分", "momentum_score": "动量",
                    "fund_flow_score": "资金面", "sentiment_score": "情绪",
                }).set_index("排名"),
                use_container_width=True,
                height=400,
            )

        # 最近持仓
        st.subheader("最近持仓记录")
        recent_holdings = bt_df.sort_values("trade_date", ascending=False).head(12)
        if "holdings" in recent_holdings.columns:
            import json
            for _, row in recent_holdings.iterrows():
                try:
                    holds = json.loads(row["holdings"]) if isinstance(row["holdings"], str) else row["holdings"]
                    st.write(
                        f"{row['trade_date'].strftime('%Y-%m-%d')}:  " +
                        "、".join(holds[:BACKTEST_TOP_N])
                    )
                except Exception:
                    pass


# ———— Tab 6: 选股 ————
with tab6:
    # ====== 股票概念识别 ======
    st.subheader("股票概念识别")

    col_input, col_btn = st.columns([5, 1])
    with col_input:
        # 用 session_state 实现剪贴板导入
        if "stock_query_input" not in st.session_state:
            st.session_state.stock_query_input = ""

        stock_query = st.text_area(
            "输入股票代码或名称（每行一个，可从剪贴板粘贴）",
            value=st.session_state.stock_query_input,
            height=100,
            key="stock_query_area",
            placeholder="例如:\n000001\n平安银行\n002371\n北方华创",
            label_visibility="visible",
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("识别概念", use_container_width=True, type="primary"):
            st.session_state.stock_query_input = stock_query
            st.rerun()

    # 执行识别
    if st.session_state.stock_query_input.strip():
        query_text = st.session_state.stock_query_input.strip()
        queries = [q.strip() for q in query_text.split("\n") if q.strip()]

        if queries:
            # 加载概念关键词
            from config import CONCEPT_KEYWORDS
            from data.stock_fetcher import fetch_financial_statements, match_concepts_to_stocks

            # 从全市场财报获取股票名称→代码映射
            @st.cache_data(ttl=3600)
            def get_stock_name_map():
                try:
                    fin = fetch_financial_statements(report_date="20241231")
                    if not fin.empty:
                        name_to_code = {}
                        code_to_name = {}
                        for _, r in fin.iterrows():
                            code = str(r.get("stock_code", ""))
                            name = str(r.get("stock_name", ""))
                            if code and name:
                                name_to_code[name] = code
                                code_to_name[code] = name
                        return name_to_code, code_to_name
                except Exception:
                    pass
                return {}, {}

            name_to_code, code_to_name = get_stock_name_map()

            # 解析输入：判断是代码还是名称
            results = []
            for q in queries:
                identified_code = None
                identified_name = None
                matched_concepts = []

                # 尝试匹配代码
                if q in code_to_name:
                    identified_code = q
                    identified_name = code_to_name[q]
                # 尝试匹配名称
                elif q in name_to_code:
                    identified_code = name_to_code[q]
                    identified_name = q
                # 模糊匹配名称
                else:
                    for name, code in name_to_code.items():
                        if q in name or name in q:
                            identified_code = code
                            identified_name = name
                            break

                if identified_code and identified_name:
                    # 关键词匹配概念
                    for concept, keywords in CONCEPT_KEYWORDS.items():
                        for kw in keywords:
                            if kw and (kw in identified_name or kw == identified_name):
                                matched_concepts.append(concept)
                                break

                    results.append({
                        "query": q,
                        "stock_code": identified_code,
                        "stock_name": identified_name,
                        "concepts": matched_concepts if matched_concepts else ["未匹配到热门概念"],
                        "concept_count": len(matched_concepts),
                    })
                else:
                    results.append({
                        "query": q,
                        "stock_code": "",
                        "stock_name": "未识别",
                        "concepts": ["未找到该股票"],
                        "concept_count": 0,
                    })

            # 展示结果
            if results:
                # 汇总卡片
                total = len(results)
                recognized = sum(1 for r in results if r["stock_code"])
                with_concept = sum(1 for r in results if r["concept_count"] > 0)

                c1, c2, c3 = st.columns(3)
                c1.metric("输入总数", str(total))
                c2.metric("已识别", str(recognized))
                c3.metric("匹配到概念", str(with_concept))

                # 明细表
                st.markdown("---")
                for r in results:
                    if r["stock_code"]:
                        concept_tags = " · ".join(r["concepts"])
                        st.markdown(
                            f"**{r['stock_code']} {r['stock_name']}**  "
                            f"→ <span style='color:{ACCENT}'>{concept_tags}</span>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(f"~~{r['query']}~~ → 未识别", unsafe_allow_html=True)

            st.markdown("---")

    # ====== 精选个股 (原有功能) ======
    st.subheader("概念板块精选个股")

    # 加载个股评分
    @st.cache_data(ttl=1800)
    def load_stock_scores():
        try:
            from db.models import StockScores
            session = get_session()
            query = session.query(StockScores).order_by(StockScores.eval_date.desc())
            df = pd.read_sql(query.statement, session.bind)
            session.close()
            if not df.empty:
                latest_date = df["eval_date"].max()
                return df[df["eval_date"] == latest_date].sort_values("rank")
        except Exception:
            pass
        return pd.DataFrame()

    stock_scores = load_stock_scores()

    if stock_scores.empty:
        st.warning("暂无个股评分数据。请先运行 `python main.py fetch-stocks` 拉取个股数据，再运行 `python main.py score-stocks` 生成评分。")
    else:
        # 概念板块选择器
        all_concepts = sorted(stock_scores["concept_name"].dropna().unique())
        if all_concepts:
            selected_concept = st.selectbox(
                "筛选概念板块", ["全部"] + all_concepts
            )
            if selected_concept != "全部":
                display = stock_scores[stock_scores["concept_name"] == selected_concept]
            else:
                display = stock_scores
        else:
            display = stock_scores

        col1, col2 = st.columns([3, 2])

        with col1:
            # 个股排名柱状图
            top_stocks = display.nlargest(15, "total_score").sort_values("total_score", ascending=True)
            fig_stocks = go.Figure()
            fig_stocks.add_trace(go.Bar(
                y=[f"{c} {n}" for c, n in zip(top_stocks["stock_code"], top_stocks["stock_name"])],
                x=top_stocks["total_score"],
                orientation="h",
                marker_color=[RED_INK if v < 0 else ACCENT for v in top_stocks["total_score"]],
                marker_line=dict(width=0),
                text=[f"{v:.2f}" for v in top_stocks["total_score"]],
                textposition="outside",
                textfont=dict(color=INK_SOFT, size=11),
            ))
            fig_stocks.update_layout(**ZEN_LAYOUT)
            fig_stocks.update_layout(
                title="个股综合评分排名",
                height=500,
                xaxis_title="综合评分 (Z-score)",
            )
            st.plotly_chart(fig_stocks, use_container_width=True)

        with col2:
            # 三因子雷达图 (Top 5 个股)
            if len(display) > 0:
                top5_s = display.nlargest(5, "total_score")
                fig_radar = go.Figure()
                for _, row in top5_s.iterrows():
                    fig_radar.add_trace(go.Scatterpolar(
                        r=[row.get("quality_score", 0), row.get("value_score", 0),
                           row.get("timing_score", 0), row.get("quality_score", 0)],
                        theta=["好公司", "好价格", "好时机", "好公司"],
                        name=f"{row['stock_code']} {row.get('stock_name','')}",
                        fill="toself",
                        opacity=0.4,
                    ))
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[-2, 2]),
                        bgcolor=WHITE_C,
                    ),
                    title="Top 5 三因子雷达图",
                    height=500,
                    paper_bgcolor=PAPER,
                    font=dict(color=INK_SOFT, family="Noto Sans SC"),
                    legend=dict(orientation="h", y=-0.1, font=dict(size=9)),
                )
                st.plotly_chart(fig_radar, use_container_width=True)

        # 完整排名表
        st.subheader("个股完整排名")
        show_cols = ["rank", "stock_code", "stock_name", "concept_name",
                    "total_score", "quality_score", "value_score", "timing_score"]
        available_cols = [c for c in show_cols if c in display.columns]
        table_df = display[available_cols].rename(columns={
            "rank": "排名", "stock_code": "代码", "stock_name": "名称",
            "concept_name": "概念", "total_score": "综合评分",
            "quality_score": "好公司", "value_score": "好价格",
            "timing_score": "好时机",
        })
        st.dataframe(table_df.set_index("排名"), use_container_width=True, height=400)

        # 汇总统计
        st.subheader("概念板块选股汇总")
        if "concept_name" in display.columns:
            summary = display.groupby("concept_name").agg(
                入选数量=("stock_code", "count"),
                平均综合评分=("total_score", "mean"),
                最佳个股=("stock_name", "first"),
            ).round(3).sort_values("平均综合评分", ascending=False)
            st.dataframe(summary, use_container_width=True)


# —————————————————————————— Sidebar ——————————————————————————

st.sidebar.title("操 作")
st.sidebar.markdown("---")

if st.sidebar.button("初始化数据库", use_container_width=True):
    init_db()
    st.sidebar.success("数据库初始化完成")

st.sidebar.markdown("---")
st.sidebar.caption("数据源  AkShare / 同花顺")
st.sidebar.caption("概念板块 · 主题投资")
st.sidebar.caption("仅供研究参考，不构成投资建议")
