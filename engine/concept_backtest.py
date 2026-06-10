"""
概念板块回测引擎
每月初按综合评分选 Top N 概念等权配置
对比基准: 全部概念等权
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime
from db.engine import get_session
from db.models import ConceptIndexDaily, CompositeConceptScores, ConceptBacktestResult
from data.cleaner import compute_zscore


def run_concept_backtest(start_date: str = "2020-01-01", end_date: str = None, top_n: int = 5):
    """运行概念板块回测并写入数据库"""
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    session = get_session()
    query = session.query(ConceptIndexDaily)
    df = pd.read_sql(query.statement, session.bind)
    session.close()

    if df.empty:
        print("无概念板块数据，请先运行 fetch 拉取数据")
        return None

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["concept_name", "trade_date"])

    all_concepts = df["concept_name"].unique().tolist()
    if len(all_concepts) < top_n:
        print(f"概念数量 ({len(all_concepts)}) 不足 top_n ({top_n})")
        return None

    # 月度再平衡日期
    all_dates = pd.Series(df["trade_date"].unique()).sort_values()
    monthly_dates = all_dates[
        all_dates.dt.is_month_end |
        (all_dates.dt.month != all_dates.shift(-1).dt.month)
    ]
    monthly_dates = monthly_dates[monthly_dates >= pd.Timestamp(start_date)]
    monthly_dates = monthly_dates[monthly_dates <= pd.Timestamp(end_date)]

    if len(monthly_dates) < 3:
        print("回测数据不足")
        return None

    results = []

    for i, rebal_date in enumerate(monthly_dates[:-1]):
        next_date = monthly_dates.iloc[i + 1]

        scores = _calc_concept_scores_at_date(df, rebal_date, all_concepts)
        if scores.empty:
            continue

        top_n_concepts = scores.nlargest(top_n, "total_score")
        holding_concepts = top_n_concepts["concept_name"].tolist()

        # 策略持仓收益
        portfolio_returns = []
        for cn in holding_concepts:
            c_data = df[df["concept_name"] == cn]
            period = c_data[(c_data["trade_date"] > rebal_date) &
                           (c_data["trade_date"] <= next_date)]
            if period.empty or "close" not in period.columns:
                continue
            start_p = df[(df["concept_name"] == cn) &
                        (df["trade_date"] <= rebal_date)]
            if start_p.empty:
                continue
            start_p = start_p["close"].iloc[-1]
            end_p = period["close"].iloc[-1]
            if start_p > 0:
                portfolio_returns.append((end_p / start_p) - 1)

        # 基准收益 (全部概念等权)
        bench_returns = []
        for cn in all_concepts:
            c_data = df[df["concept_name"] == cn]
            period = c_data[(c_data["trade_date"] > rebal_date) &
                           (c_data["trade_date"] <= next_date)]
            if period.empty:
                continue
            start_p = df[(df["concept_name"] == cn) &
                        (df["trade_date"] <= rebal_date)]
            if start_p.empty:
                continue
            start_p = start_p["close"].iloc[-1]
            end_p = period["close"].iloc[-1]
            if start_p > 0:
                bench_returns.append((end_p / start_p) - 1)

        if portfolio_returns:
            results.append({
                "trade_date": next_date,
                "portfolio_return": np.mean(portfolio_returns),
                "benchmark_return": np.mean(bench_returns) if bench_returns else 0,
                "holdings": json.dumps(holding_concepts, ensure_ascii=False),
            })

    if not results:
        print("未生成回测结果")
        return None

    result_df = pd.DataFrame(results)

    # 写入数据库
    session = get_session()
    for _, row in result_df.iterrows():
        session.merge(ConceptBacktestResult(
            trade_date=row["trade_date"],
            portfolio_return=row["portfolio_return"],
            benchmark_return=row["benchmark_return"],
            holdings=row["holdings"],
        ))
    session.commit()
    session.close()

    metrics = _compute_concept_metrics(result_df)
    return metrics


def _calc_concept_scores_at_date(df: pd.DataFrame, eval_date: pd.Timestamp,
                                  concepts: list) -> pd.DataFrame:
    """Point-in-time 概念评分"""
    hist = df[df["trade_date"] <= eval_date].copy()
    if hist.empty:
        return pd.DataFrame()

    scores = pd.DataFrame({"concept_name": concepts})

    # --- 动量: 4/12 周 ---
    if "close" in hist.columns:
        for w, weight in [(4, 0.35), (12, 0.40)]:
            start = eval_date - pd.Timedelta(weeks=w)
            period = hist[hist["trade_date"] >= start]
            rets = []
            for name, grp in period.groupby("concept_name"):
                grp = grp.sort_values("trade_date")
                if len(grp) < 2:
                    rets.append({"concept_name": name, f"ret_{w}w": 0})
                    continue
                r = grp["close"].iloc[-1] / grp["close"].iloc[0] - 1
                rets.append({"concept_name": name, f"ret_{w}w": r})
            ret_df = pd.DataFrame(rets)
            if not ret_df.empty:
                scores = scores.merge(ret_df, on="concept_name", how="left")
                if f"ret_{w}w" in scores.columns:
                    scores[f"ret_{w}w"] = scores[f"ret_{w}w"].fillna(0)

        # 趋势: MA5 vs MA20
        trends = []
        for name, grp in hist.groupby("concept_name"):
            grp = grp.sort_values("trade_date")
            if len(grp) < 20:
                trends.append({"concept_name": name, "trend": 0})
                continue
            ma5 = grp["close"].iloc[-5:].mean()
            ma20 = grp["close"].iloc[-20:].mean()
            t = (ma5 / ma20 - 1) if ma20 > 0 else 0
            trends.append({"concept_name": name, "trend": t})
        trend_df = pd.DataFrame(trends)
        scores = scores.merge(trend_df, on="concept_name", how="left")
        scores["trend"] = scores["trend"].fillna(0)

        momentum_parts = []
        for w, weight in [(4, 0.35), (12, 0.40)]:
            col = f"ret_{w}w"
            if col in scores.columns:
                momentum_parts.append(compute_zscore(scores[col].fillna(0)) * weight)
        if "trend" in scores.columns:
            momentum_parts.append(compute_zscore(scores["trend"].fillna(0)) * 0.25)
        scores["momentum_score"] = sum(momentum_parts) if momentum_parts else 0
    else:
        scores["momentum_score"] = 0

    # --- 资金面: 近20日成交额增长 ---
    if "amount" in hist.columns:
        lookback_20 = eval_date - pd.Timedelta(days=30)
        lookback_40 = eval_date - pd.Timedelta(days=55)

        p1 = hist[hist["trade_date"] >= lookback_20]
        p0 = hist[(hist["trade_date"] >= lookback_40) &
                  (hist["trade_date"] < lookback_20)]

        amt1 = p1.groupby("concept_name")["amount"].sum().reset_index()
        amt1.columns = ["concept_name", "amt1"]
        amt0 = p0.groupby("concept_name")["amount"].sum().reset_index()
        amt0.columns = ["concept_name", "amt0"]

        scores = scores.merge(amt1, on="concept_name", how="left")
        scores = scores.merge(amt0, on="concept_name", how="left")
        scores["amt_growth"] = np.where(
            scores["amt0"].fillna(0) > 0,
            (scores["amt1"].fillna(0) - scores["amt0"]) / scores["amt0"],
            0
        )
        scores["fund_flow_score"] = compute_zscore(scores["amt_growth"].fillna(0))
    else:
        scores["fund_flow_score"] = 0

    scores["sentiment_score"] = scores["momentum_score"].fillna(0) * 0.6

    for c in ["momentum_score", "fund_flow_score", "sentiment_score"]:
        scores[c] = scores[c].fillna(0)

    scores["total_score"] = (
        scores["momentum_score"] * 0.50 +
        scores["fund_flow_score"] * 0.35 +
        scores["sentiment_score"] * 0.15
    )

    return scores.dropna(subset=["total_score"])


def _compute_concept_metrics(result_df: pd.DataFrame) -> dict:
    """计算回测绩效指标"""
    if result_df.empty:
        return {}

    port = result_df["portfolio_return"].values
    bench = result_df["benchmark_return"].values

    port_cum = np.prod(1 + port) - 1
    bench_cum = np.prod(1 + bench) - 1
    n_periods = len(port)
    years = n_periods / 12
    port_ann = (1 + port_cum) ** (1 / years) - 1 if years > 0 else 0
    bench_ann = (1 + bench_cum) ** (1 / years) - 1 if years > 0 else 0

    rf_monthly = 0.025 / 12
    excess = port - rf_monthly
    sharpe = np.mean(excess) / np.std(excess) * np.sqrt(12) if np.std(excess) > 0 else 0

    port_cum_series = np.cumprod(1 + port)
    running_max = np.maximum.accumulate(port_cum_series)
    drawdowns = (port_cum_series - running_max) / running_max
    max_dd = np.min(drawdowns)
    win_rate = np.mean(port > bench)
    excess_ret = port - bench
    info_ratio = np.mean(excess_ret) / np.std(excess_ret) * np.sqrt(12) \
        if np.std(excess_ret) > 0 else 0

    metrics = {
        "回测期间": f"{result_df['trade_date'].min().date()} ~ {result_df['trade_date'].max().date()}",
        "调仓次数": n_periods,
        "策略累计收益": f"{port_cum:.2%}",
        "基准累计收益": f"{bench_cum:.2%}",
        "策略年化收益": f"{port_ann:.2%}",
        "基准年化收益": f"{bench_ann:.2%}",
        "夏普比率": f"{sharpe:.2f}",
        "最大回撤": f"{max_dd:.2%}",
        "月度胜率(相对基准)": f"{win_rate:.1%}",
        "信息比率": f"{info_ratio:.2f}",
        "超额收益(年化)": f"{port_ann - bench_ann:.2%}",
    }

    print("\n" + "=" * 50)
    print("概念板块回测绩效指标")
    print("=" * 50)
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics
