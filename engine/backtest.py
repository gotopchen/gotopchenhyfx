"""
回测引擎
每月初按综合评分选 Top N 行业等权配置
对比基准：31行业等权
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from db.engine import get_session
from db.models import IndustryIndexDaily, CompositeScores, BacktestResult
from data.cleaner import compute_zscore
from config import SW_INDUSTRIES, FACTOR_WEIGHTS, BACKTEST_TOP_N


def run_backtest(start_date: str = "2020-01-01", end_date: str = None):
    """
    运行回测并写入数据库
    Args:
        start_date: 回测起始
        end_date: 结束日期，默认今天
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    # 加载全部行业指数日线
    session = get_session()
    query = session.query(IndustryIndexDaily).filter(
        IndustryIndexDaily.industry_name.in_(SW_INDUSTRIES)
    )
    df = pd.read_sql(query.statement, session.bind)
    session.close()

    if df.empty:
        print("无数据，请先运行 fetch 拉取数据")
        return None

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["industry_name", "trade_date"])

    # 生成月度再平衡日期
    all_dates = df["trade_date"].unique()
    all_dates = pd.Series(all_dates).sort_values()
    monthly_dates = all_dates[all_dates.dt.is_month_end |
                              (all_dates.dt.month != all_dates.shift(-1).dt.month)]
    monthly_dates = monthly_dates[monthly_dates >= pd.Timestamp(start_date)]
    monthly_dates = monthly_dates[monthly_dates <= pd.Timestamp(end_date)]

    if len(monthly_dates) < 3:
        print("回测数据不足")
        return None

    results = []

    for i, rebal_date in enumerate(monthly_dates[:-1]):
        next_date = monthly_dates.iloc[i + 1]

        # 计算该时间点的因子评分（只看 rebal_date 之前的数据）
        scores = _calc_scores_at_date(df, rebal_date)

        if scores.empty:
            continue

        # 选 Top N
        top_n = scores.nlargest(BACKTEST_TOP_N, "total_score")
        holding_industries = top_n["industry_name"].tolist()

        # 计算持仓行业下一期收益
        portfolio_returns = []
        for ind in holding_industries:
            ind_data = df[df["industry_name"] == ind]
            ind_data = ind_data[(ind_data["trade_date"] > rebal_date) &
                                (ind_data["trade_date"] <= next_date)]
            if ind_data.empty or "close" not in ind_data.columns:
                continue
            start_price = df[(df["industry_name"] == ind) &
                             (df["trade_date"] <= rebal_date)]
            if start_price.empty:
                continue
            start_price = start_price["close"].iloc[-1]
            end_price = ind_data["close"].iloc[-1]
            if start_price > 0:
                portfolio_returns.append((end_price / start_price) - 1)

        # 计算基准收益 (31行业等权)
        bench_returns = []
        for ind in SW_INDUSTRIES:
            ind_data = df[df["industry_name"] == ind]
            ind_data = ind_data[(ind_data["trade_date"] > rebal_date) &
                                (ind_data["trade_date"] <= next_date)]
            if ind_data.empty:
                continue
            start_p = df[(df["industry_name"] == ind) &
                         (df["trade_date"] <= rebal_date)]
            if start_p.empty:
                continue
            start_p = start_p["close"].iloc[-1]
            end_p = ind_data["close"].iloc[-1]
            if start_p > 0:
                bench_returns.append((end_p / start_p) - 1)

        if portfolio_returns:
            results.append({
                "trade_date": next_date,
                "portfolio_return": np.mean(portfolio_returns),
                "benchmark_return": np.mean(bench_returns) if bench_returns else 0,
                "holdings": json.dumps(holding_industries, ensure_ascii=False),
            })

    if not results:
        print("未生成回测结果")
        return None

    result_df = pd.DataFrame(results)

    # 写入数据库
    session = get_session()
    for _, row in result_df.iterrows():
        session.merge(BacktestResult(
            trade_date=row["trade_date"],
            portfolio_return=row["portfolio_return"],
            benchmark_return=row["benchmark_return"],
            holdings=row["holdings"],
        ))
    session.commit()
    session.close()

    # 输出绩效指标
    metrics = _compute_metrics(result_df)
    return metrics


def _calc_scores_at_date(df: pd.DataFrame, eval_date: pd.Timestamp) -> pd.DataFrame:
    """在指定时点计算综合评分 (point-in-time)"""
    # 只看 eval_date 之前的数据
    hist = df[df["trade_date"] <= eval_date].copy()

    if hist.empty:
        return pd.DataFrame()

    scores = pd.DataFrame({"industry_name": SW_INDUSTRIES})

    # --- 资金面代理: 近20日成交额增长 + 近20日收益 ---
    lookback_20 = eval_date - pd.Timedelta(days=30)
    lookback_40 = eval_date - pd.Timedelta(days=55)

    if "amount" in hist.columns:
        p1 = hist[hist["trade_date"] >= lookback_20]
        p0 = hist[(hist["trade_date"] >= lookback_40) &
                  (hist["trade_date"] < lookback_20)]

        amt1 = p1.groupby("industry_name")["amount"].sum().reset_index()
        amt1.columns = ["industry_name", "amt1"]
        amt0 = p0.groupby("industry_name")["amount"].sum().reset_index()
        amt0.columns = ["industry_name", "amt0"]

        scores = scores.merge(amt1, on="industry_name", how="left")
        scores = scores.merge(amt0, on="industry_name", how="left")
        scores["amt_growth"] = np.where(
            scores["amt0"].fillna(0) > 0,
            (scores["amt1"].fillna(0) - scores["amt0"]) / scores["amt0"],
            0
        )
        scores["fund_flow_score"] = compute_zscore(scores["amt_growth"].fillna(0))
    else:
        scores["fund_flow_score"] = 0

    # --- 动量: 4/12/26周收益 ---
    if "close" in hist.columns:
        for w, weight in [(4, 0.25), (12, 0.35), (26, 0.40)]:
            start = eval_date - pd.Timedelta(weeks=w)
            period = hist[hist["trade_date"] >= start]
            rets = []
            for name, grp in period.groupby("industry_name"):
                grp = grp.sort_values("trade_date")
                if len(grp) < 2:
                    rets.append({"industry_name": name, f"ret_{w}w": 0})
                    continue
                r = grp["close"].iloc[-1] / grp["close"].iloc[0] - 1
                rets.append({"industry_name": name, f"ret_{w}w": r})
            ret_df = pd.DataFrame(rets)
            if not ret_df.empty:
                scores = scores.merge(ret_df, on="industry_name", how="left")
                if f"ret_{w}w" in scores.columns:
                    scores[f"ret_{w}w"] = scores[f"ret_{w}w"].fillna(0)

        momentum_parts = []
        for w, weight in [(4, 0.25), (12, 0.35), (26, 0.40)]:
            col = f"ret_{w}w"
            if col in scores.columns:
                momentum_parts.append(compute_zscore(scores[col].fillna(0)) * weight)

        if momentum_parts:
            scores["momentum_score"] = sum(momentum_parts)
        else:
            scores["momentum_score"] = 0
    else:
        scores["momentum_score"] = 0

    # --- 宏观/情绪/估值 (简化版) ---
    scores["macro_score"] = 0
    scores["sentiment_score"] = scores["momentum_score"].fillna(0) * 0.5  # 动量代理
    scores["valuation_score"] = 0

    # --- 综合 ---
    for c in ["fund_flow_score", "momentum_score", "macro_score",
              "sentiment_score", "valuation_score"]:
        scores[c] = scores[c].fillna(0)

    scores["total_score"] = (
        scores["fund_flow_score"] * FACTOR_WEIGHTS["fund_flow"] +
        scores["momentum_score"] * FACTOR_WEIGHTS["momentum"] +
        scores["macro_score"] * FACTOR_WEIGHTS["macro"] +
        scores["sentiment_score"] * FACTOR_WEIGHTS["sentiment"] +
        scores["valuation_score"] * FACTOR_WEIGHTS["valuation"]
    )

    return scores.dropna(subset=["total_score"])


def _compute_metrics(result_df: pd.DataFrame) -> dict:
    """计算回测绩效指标"""
    if result_df.empty:
        return {}

    port = result_df["portfolio_return"].values
    bench = result_df["benchmark_return"].values

    # 累计收益
    port_cum = np.prod(1 + port) - 1
    bench_cum = np.prod(1 + bench) - 1

    # 年化收益 (假设月频)
    n_periods = len(port)
    years = n_periods / 12
    port_ann = (1 + port_cum) ** (1 / years) - 1 if years > 0 else 0
    bench_ann = (1 + bench_cum) ** (1 / years) - 1 if years > 0 else 0

    # 夏普比率 (无风险利率假设为0.025)
    rf_monthly = 0.025 / 12
    excess = port - rf_monthly
    sharpe = np.mean(excess) / np.std(excess) * np.sqrt(12) if np.std(excess) > 0 else 0

    # 最大回撤
    port_cum_series = np.cumprod(1 + port)
    running_max = np.maximum.accumulate(port_cum_series)
    drawdowns = (port_cum_series - running_max) / running_max
    max_dd = np.min(drawdowns)

    # 月度胜率
    win_rate = np.mean(port > bench)

    # 超额收益
    excess_ret = port - bench
    tracking_error = np.std(excess_ret) * np.sqrt(12)
    information_ratio = np.mean(excess_ret) / np.std(excess_ret) * np.sqrt(12) \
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
        "信息比率": f"{information_ratio:.2f}",
        "超额收益(年化)": f"{port_ann - bench_ann:.2%}",
    }

    print("\n" + "=" * 50)
    print("回测绩效指标")
    print("=" * 50)
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics


def weight_sensitivity_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    因子权重敏感性分析
    在各权重 ±10% 范围内测试收益率变化
    """
    base_weights = FACTOR_WEIGHTS.copy()
    results = []

    factors = list(base_weights.keys())
    for factor in factors:
        for delta in [-0.1, -0.05, 0, 0.05, 0.1]:
            test_weights = base_weights.copy()
            test_weights[factor] += delta
            # 重新归一化
            total = sum(test_weights.values())
            test_weights = {k: v / total for k, v in test_weights.items()}

            # 使用此权重重新计算综合评分并回测...
            # (此处为占位，完整实现需重新跑回测)
            results.append({
                "factor": factor,
                "delta": delta,
                "weight": test_weights[factor],
            })

    return pd.DataFrame(results)
