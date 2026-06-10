"""
个股三因子策略回测引擎
月频调仓 · Top 5 等权 · 点-in-time 数据
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from db.engine import get_session
from db.models import StockDaily, StockFinancials, StockScores
from data.cleaner import compute_zscore


def run_stock_backtest(start_date: str = "2021-01-01",
                       end_date: str = None,
                       top_n: int = 5,
                       stock_codes: list = None,
                       daily_df: pd.DataFrame = None,
                       financials_by_quarter: dict = None) -> dict:
    """
    个股三因子月频回测
    Args:
        start_date: 回测起始
        end_date: 结束日期
        top_n: 每期选股数量
        stock_codes: 候选股票池（默认从 daily_df 取）
        daily_df: 个股日线大表
        financials_by_quarter: {report_date_str: DataFrame} 各季度财报
    Returns: 绩效指标 + 回测明细
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    if daily_df is None:
        daily_df = _load_daily_from_db()
    if daily_df.empty:
        print("无日线数据")
        return {}

    daily_df = daily_df.copy()
    daily_df["trade_date"] = pd.to_datetime(daily_df["trade_date"])
    daily_df = daily_df.sort_values(["stock_code", "trade_date"])

    if stock_codes is None:
        stock_codes = daily_df["stock_code"].unique().tolist()

    print(f"回测: {start_date} → {end_date}")
    print(f"候选股池: {len(stock_codes)} 只")
    print(f"日线数据: {len(daily_df)} 行, {daily_df['stock_code'].nunique()} 只")

    # 月度再平衡日期
    all_dates = pd.Series(daily_df["trade_date"].unique()).sort_values()
    monthly = all_dates[
        all_dates.dt.is_month_end |
        (all_dates.dt.month != all_dates.shift(-1).dt.month)
    ]
    monthly = monthly[(monthly >= pd.Timestamp(start_date)) &
                      (monthly <= pd.Timestamp(end_date))]

    if len(monthly) < 3:
        print("回测数据不足")
        return {}

    print(f"调仓期数: {len(monthly)}")

    results = []
    for i, rebal_date in enumerate(monthly[:-1]):
        next_date = monthly.iloc[i + 1]

        # Point-in-time 评分
        scores = _score_at_date(daily_df, rebal_date, stock_codes,
                                financials_by_quarter)

        if scores.empty:
            continue

        # 选 Top N
        top = scores.nlargest(top_n, "total_score")
        holdings = top["stock_code"].tolist()

        # 计算持仓收益
        port_rets = []
        for code in holdings:
            r = _calc_period_return(daily_df, code, rebal_date, next_date)
            if r is not None:
                port_rets.append(r)

        # 基准: 全部候选股等权
        bench_rets = []
        for code in stock_codes:
            r = _calc_period_return(daily_df, code, rebal_date, next_date)
            if r is not None:
                bench_rets.append(r)

        if port_rets and bench_rets:
            results.append({
                "trade_date": next_date,
                "portfolio_return": np.mean(port_rets),
                "benchmark_return": np.mean(bench_rets),
                "holdings": json.dumps(holdings, ensure_ascii=False),
            })

        if (i + 1) % 12 == 0:
            print(f"  进度: {i+1}/{len(monthly)-1} "
                  f"({next_date.strftime('%Y-%m')})")

    if not results:
        print("未生成回测结果")
        return {}

    result_df = pd.DataFrame(results)
    metrics = _compute_metrics(result_df, start_date, end_date)

    return {
        "metrics": metrics,
        "details": result_df,
    }


def _score_at_date(daily_df: pd.DataFrame,
                   eval_date: pd.Timestamp,
                   stock_codes: list,
                   financials_by_quarter: dict = None) -> pd.DataFrame:
    """
    Point-in-time 评分 — 调用完整的 10 因子模块
    好公司(Q1~Q4) + 好价格(V1~V3) + 好时机(T1~T3)
    """
    hist = daily_df[daily_df["trade_date"] <= eval_date].copy()
    if hist.empty or "close" not in hist.columns:
        return pd.DataFrame()

    # ———— 准备点-in-time 财报数据 ————
    all_fin_list = []
    fin_latest = None
    if financials_by_quarter:
        available_dates = sorted(financials_by_quarter.keys())
        latest_fin_date = None
        for d in available_dates:
            if pd.Timestamp(d) <= eval_date:
                latest_fin_date = d
        if latest_fin_date:
            fin_latest = financials_by_quarter[latest_fin_date].copy()
            fin_latest["report_date"] = pd.to_datetime(latest_fin_date)
            all_fin_list.append(fin_latest)
            # 历史财报 (用于趋势计算)
            for d in available_dates:
                if pd.Timestamp(d) < pd.Timestamp(latest_fin_date):
                    prev = financials_by_quarter[d].copy()
                    prev["report_date"] = pd.to_datetime(d)
                    all_fin_list.append(prev)

    if all_fin_list:
        fin_multi = pd.concat(all_fin_list, ignore_index=True)
    elif fin_latest is not None:
        fin_multi = fin_latest
    else:
        fin_multi = None

    # ———— 1. 好公司 Quality (40%) ————
    try:
        from factors.stock_quality import calc_quality_factor
        quality = calc_quality_factor(hist, fin_multi if fin_multi is not None else pd.DataFrame())
        if not quality.empty:
            quality = quality[quality["stock_code"].isin(stock_codes)]
    except Exception:
        quality = pd.DataFrame()

    # ———— 2. 好价格 Value (30%) ————
    try:
        from factors.stock_value import calc_value_factor
        value = calc_value_factor(hist, fin_latest if fin_latest is not None else pd.DataFrame())
        if not value.empty:
            value = value[value["stock_code"].isin(stock_codes)]
    except Exception:
        value = pd.DataFrame()

    # ———— 3. 好时机 Timing (30%) ————
    try:
        from factors.stock_timing import calc_timing_factor
        timing = calc_timing_factor(hist)
        if not timing.empty:
            timing = timing[timing["stock_code"].isin(stock_codes)]
    except Exception:
        timing = pd.DataFrame()

    # ———— 合并 ————
    scores = pd.DataFrame({"stock_code": list(stock_codes)})

    for df, prefix in [(quality, "quality"), (value, "value"), (timing, "timing")]:
        if df is not None and not df.empty and f"{prefix}_score" in df.columns:
            scores = scores.merge(
                df[["stock_code", f"{prefix}_score"]],
                on="stock_code", how="left"
            )
        else:
            scores[f"{prefix}_score"] = 0.0

    for c in ["quality_score", "value_score", "timing_score"]:
        scores[c] = scores[c].fillna(0)

    # ———— 市场温度动态权重 ————
    w_q, w_v, w_t = 0.40, 0.30, 0.30
    if len(hist) > 0 and "close" in hist.columns:
        # 用候选股中位数 20 日涨幅判断热度
        try:
            latest = hist.sort_values("trade_date").groupby("stock_code").last()
            median_ret = np.median(latest["change_pct"].dropna()) * 20 if "change_pct" in latest.columns else 0
            if median_ret > 0.10:   # 过热 → 降价值 升时机
                w_v, w_t = 0.20, 0.40
            elif median_ret < -0.05:  # 回调 → 升价值 降时机
                w_v, w_t = 0.40, 0.20
        except Exception:
            pass

    # ———— 综合评分 ————
    scores["total_score"] = (
        scores["quality_score"] * w_q +
        scores["value_score"] * w_v +
        scores["timing_score"] * w_t
    )

    scores = scores.dropna(subset=["total_score"])
    scores["total_score"] = compute_zscore(scores["total_score"])
    return scores


def _calc_period_return(daily_df, code, start_date, end_date):
    """计算个股在一个调仓期的收益"""
    period = daily_df[(daily_df["stock_code"] == code) &
                      (daily_df["trade_date"] > start_date) &
                      (daily_df["trade_date"] <= end_date)]
    if period.empty or "close" not in period.columns:
        return None

    # 取 start_date 当天或之前最后的收盘价
    before = daily_df[(daily_df["stock_code"] == code) &
                      (daily_df["trade_date"] <= start_date)]
    if before.empty:
        return None

    start_price = before["close"].iloc[-1]
    end_price = period["close"].iloc[-1]
    if start_price > 0:
        return (end_price / start_price) - 1
    return None


def _load_daily_from_db() -> pd.DataFrame:
    """从数据库加载所有个股日线"""
    session = get_session()
    query = session.query(StockDaily)
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    return df


def _compute_metrics(result_df, start_date, end_date):
    """计算绩效指标"""
    port = result_df["portfolio_return"].values
    bench = result_df["benchmark_return"].values

    port_cum = np.prod(1 + port) - 1
    bench_cum = np.prod(1 + bench) - 1
    n = len(port)
    years = n / 12
    port_ann = (1 + port_cum) ** (1 / years) - 1 if years > 0 else 0
    bench_ann = (1 + bench_cum) ** (1 / years) - 1 if years > 0 else 0

    rf_monthly = 0.025 / 12
    excess = port - rf_monthly
    sharpe = np.mean(excess) / np.std(excess) * np.sqrt(12) if np.std(excess) > 0 else 0

    cum = np.cumprod(1 + port)
    running_max = np.maximum.accumulate(cum)
    drawdowns = (cum - running_max) / running_max
    max_dd = np.min(drawdowns)

    win_rate = np.mean(port > bench)
    excess_ret = port - bench
    info_ratio = (np.mean(excess_ret) / np.std(excess_ret) * np.sqrt(12)
                  if np.std(excess_ret) > 0 else 0)

    metrics = {
        "回测期间": f"{result_df['trade_date'].min().date()} ~ {result_df['trade_date'].max().date()}",
        "调仓次数": n,
        "策略累计收益": f"{port_cum:.2%}",
        "基准累计收益": f"{bench_cum:.2%}",
        "策略年化收益": f"{port_ann:.2%}",
        "基准年化收益": f"{bench_ann:.2%}",
        "超额收益(年化)": f"{port_ann - bench_ann:.2%}",
        "夏普比率": f"{sharpe:.2f}",
        "最大回撤": f"{max_dd:.2%}",
        "月度胜率": f"{win_rate:.1%}",
        "信息比率": f"{info_ratio:.2f}",
    }

    print("\n" + "=" * 50)
    print(f"回测绩效 ({start_date} → {end_date})")
    print("=" * 50)
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics
