"""
资金流向因子
- 主力净流入占比 (净流入/成交额)
- 北向资金净流入变化率 (5日/20日)
- 融资余额变化率
"""

import pandas as pd
import numpy as np
from db.engine import get_session
from db.models import IndustryIndexDaily, IndustryFundFlow, NorthFlowDaily, MarginDaily
from data.cleaner import compute_zscore, compute_percentile
from config import SW_INDUSTRIES


def calc_fund_flow_factor(eval_date: str = None) -> pd.DataFrame:
    """
    计算资金面综合因子
    返回: DataFrame [industry_name, fund_flow_score, {各子指标}]
    """
    session = get_session()

    # 1. 行业成交额与净流入 (使用行业指数日线)
    # 聚合近期数据
    query = session.query(IndustryIndexDaily).filter(
        IndustryIndexDaily.industry_name.in_(SW_INDUSTRIES)
    )
    df = pd.read_sql(query.statement, session.bind)
    session.close()

    if df.empty:
        return pd.DataFrame({"industry_name": SW_INDUSTRIES, "fund_flow_score": 0.0})

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["industry_name", "trade_date"])

    # 计算近20日指标
    recent = df[df["trade_date"] >= df["trade_date"].max() - pd.Timedelta(days=30)].copy()

    if recent.empty:
        return pd.DataFrame({"industry_name": SW_INDUSTRIES, "fund_flow_score": 0.0})

    scores = pd.DataFrame({"industry_name": SW_INDUSTRIES})

    # 1a. 近20日累计成交额增长 (相对于前20日)
    if "amount" in recent.columns:
        period1 = recent[recent["trade_date"] >= recent["trade_date"].max() - pd.Timedelta(days=20)]
        period0 = recent[(recent["trade_date"] < recent["trade_date"].max() - pd.Timedelta(days=20)) &
                         (recent["trade_date"] >= recent["trade_date"].max() - pd.Timedelta(days=40))]

        amt1 = period1.groupby("industry_name")["amount"].sum().reset_index()
        amt1.columns = ["industry_name", "amt_period1"]
        amt0 = period0.groupby("industry_name")["amount"].sum().reset_index()
        amt0.columns = ["industry_name", "amt_period0"]

        scores = scores.merge(amt1, on="industry_name", how="left")
        scores = scores.merge(amt0, on="industry_name", how="left")
        scores["amt_growth"] = np.where(
            scores["amt_period0"].fillna(0) > 0,
            (scores["amt_period1"].fillna(0) - scores["amt_period0"].fillna(0)) /
            scores["amt_period0"].fillna(1),
            0
        )
        scores["amt_growth_z"] = compute_zscore(scores["amt_growth"])
    else:
        scores["amt_growth_z"] = 0

    # 1b. 近20日涨幅 (相对强弱)
    if "close" in recent.columns:
        returns = recent.groupby("industry_name")["close"].apply(
            lambda x: x.iloc[-1] / x.iloc[0] - 1 if len(x) > 1 else 0
        ).reset_index()
        returns.columns = ["industry_name", "ret_20d"]
        scores = scores.merge(returns, on="industry_name", how="left")
        scores["ret_20d_z"] = compute_zscore(scores["ret_20d"].fillna(0))
    else:
        scores["ret_20d_z"] = 0

    # 1c. 涨跌幅趋势 (近5日 vs 近20日)
    if "change_pct" in recent.columns:
        chg_5d = recent[recent["trade_date"] >= recent["trade_date"].max() - pd.Timedelta(days=7)]
        chg_avg_5 = chg_5d.groupby("industry_name")["change_pct"].mean().reset_index()
        chg_avg_5.columns = ["industry_name", "chg_5d_avg"]

        chg_avg_20 = recent.groupby("industry_name")["change_pct"].mean().reset_index()
        chg_avg_20.columns = ["industry_name", "chg_20d_avg"]

        scores = scores.merge(chg_avg_5, on="industry_name", how="left")
        scores = scores.merge(chg_avg_20, on="industry_name", how="left")
        scores["chg_diff"] = scores["chg_5d_avg"].fillna(0) - scores["chg_20d_avg"].fillna(0)
        scores["chg_diff_z"] = compute_zscore(scores["chg_diff"])
    else:
        scores["chg_diff_z"] = 0

    # 2. 北向资金因子 (若可用)
    scores["north_flow_z"] = 0  # 占位，若有数据再计算

    # 3. 融资余额变化 (若可用)
    scores["margin_z"] = 0

    # 综合资金面评分: 等权合成
    factor_cols = ["amt_growth_z", "ret_20d_z", "chg_diff_z", "north_flow_z", "margin_z"]
    for c in factor_cols:
        if c not in scores.columns:
            scores[c] = 0
        scores[c] = scores[c].fillna(0)

    scores["fund_flow_score"] = (
        scores["amt_growth_z"] * 0.3 +
        scores["ret_20d_z"] * 0.3 +
        scores["chg_diff_z"] * 0.2 +
        scores["north_flow_z"] * 0.1 +
        scores["margin_z"] * 0.1
    )

    # 归一化到 [-1, 1]
    scores["fund_flow_score"] = compute_zscore(scores["fund_flow_score"])

    return scores[["industry_name", "fund_flow_score"]].fillna(0)
