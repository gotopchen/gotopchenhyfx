"""
估值因子
基于行业指数历史PE/PB分位，低估值行业得分更高
"""

import pandas as pd
import numpy as np
from db.engine import get_session
from db.models import IndustryIndexDaily
from data.cleaner import compute_zscore, compute_percentile
from config import SW_INDUSTRIES, VALUATION_LOOKBACK_MONTHS


def calc_valuation_factor(eval_date: str = None) -> pd.DataFrame:
    """
    计算估值因子
    当前使用价格回撤分位作为估值代理（PE/PB需额外数据源）
    返回: DataFrame [industry_name, valuation_score]
    """
    session = get_session()
    query = session.query(IndustryIndexDaily).filter(
        IndustryIndexDaily.industry_name.in_(SW_INDUSTRIES)
    )
    df = pd.read_sql(query.statement, session.bind)
    session.close()

    scores = pd.DataFrame({"industry_name": SW_INDUSTRIES, "valuation_score": 0.0})

    if df.empty or "close" not in df.columns:
        return scores

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["industry_name", "trade_date"])

    latest_date = df["trade_date"].max()
    lookback_months = pd.DateOffset(months=VALUATION_LOOKBACK_MONTHS)
    cutoff = latest_date - lookback_months

    for name, grp in df.groupby("industry_name"):
        grp = grp.sort_values("trade_date")

        # 只看回溯期内数据
        historical = grp[grp["trade_date"] >= cutoff]
        if len(historical) < 20:
            continue

        latest_price = grp["close"].iloc[-1]
        hist_max = historical["close"].max()
        hist_min = historical["close"].min()

        if hist_max == hist_min:
            continue

        # 价格在历史区间的相对位置 (0 = 最低点, 1 = 最高点)
        price_position = (latest_price - hist_min) / (hist_max - hist_min)

        # 估值因子: 越便宜越好 → 得分 = 1 - price_position
        # 高位 → 低分; 低位 → 高分
        val_score = 1 - price_position

        # 加入回撤因子: 从最高点回撤越大, 可能越低估
        drawdown = (hist_max - latest_price) / hist_max if hist_max > 0 else 0
        val_score = val_score * 0.5 + drawdown * 0.5

        scores.loc[scores["industry_name"] == name, "valuation_score"] = val_score

    scores["valuation_score"] = compute_zscore(scores["valuation_score"])

    return scores[["industry_name", "valuation_score"]]
