"""
宏观映射因子
根据宏观指标变化方向，映射到受益行业
"""

import pandas as pd
import numpy as np
from db.engine import get_session
from db.models import MacroMonthly
from data.cleaner import compute_zscore
from config import SW_INDUSTRIES, MACRO_INDUSTRY_MAP


def calc_macro_factor(eval_date: str = None) -> pd.DataFrame:
    """
    计算宏观映射因子
    返回: DataFrame [industry_name, macro_score]
    """
    session = get_session()
    query = session.query(MacroMonthly)
    df = pd.read_sql(query.statement, session.bind)
    session.close()

    scores = pd.DataFrame({"industry_name": SW_INDUSTRIES})
    scores["macro_score"] = 0.0

    if df.empty:
        return scores

    df["stat_date"] = pd.to_datetime(df["stat_date"])
    df = df.sort_values(["indicator", "stat_date"])

    # 对每个宏观指标，计算近期变化方向，映射到行业
    for indicator, industries in MACRO_INDUSTRY_MAP.items():
        ind_data = df[df["indicator"] == indicator]
        if ind_data.empty or len(ind_data) < 3:
            continue

        # 最近一期值 / 3个月前值 → 趋势方向
        ind_data = ind_data.sort_values("stat_date")
        recent_vals = ind_data["value"].dropna().tail(3).values
        if len(recent_vals) < 2:
            continue

        # 趋势得分: 当前值 / 均值 - 1
        avg_3m = recent_vals.mean()
        if avg_3m == 0:
            continue
        current = recent_vals[-1]
        trend = (current / avg_3m - 1)  # 正的 = 扩张

        # PMI > 50 扩张利好周期; CPI 上行利好消费; Shibor 下行利好金融地产
        if indicator == "SHIBOR":
            trend = -trend  # 利率下行 = 利好

        # 将此指标的趋势得分分配给其映射的行业
        for industry in industries:
            if industry in SW_INDUSTRIES:
                scores.loc[scores["industry_name"] == industry, "macro_score"] += trend

    # 归一化
    scores["macro_score"] = compute_zscore(scores["macro_score"])

    return scores[["industry_name", "macro_score"]]
