"""
情绪因子
当前版本使用近期动量作为市场情绪代理（强者恒强效应）
后续可接入新闻API / 社交媒体数据做 NLP 情绪分析
"""

import pandas as pd
import numpy as np
from config import SW_INDUSTRIES
from data.cleaner import compute_zscore


def calc_sentiment_factor(eval_date: str = None) -> pd.DataFrame:
    """
    计算情绪因子
    使用动量代理：高动量行业通常伴随积极市场情绪
    返回: DataFrame [industry_name, sentiment_score]
    """
    try:
        from factors.momentum import calc_momentum_factor
        mom = calc_momentum_factor()
        if "momentum_score" in mom.columns:
            result = pd.DataFrame({"industry_name": SW_INDUSTRIES})
            result = result.merge(mom[["industry_name", "momentum_score"]],
                                  on="industry_name", how="left")
            result["sentiment_score"] = compute_zscore(
                result["momentum_score"].fillna(0)
            )
            return result[["industry_name", "sentiment_score"]]
    except Exception:
        pass

    return pd.DataFrame({"industry_name": SW_INDUSTRIES, "sentiment_score": 0.0})
