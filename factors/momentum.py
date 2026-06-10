"""
动量/行业轮动因子
- 多周期超额收益 (4/12/26周相对沪深300)
- 行业轮动RS图位置评分
- 相对强弱趋势（均线排列）
"""

import pandas as pd
import numpy as np
from db.engine import get_session
from db.models import IndustryIndexDaily
from data.cleaner import compute_zscore, resample_to_weekly
from config import SW_INDUSTRIES, MOMENTUM_WINDOWS


def calc_momentum_factor(eval_date: str = None) -> pd.DataFrame:
    """
    计算动量综合因子
    返回: DataFrame [industry_name, momentum_score]
    """
    session = get_session()
    query = session.query(IndustryIndexDaily).filter(
        IndustryIndexDaily.industry_name.in_(SW_INDUSTRIES)
    )
    df = pd.read_sql(query.statement, session.bind)
    session.close()

    if df.empty:
        return pd.DataFrame({"industry_name": SW_INDUSTRIES, "momentum_score": 0.0})

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["industry_name", "trade_date"])

    scores = pd.DataFrame({"industry_name": SW_INDUSTRIES})

    # ———— 1. 多周期超额收益 ————
    weekly = resample_to_weekly(df)
    if "close" not in weekly.columns:
        scores["momentum_score"] = 0
        return scores

    # 计算每周收益率
    weekly["ret"] = weekly.groupby("industry_name")["close"].pct_change()

    latest = weekly["trade_date"].max()

    for w in MOMENTUM_WINDOWS:
        cutoff = latest - pd.Timedelta(weeks=w)
        period = weekly[weekly["trade_date"] >= cutoff]
        cum_ret = period.groupby("industry_name")["ret"].apply(
            lambda x: (1 + x).prod() - 1 if len(x) > 0 else 0
        ).reset_index()
        cum_ret.columns = ["industry_name", f"ret_{w}w"]
        scores = scores.merge(cum_ret, on="industry_name", how="left")

    # 超额收益 Z-score
    for w in MOMENTUM_WINDOWS:
        col = f"ret_{w}w"
        if col in scores.columns:
            scores[f"{col}_z"] = compute_zscore(scores[col].fillna(0))
        else:
            scores[f"{col}_z"] = 0

    # 多周期加权
    scores["momentum_ret"] = (
        scores["ret_4w_z"].fillna(0) * 0.25 +
        scores["ret_12w_z"].fillna(0) * 0.35 +
        scores["ret_26w_z"].fillna(0) * 0.40
    )

    # ———— 2. RS图位置评分 ————
    # 近12周 vs 近4周的超额收益 (寻找右上角和新进入右上角的行业)
    if "ret_12w" in scores.columns and "ret_4w" in scores.columns:
        # 右上角 = 长期动量强 + 短期动量强
        scores["rs_pos_x"] = compute_zscore(scores["ret_12w"].fillna(0))  # 长期
        scores["rs_pos_y"] = compute_zscore(scores["ret_4w"].fillna(0))   # 短期
        # RS 评分 = 距离右上角的距离 (x+y 最大)
        scores["rs_score"] = scores["rs_pos_x"] + scores["rs_pos_y"]
        scores["rs_score_z"] = compute_zscore(scores["rs_score"].fillna(0))
    else:
        scores["rs_score_z"] = 0

    # ———— 3. 趋势强度 (均线排列) ————
    if "close" in df.columns:
        for name, grp in df.groupby("industry_name"):
            if len(grp) < 26:
                continue
            grp = grp.sort_values("trade_date")
            # 计算均线
            ma_5 = grp["close"].rolling(5).mean().iloc[-1]
            ma_10 = grp["close"].rolling(10).mean().iloc[-1]
            ma_20 = grp["close"].rolling(20).mean().iloc[-1]
            # 多头排列得分
            alignment = 0
            if ma_5 > ma_10:
                alignment += 1
            if ma_10 > ma_20:
                alignment += 1
            if ma_5 > ma_20:
                alignment += 1
            scores.loc[scores["industry_name"] == name, "ma_score"] = alignment / 3
    else:
        scores["ma_score"] = 0

    scores["ma_score"] = scores["ma_score"].fillna(0.5)
    scores["ma_score_z"] = compute_zscore(scores["ma_score"])

    # ———— 综合动量因子 ————
    scores["momentum_score"] = (
        scores["momentum_ret"].fillna(0) * 0.40 +
        scores["rs_score_z"].fillna(0) * 0.35 +
        scores["ma_score_z"].fillna(0) * 0.25
    )
    scores["momentum_score"] = compute_zscore(scores["momentum_score"])

    return scores[["industry_name", "momentum_score"]].fillna(0)
