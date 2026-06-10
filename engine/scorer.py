"""
多因子综合评分引擎
将 5 维度因子按配置权重合成综合评分
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from db.engine import get_session
from db.models import FactorScores, CompositeScores
from data.cleaner import compute_zscore, compute_percentile
from config import SW_INDUSTRIES, FACTOR_WEIGHTS


def run_scoring(eval_date: str = None):
    """
    运行全部因子计算并合成综合评分，结果写入数据库
    Args:
        eval_date: 评估日期 YYYY-MM-DD，默认昨天
    """
    if eval_date is None:
        eval_date = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    eval_dt = pd.to_datetime(eval_date)

    # 逐因子计算
    factor_dfs = {}

    # 资金面
    try:
        from factors.fund_flow import calc_fund_flow_factor
        factor_dfs["fund_flow"] = calc_fund_flow_factor(eval_date)
    except Exception as e:
        print(f"资金面因子计算失败: {e}")
        factor_dfs["fund_flow"] = pd.DataFrame({
            "industry_name": SW_INDUSTRIES, "fund_flow_score": 0.0
        })

    # 动量
    try:
        from factors.momentum import calc_momentum_factor
        factor_dfs["momentum"] = calc_momentum_factor(eval_date)
    except Exception as e:
        print(f"动量因子计算失败: {e}")
        factor_dfs["momentum"] = pd.DataFrame({
            "industry_name": SW_INDUSTRIES, "momentum_score": 0.0
        })

    # 宏观
    try:
        from factors.macro import calc_macro_factor
        factor_dfs["macro"] = calc_macro_factor(eval_date)
    except Exception:
        factor_dfs["macro"] = pd.DataFrame({
            "industry_name": SW_INDUSTRIES, "macro_score": 0.0
        })

    # 情绪
    try:
        from factors.sentiment import calc_sentiment_factor
        factor_dfs["sentiment"] = calc_sentiment_factor(eval_date)
    except Exception:
        factor_dfs["sentiment"] = pd.DataFrame({
            "industry_name": SW_INDUSTRIES, "sentiment_score": 0.0
        })

    # 估值
    try:
        from factors.valuation import calc_valuation_factor
        factor_dfs["valuation"] = calc_valuation_factor(eval_date)
    except Exception:
        factor_dfs["valuation"] = pd.DataFrame({
            "industry_name": SW_INDUSTRIES, "valuation_score": 0.0
        })

    # 合成
    result = pd.DataFrame({"industry_name": SW_INDUSTRIES})

    score_cols = ["fund_flow_score", "momentum_score", "macro_score",
                  "sentiment_score", "valuation_score"]

    for factor_name, fdf in factor_dfs.items():
        score_col = f"{factor_name}_score"
        if score_col in fdf.columns:
            result = result.merge(
                fdf[["industry_name", score_col]], on="industry_name", how="left"
            )
        else:
            result[score_col] = 0.0

    for c in score_cols:
        if c not in result.columns:
            result[c] = 0.0
        result[c] = result[c].fillna(0)

    # 加权合成
    result["total_score"] = (
        result["fund_flow_score"].fillna(0) * FACTOR_WEIGHTS["fund_flow"] +
        result["momentum_score"].fillna(0) * FACTOR_WEIGHTS["momentum"] +
        result["macro_score"].fillna(0) * FACTOR_WEIGHTS["macro"] +
        result["sentiment_score"].fillna(0) * FACTOR_WEIGHTS["sentiment"] +
        result["valuation_score"].fillna(0) * FACTOR_WEIGHTS["valuation"]
    )

    result["total_score"] = compute_zscore(result["total_score"])
    result = result.sort_values("total_score", ascending=False).reset_index(drop=True)
    result["rank"] = range(1, len(result) + 1)

    # 写入数据库 (先删除同日旧数据)
    session = get_session()
    session.query(CompositeScores).filter(
        CompositeScores.eval_date == eval_dt
    ).delete()
    for _, row in result.iterrows():
        session.add(CompositeScores(
            eval_date=eval_dt,
            industry_name=row["industry_name"],
            total_score=row.get("total_score", 0),
            rank=row.get("rank", 0),
            fund_flow_score=row.get("fund_flow_score", 0),
            momentum_score=row.get("momentum_score", 0),
            macro_score=row.get("macro_score", 0),
            sentiment_score=row.get("sentiment_score", 0),
            valuation_score=row.get("valuation_score", 0),
        ))
    session.commit()
    session.close()

    return result


def get_latest_scores() -> pd.DataFrame:
    """获取最新一期综合评分"""
    session = get_session()
    query = session.query(CompositeScores).order_by(
        CompositeScores.eval_date.desc()
    ).limit(100)
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    if df.empty:
        return pd.DataFrame()
    latest_date = df["eval_date"].max()
    return df[df["eval_date"] == latest_date].sort_values("rank")


def get_score_history(industry_name: str = None, n_months: int = 12) -> pd.DataFrame:
    """获取历史评分序列"""
    session = get_session()
    query = session.query(CompositeScores)
    if industry_name:
        query = query.filter(CompositeScores.industry_name == industry_name)
    query = query.order_by(CompositeScores.eval_date.desc()).limit(
        n_months * 31
    )
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    df["eval_date"] = pd.to_datetime(df["eval_date"])
    return df.sort_values(["industry_name", "eval_date"])
