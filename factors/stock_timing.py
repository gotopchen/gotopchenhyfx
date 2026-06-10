"""
好时机因子 (Timing) — 权重 20%
辅助性因子, 判断资金是否在积累、是否领涨板块

T1: 60日超额收益 — 个股 vs 概念指数 (50%)
T2: 资金认可度 — 近20日量价健康度 (50%)

硬门槛: 从60日高点回撤 > 15% → 排除
"""

import pandas as pd
import numpy as np
from data.cleaner import compute_zscore


def calc_timing_factor(stock_daily: pd.DataFrame,
                       concept_index: pd.DataFrame = None,
                       concept_map: pd.DataFrame = None) -> pd.DataFrame:
    """
    计算好时机因子

    Args:
        stock_daily: 个股日线 [stock_code, trade_date, close, volume]
        concept_index: 概念板块指数日线 [concept_name, trade_date, close]
        concept_map: [stock_code, concept_name]

    Returns:
        [stock_code, timing_score, excess_return_60d, volume_health, is_drawdown]
    """
    if stock_daily.empty:
        return pd.DataFrame()

    daily = stock_daily.sort_values(["stock_code", "trade_date"])
    stocks = daily["stock_code"].unique()
    scores = pd.DataFrame({"stock_code": list(stocks)})

    # 合并概念
    if concept_map is not None and not concept_map.empty:
        scores = scores.merge(concept_map, on="stock_code", how="left")
        scores["concept_name"] = scores["concept_name"].fillna("")

    # ———— T1: 60日超额收益 (50%) ————
    # 计算60日涨幅
    daily["close_60d_ago"] = daily.groupby("stock_code")["close"].shift(60)
    daily["ret_60d"] = (daily["close"] - daily["close_60d_ago"]) / daily["close_60d_ago"]

    stock_ret = daily.groupby("stock_code")["ret_60d"].last().reset_index()
    stock_ret.columns = ["stock_code", "stock_ret_60d"]

    # 概念指数60日涨幅
    if concept_index is not None and not concept_index.empty:
        ci = concept_index.sort_values(["concept_name", "trade_date"])
        ci["close_60d_ago"] = ci.groupby("concept_name")["close"].shift(60)
        ci["concept_ret_60d"] = (ci["close"] - ci["close_60d_ago"]) / ci["close_60d_ago"]
        concept_ret = ci.groupby("concept_name")["concept_ret_60d"].last().reset_index()

        # 合并到个股
        if "concept_name" in scores.columns:
            stock_ret = stock_ret.merge(scores[["stock_code", "concept_name"]],
                                       on="stock_code", how="left")
            stock_ret = stock_ret.merge(concept_ret, on="concept_name", how="left")
            stock_ret["excess_return_60d"] = (
                stock_ret["stock_ret_60d"].fillna(0) -
                stock_ret["concept_ret_60d"].fillna(0)
            )
        else:
            stock_ret["excess_return_60d"] = stock_ret["stock_ret_60d"].fillna(0)
    else:
        stock_ret["excess_return_60d"] = stock_ret["stock_ret_60d"].fillna(0)

    scores = scores.merge(stock_ret[["stock_code", "excess_return_60d"]],
                        on="stock_code", how="left")

    # ———— 硬门槛: 回撤 > 15% → 标记 ————
    def _max_drawdown_from_high(grp):
        if len(grp) < 5 or "close" not in grp.columns:
            return 0.0
        close = grp["close"].values
        high_60d = np.max(close[-min(60, len(close)):])
        current = close[-1]
        if high_60d > 0:
            return (current - high_60d) / high_60d
        return 0.0

    dd = daily.groupby("stock_code").apply(_max_drawdown_from_high).reset_index()
    dd.columns = ["stock_code", "drawdown"]
    scores = scores.merge(dd, on="stock_code", how="left")
    scores["is_drawdown"] = scores["drawdown"].fillna(0) < -0.35

    # ———— T2: 资金认可度 (50%) ————
    # 近20日: 涨放量 + 跌缩量 → 健康
    def _volume_health(grp):
        if len(grp) < 5:
            return 0.5
        grp = grp.tail(20)
        good = 0
        total = 0
        for i in range(1, len(grp)):
            if (grp["close"].iloc[i] > 0 and grp["close"].iloc[i-1] > 0 and
                grp["volume"].iloc[i] > 0 and grp["volume"].iloc[i-1] > 0):
                price_up = grp["close"].iloc[i] > grp["close"].iloc[i-1]
                vol_up = grp["volume"].iloc[i] > grp["volume"].iloc[i-1]
                if (price_up and vol_up) or (not price_up and not vol_up):
                    good += 1
                total += 1
        return good / max(1, total)

    vh = daily.groupby("stock_code").apply(_volume_health).reset_index()
    vh.columns = ["stock_code", "volume_health"]
    scores = scores.merge(vh, on="stock_code", how="left")

    # ———— 合成 ————
    for c in ["excess_return_60d", "volume_health"]:
        scores[c] = scores[c].fillna(0)

    scores["timing_raw"] = (
        compute_zscore(scores["excess_return_60d"]) * 0.50 +
        compute_zscore(scores["volume_health"]) * 0.50
    )
    scores["timing_score"] = compute_zscore(scores["timing_raw"])

    return scores[["stock_code", "timing_score",
                   "excess_return_60d", "volume_health", "is_drawdown"]]
