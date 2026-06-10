"""
好价格因子 (Value) — 权重 35%
概念内截面定价: 不判断绝对贵贱, 只看相对排名

V1: 优质溢价率 — PE分位 - ROIC分位 (40%)  ⭐ 核心
V2: 预期差 — 利润增速分位 - 60日涨幅分位 (35%)
V3: PEG 概念内分位 (25%)
"""

import pandas as pd
import numpy as np
from data.cleaner import compute_zscore


def calc_value_factor(financials: pd.DataFrame,
                     stock_daily: pd.DataFrame,
                     concept_map: pd.DataFrame = None) -> pd.DataFrame:
    """
    计算好价格因子（概念内截面排名）

    Args:
        financials: 财报 [stock_code, net_profit, revenue_yoy, net_profit_yoy,
                            shareholder_equity, roic, gross_margin]
        stock_daily: 日线 [stock_code, trade_date, close, outstanding_share]
        concept_map: [stock_code, concept_name]

    Returns:
        [stock_code, value_score, quality_premium, expectation_gap, peg_pct]
    """
    if financials.empty or stock_daily.empty:
        return pd.DataFrame()

    # 合并概念
    df = financials.copy()
    if concept_map is not None and not concept_map.empty:
        df = df.merge(concept_map, on="stock_code", how="left")
    if "concept_name" not in df.columns:
        df["concept_name"] = "全市场"

    # 取最新一期财报 + 最新收盘价
    if "report_date" in df.columns:
        fin = df.sort_values("report_date").groupby("stock_code").last().reset_index()
    else:
        fin = df.copy()

    price = stock_daily.sort_values("trade_date").groupby("stock_code").last().reset_index()
    data = fin.merge(price[["stock_code", "close"]], on="stock_code", how="inner")

    if data.empty:
        return pd.DataFrame()

    # 总市值
    if "outstanding_share" in price.columns:
        shares = price[["stock_code", "outstanding_share"]].drop_duplicates("stock_code")
        data = data.merge(shares, on="stock_code", how="left")
        data["market_cap"] = data["close"] * data["outstanding_share"]
    else:
        data["market_cap"] = np.nan

    # PE (年化)，只保留合理的
    data["net_profit_annual"] = data["net_profit"].fillna(0) * 4
    data["pe"] = np.where(
        (data["net_profit_annual"] > 5e7) & (data["market_cap"].notna()),
        data["market_cap"] / data["net_profit_annual"],
        np.nan
    )
    data["pe"] = data["pe"].clip(0, 300)

    # ROIC
    if "roic" not in data.columns:
        if "nopat" in data.columns and "invested_capital" in data.columns:
            data["roic"] = np.where(
                data["invested_capital"].abs() > 0,
                data["nopat"] / data["invested_capital"].abs(),
                np.nan
            )
        else:
            data["roic"] = data["roe"].fillna(0)  # fallback

    # 截面排名函数
    def _within_group_pct(grp, col, ascending=True):
        """概念内百分位排名, 处理 NaN"""
        valid = grp[col].notna()
        result = pd.Series(0.5, index=grp.index)
        if valid.sum() >= 3:
            result[valid] = grp.loc[valid, col].rank(pct=True, ascending=ascending)
        return result

    # ———— V1: 优质溢价率 (40%) ⭐ ————
    # = PE 分位 - ROIC 分位 (概念内)
    # PE 越低越好(分位低), ROIC 越高越好(分位高)
    # 差异小 → 贵得合理; 差异大(PE高位+ROIC低位) → 贵得不合理
    data["pe_pct"] = data.groupby("concept_name", group_keys=False).apply(
        lambda g: _within_group_pct(g, "pe", ascending=True)
    ).reset_index(level=0, drop=True)

    data["roic_pct"] = data.groupby("concept_name", group_keys=False).apply(
        lambda g: _within_group_pct(g, "roic", ascending=False)
    ).reset_index(level=0, drop=True)

    # 优质溢价 = ROIC分位 - PE分位 (正 → ROIC高但PE低 → 机会)
    data["quality_premium"] = data["roic_pct"] - data["pe_pct"]

    # ———— V2: 预期差 (35%) ————
    # 利润增速分位 - 60日价格涨幅分位
    # 利润增速远高于价格涨幅 → 市场还没定价
    if "net_profit_yoy" in data.columns:
        data["profit_growth_pct"] = data.groupby("concept_name", group_keys=False).apply(
            lambda g: _within_group_pct(g, "net_profit_yoy", ascending=False)
        ).reset_index(level=0, drop=True)
    else:
        data["profit_growth_pct"] = 0.5

    # 60 日涨幅
    daily = stock_daily.sort_values(["stock_code", "trade_date"])
    daily["close_60d_ago"] = daily.groupby("stock_code")["close"].shift(60)
    daily["ret_60d"] = (daily["close"] - daily["close_60d_ago"]) / daily["close_60d_ago"]
    ret_60 = daily.groupby("stock_code")["ret_60d"].last().reset_index()
    ret_60.columns = ["stock_code", "ret_60d"]

    data = data.merge(ret_60, on="stock_code", how="left")
    data["ret_60d"] = data["ret_60d"].fillna(0)
    data["ret_60d_pct"] = data.groupby("concept_name", group_keys=False).apply(
        lambda g: _within_group_pct(g, "ret_60d", ascending=False)
    ).reset_index(level=0, drop=True)

    # 预期差 = 利润增速分位 - 价格涨幅分位
    data["expectation_gap"] = data["profit_growth_pct"] - data["ret_60d_pct"]

    # ———— V3: PEG 概念内分位 (25%) ————
    # PEG = PE / (revenue_yoy * 100), 合理的 PEG 因概念而异
    data["peg"] = np.where(
        (data["pe"].notna()) & (data["pe"] > 0) & (data["revenue_yoy"].fillna(0) > 0.02),
        data["pe"] / (data["revenue_yoy"].fillna(0) * 100),
        np.nan
    )
    data["peg"] = data["peg"].clip(0, 10)
    data["peg_pct"] = data.groupby("concept_name", group_keys=False).apply(
        lambda g: _within_group_pct(g, "peg", ascending=True)
    ).reset_index(level=0, drop=True)

    # ———— 合成 ————
    scores = data[["stock_code"]].copy()
    for c in ["quality_premium", "expectation_gap", "peg_pct"]:
        scores[c] = data[c].fillna(0)

    scores["value_raw"] = (
        compute_zscore(scores["quality_premium"]) * 0.40 +
        compute_zscore(scores["expectation_gap"]) * 0.35 +
        compute_zscore(scores["peg_pct"]) * 0.25
    )
    scores["value_score"] = compute_zscore(scores["value_raw"])

    return scores[["stock_code", "value_score",
                   "quality_premium", "expectation_gap", "peg_pct"]]
