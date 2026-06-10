"""
数据清洗 — 缺失值处理、去重、格式标准化、日频→周/月频聚合
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def clean_index_data(df: pd.DataFrame) -> pd.DataFrame:
    """清洗行业指数日线数据"""
    if df.empty:
        return df

    keep_cols = ["trade_date", "industry_code", "industry_name",
                 "open", "high", "low", "close", "volume", "amount", "change_pct"]
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    # 确定行业标识列
    id_col = "industry_code" if "industry_code" in df.columns else "industry_name"
    if id_col not in df.columns:
        # 都没有则按单行业处理
        df = df.drop_duplicates(subset=["trade_date"])
        df = df.sort_values("trade_date").reset_index(drop=True)
        return df

    df = df.drop_duplicates(subset=["trade_date", id_col])
    df = df.sort_values([id_col, "trade_date"]).reset_index(drop=True)

    # 前向填充缺失值
    for c in ["open", "high", "low", "close"]:
        if c in df.columns:
            df[c] = df.groupby(id_col)[c].ffill()

    return df


def clean_fund_flow(df: pd.DataFrame) -> pd.DataFrame:
    """清洗资金流向数据"""
    if df.empty:
        return df

    flow_cols = ["main_net_inflow", "super_large_net_inflow", "large_net_inflow",
                 "medium_net_inflow", "small_net_inflow"]
    for c in flow_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0)

    if "trade_date" in df.columns:
        df["trade_date"] = pd.to_datetime(df["trade_date"])

    return df


def resample_to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """
    日频 → 周频聚合
    价格取最后一日，资金/成交额取累计
    """
    if df.empty or "trade_date" not in df.columns:
        return df

    df = df.copy()
    df["week"] = df["trade_date"].dt.to_period("W")

    agg_rules = {
        "open": "first", "high": "max", "low": "min", "close": "last",
        "volume": "sum", "amount": "sum", "change_pct": "last",
    }
    flow_cols = ["main_net_inflow", "super_large_net_inflow", "large_net_inflow",
                 "medium_net_inflow", "small_net_inflow"]
    for c in flow_cols:
        if c in df.columns:
            agg_rules[c] = "sum"

    available = {k: v for k, v in agg_rules.items() if k in df.columns}
    id_col = _identify_column(df)
    group_cols = ["week", id_col] if id_col else ["week"]
    # 保留 industry_name 映射 (取 first)
    if id_col == "industry_code" and "industry_name" in df.columns:
        group_cols.append("industry_name")

    result = df.groupby(group_cols, as_index=False).agg(available)
    result["trade_date"] = result["week"].apply(
        lambda x: x.end_time.date() if hasattr(x, 'end_time') else x
    )
    result = result.drop(columns=["week"])
    return result


def _identify_column(df: pd.DataFrame) -> str:
    """确定行业标识列"""
    for c in ["industry_code", "industry_name"]:
        if c in df.columns:
            return c
    return ""


def resample_to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """
    日频 → 月频聚合
    价格取最后一日，资金/成交额取累计
    """
    if df.empty or "trade_date" not in df.columns:
        return df

    df = df.copy()
    df["month"] = df["trade_date"].dt.to_period("M")

    agg_rules = {
        "open": "first", "high": "max", "low": "min", "close": "last",
        "volume": "sum", "amount": "sum", "change_pct": "last",
    }
    flow_cols = ["main_net_inflow", "super_large_net_inflow", "large_net_inflow",
                 "medium_net_inflow", "small_net_inflow"]
    for c in flow_cols:
        if c in df.columns:
            agg_rules[c] = "sum"

    available = {k: v for k, v in agg_rules.items() if k in df.columns}
    id_col = _identify_column(df)
    group_cols = ["month", id_col] if id_col else ["month"]
    if id_col == "industry_code" and "industry_name" in df.columns:
        group_cols.append("industry_name")

    result = df.groupby(group_cols, as_index=False).agg(available)
    result["trade_date"] = result["month"].apply(
        lambda x: x.end_time.date() if hasattr(x, 'end_time') else x
    )
    result = result.drop(columns=["month"])
    return result


def compute_zscore(series: pd.Series) -> pd.Series:
    """截面 Z-score 标准化"""
    mean = series.mean()
    std = series.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=series.index)
    return (series - mean) / std


def compute_percentile(series: pd.Series) -> pd.Series:
    """截面百分位排名 (0~1, 越高越好)"""
    return series.rank(pct=True)


def align_industries(df: pd.DataFrame, target_list: list,
                     col: str = "industry_name") -> pd.DataFrame:
    """过滤并对齐到目标行业列表"""
    return df[df[col].isin(target_list)].copy()
