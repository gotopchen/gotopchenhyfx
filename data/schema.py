"""Pandas dtypes 和列名 schema 定义，用于数据清洗时校验对齐"""

import pandas as pd

# 行业指数日线标准列名
INDEX_COLS = {
    "trade_date":   "trade_date",
    "open":         "open",
    "high":         "high",
    "low":          "low",
    "close":        "close",
    "volume":       "volume",
    "amount":       "amount",
    "change_pct":   "change_pct",
}

INDEX_DTYPES = {
    "trade_date":   "datetime64[ns]",
    "open":         "float64",
    "high":         "float64",
    "low":          "float64",
    "close":        "float64",
    "volume":       "float64",
    "amount":       "float64",
    "change_pct":   "float64",
}

# 资金流向标准列名
FUND_FLOW_COLS = {
    "trade_date":            "trade_date",
    "main_net_inflow":       "main_net_inflow",
    "super_large_net_inflow": "super_large_net_inflow",
    "large_net_inflow":      "large_net_inflow",
    "medium_net_inflow":     "medium_net_inflow",
    "small_net_inflow":      "small_net_inflow",
    "total_amount":          "total_amount",
}

# 北向资金列名
NORTH_FLOW_COLS = {
    "trade_date":  "trade_date",
    "net_inflow":  "net_inflow",
    "buy_amount":  "buy_amount",
    "sell_amount": "sell_amount",
    "balance":     "balance",
}

# 融资融券列名
MARGIN_COLS = {
    "trade_date":     "trade_date",
    "margin_balance": "margin_balance",
    "short_balance":  "short_balance",
}

# 宏观指标列名
MACRO_COLS = {
    "stat_date":  "stat_date",
    "indicator":  "indicator",
    "value":      "value",
    "change_mom": "change_mom",
    "change_yoy": "change_yoy",
}
