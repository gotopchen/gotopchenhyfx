"""
数据获取层 — 基于 AkShare 免费数据源
申万行业指数 + 北向资金 + 宏观数据
"""

import time
import re
import pandas as pd
import akshare as ak
from datetime import datetime


def _retry(func, max_retries=3, delay=5, **kwargs):
    """带重试的函数封装"""
    for attempt in range(max_retries):
        try:
            return func(**kwargs)
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                raise e


# —————————————————————————— 申万行业指数 ——————————————————————————

# 缓存: SW行业代码→名称映射
_sw_industry_map = None


def fetch_sw_industry_map() -> dict:
    """获取申万一级行业 代码→名称 映射 (31个)"""
    global _sw_industry_map
    if _sw_industry_map is not None:
        return _sw_industry_map

    try:
        df = _retry(ak.sw_index_first_info)
        _sw_industry_map = {}
        for _, row in df.iterrows():
            code = str(row["行业代码"]).replace(".SI", "")
            name = row["行业名称"]
            _sw_industry_map[code] = name
        print(f"获取到 {len(_sw_industry_map)} 个申万一级行业")
    except Exception as e:
        print(f"获取申万行业列表失败: {e}")
        _sw_industry_map = {}

    return _sw_industry_map


def fetch_sw_industry_list() -> pd.DataFrame:
    """
    获取申万一级行业列表
    返回: DataFrame [industry_code, industry_name]
    """
    mapping = fetch_sw_industry_map()
    if not mapping:
        return pd.DataFrame()
    rows = [{"industry_code": k, "industry_name": v} for k, v in mapping.items()]
    return pd.DataFrame(rows)


def fetch_industry_index_daily(industry_code: str,
                               start_date: str = "20200101",
                               end_date: str = None) -> pd.DataFrame:
    """
    获取单个申万一级行业指数日线数据
    Args:
        industry_code: 申万行业代码，如 "801080" (电子)
        start_date: 过滤起始日期 YYYYMMDD
        end_date: 过滤截止日期 YYYYMMDD，默认今天
    Returns: DataFrame columns [trade_date, open, high, low, close, volume, amount]
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y%m%d")

    try:
        df = _retry(ak.index_hist_sw, symbol=industry_code, period="day")
        if df is None or df.empty:
            return pd.DataFrame()

        # 标准化列名: 日期, 收盘, 开盘, 最高, 最低, 成交量, 成交额
        col_map = {
            "日期": "trade_date", "开盘": "open", "最高": "high",
            "最低": "low", "收盘": "close", "成交量": "volume",
            "成交额": "amount",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

        df["industry_code"] = industry_code
        df["trade_date"] = pd.to_datetime(df["trade_date"])

        # 过滤日期范围
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        df = df[(df["trade_date"] >= start_dt) & (df["trade_date"] <= end_dt)]

        # 数值转换
        for c in ["open", "high", "low", "close", "volume", "amount"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        # 计算涨跌幅
        if "close" in df.columns:
            df = df.sort_values("trade_date")
            df["change_pct"] = df["close"].pct_change() * 100

        return df
    except Exception as e:
        print(f"获取行业代码 {industry_code} 指数数据失败: {e}")
        return pd.DataFrame()


# —————————————————————————— 行业资金流向 ——————————————————————————

def fetch_sector_fund_flow_rank() -> pd.DataFrame:
    """获取行业板块资金流向排名 (东方财富)"""
    try:
        df = _retry(ak.stock_sector_fund_flow_rank,
                    indicator="今日", sector_type="行业资金流")
        if df is not None and not df.empty:
            col_map = {
                "名称": "industry_name",
                "今日主力净流入": "main_net_inflow",
                "今日超大单净流入": "super_large_net_inflow",
                "今日大单净流入": "large_net_inflow",
                "今日中单净流入": "medium_net_inflow",
                "今日小单净流入": "small_net_inflow",
            }
            df = df.rename(columns={k: v for k, v in col_map.items()
                                     if k in df.columns})
            df["trade_date"] = datetime.now().strftime("%Y-%m-%d")
            for c in ["main_net_inflow", "super_large_net_inflow",
                       "large_net_inflow", "medium_net_inflow", "small_net_inflow"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            return df
    except Exception as e:
        print(f"获取行业资金流向失败: {e}")
    return pd.DataFrame()


# —————————————————————————— 概念板块 (同花顺) ——————————————————————————

def fetch_concept_list() -> pd.DataFrame:
    """获取同花顺概念板块列表"""
    try:
        df = _retry(ak.stock_board_concept_name_ths)
        if df is not None and not df.empty:
            col_map = {"name": "concept_name", "code": "concept_code"}
            df = df.rename(columns={k: v for k, v in col_map.items()
                                     if k in df.columns})
            return df
    except Exception as e:
        print(f"获取概念板块列表失败: {e}")
    return pd.DataFrame()


def fetch_concept_index_daily(concept_name: str,
                              start_date: str = "20200101",
                              end_date: str = None) -> pd.DataFrame:
    """
    获取单个概念板块指数日线 (同花顺)
    Args:
        concept_name: 概念名称，如 "人工智能"
        start_date: 起始日期 YYYYMMDD
        end_date: 截止日期 YYYYMMDD
    Returns: DataFrame columns [trade_date, open, high, low, close, volume, amount]
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y%m%d")

    try:
        df = _retry(ak.stock_board_concept_index_ths,
                    symbol=concept_name,
                    start_date=start_date,
                    end_date=end_date)
        if df is None or df.empty:
            return pd.DataFrame()

        col_map = {
            "日期": "trade_date", "开盘价": "open", "最高价": "high",
            "最低价": "low", "收盘价": "close", "成交量": "volume",
            "成交额": "amount",
        }
        df = df.rename(columns={k: v for k, v in col_map.items()
                                 if k in df.columns})
        df["concept_name"] = concept_name
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        for c in ["open", "high", "low", "close", "volume", "amount"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "close" in df.columns:
            df = df.sort_values("trade_date")
            df["change_pct"] = df["close"].pct_change() * 100
        return df
    except Exception as e:
        # 不逐条打印，避免刷屏
        pass
    return pd.DataFrame()


# —————————————————————————— 北向资金 ——————————————————————————

def fetch_north_flow_daily() -> pd.DataFrame:
    """
    获取北向资金每日流向 (东方财富)
    Returns: DataFrame [trade_date, net_inflow, buy_amount, sell_amount, balance]
    """
    try:
        df = _retry(ak.stock_hsgt_hist_em, symbol="北向资金")
        if df is not None and not df.empty:
            col_map = {
                "日期": "trade_date",
                "当日成交净买额": "net_inflow",
                "买入成交额": "buy_amount",
                "卖出成交额": "sell_amount",
                "历史累计净买额": "balance",
            }
            df = df.rename(columns={k: v for k, v in col_map.items()
                                     if k in df.columns})
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            for c in ["net_inflow", "buy_amount", "sell_amount", "balance"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            return df
    except Exception as e:
        print(f"获取北向资金失败: {e}")
    return pd.DataFrame()


# —————————————————————————— 宏观数据 ——————————————————————————

def _parse_cn_year_month(val: str) -> pd.Timestamp:
    """解析中文月份: '2008年01月份' → Timestamp"""
    match = re.search(r'(\d{4})年(\d{2})月', str(val))
    if match:
        return pd.Timestamp(f"{match.group(1)}-{match.group(2)}-01")
    return pd.NaT


def fetch_macro_pmi() -> pd.DataFrame:
    """获取制造业PMI月度数据"""
    try:
        df = _retry(ak.macro_china_pmi)
        col_map = {"月份": "stat_date", "制造业-指数": "value"}
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["stat_date"] = df["stat_date"].apply(_parse_cn_year_month)
        df["indicator"] = "PMI"
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df[["stat_date", "indicator", "value"]].dropna(subset=["stat_date", "value"])
    except Exception as e:
        print(f"获取PMI失败: {e}")
        return pd.DataFrame()


def fetch_macro_cpi() -> pd.DataFrame:
    """获取CPI月度数据"""
    try:
        df = _retry(ak.macro_china_cpi_monthly)
        col_map = {"日期": "stat_date", "今值": "value"}
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["stat_date"] = pd.to_datetime(df["stat_date"])
        df["indicator"] = "CPI"
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df[["stat_date", "indicator", "value"]].dropna(subset=["stat_date", "value"])
    except Exception as e:
        print(f"获取CPI失败: {e}")
        return pd.DataFrame()


def fetch_macro_m2() -> pd.DataFrame:
    """获取M2月度数据"""
    try:
        df = _retry(ak.macro_china_money_supply)
        col_map = {"月份": "stat_date", "货币和准货币(M2)-数量(亿元)": "value"}
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["stat_date"] = df["stat_date"].apply(_parse_cn_year_month)
        df["indicator"] = "M2"
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df[["stat_date", "indicator", "value"]].dropna(subset=["stat_date", "value"])
    except Exception as e:
        print(f"获取M2失败: {e}")
        return pd.DataFrame()


def fetch_all_macro() -> pd.DataFrame:
    """获取所有宏观指标，合并返回"""
    frames = []
    for fetcher in [fetch_macro_pmi, fetch_macro_cpi, fetch_macro_m2]:
        try:
            df = fetcher()
            if not df.empty:
                frames.append(df)
        except Exception:
            pass
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()
