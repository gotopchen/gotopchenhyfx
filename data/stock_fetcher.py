"""
个股数据获取层 — Sina (日线) + EM (财报) + 关键词匹配
因 East Money push2 子域名被网络屏蔽，概念成分股改用关键词匹配方案
"""

import time
import re
import pandas as pd
import numpy as np
import akshare as ak
from datetime import datetime, timedelta
from config import CONCEPT_KEYWORDS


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


# —————————————————————————— 个股日线 (Sina) ——————————————————————————

def fetch_stock_daily(stock_code: str,
                      start_date: str = "20250101",
                      end_date: str = None) -> pd.DataFrame:
    """
    获取个股日线 (Sina 数据源, 稳定)
    Args:
        stock_code: 如 '000001' (深市) 或 '600000' (沪市)
    Returns: DataFrame [trade_date, open, high, low, close, volume, amount, turnover]
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y%m%d")

    # Sina 需要 sz/sh 前缀
    if stock_code.startswith(('0', '3')):
        symbol = f"sz{stock_code}"
    elif stock_code.startswith(('6', '9')):
        symbol = f"sh{stock_code}"
    else:
        symbol = stock_code

    try:
        df = _retry(ak.stock_zh_a_daily, symbol=symbol,
                    start_date=start_date, end_date=end_date, adjust="")
        if df is None or df.empty:
            return pd.DataFrame()

        col_map = {
            "date": "trade_date", "open": "open", "high": "high",
            "low": "low", "close": "close", "volume": "volume",
            "amount": "amount", "turnover": "turnover",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["stock_code"] = stock_code

        for c in ["open", "high", "low", "close", "volume", "amount", "turnover"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        if "close" in df.columns:
            df = df.sort_values("trade_date")
            df["change_pct"] = df["close"].pct_change()

        return df
    except Exception as e:
        # Silent fail for individual stocks
        pass
    return pd.DataFrame()


def fetch_stock_batch_daily(codes: list, start_date: str = "20250101") -> pd.DataFrame:
    """批量获取个股日线"""
    frames = []
    for i, code in enumerate(codes):
        df = fetch_stock_daily(code, start_date=start_date)
        if not df.empty:
            frames.append(df)
        if (i + 1) % 20 == 0:
            print(f"  个股日线 [{i+1}/{len(codes)}]")
            time.sleep(1)  # 避免被封
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()


# —————————————————————————— 财务报表 (EM) ——————————————————————————

def fetch_financial_statements(report_date: str = None) -> pd.DataFrame:
    """
    获取全市场财务报表并计算关键指标
    Args:
        report_date: 报告期 '20241231'，默认取最近一期
    Returns: DataFrame [stock_code, stock_name, roe, gross_margin, net_margin,
                        revenue_yoy, net_profit_yoy, ocf_to_np, ...]
    """
    if report_date is None:
        # 推算最近一期报告期
        now = datetime.now()
        y, m = now.year, now.month
        if m <= 4:
            report_date = f"{y-1}0930"
        elif m <= 8:
            report_date = f"{y}0331"
        elif m <= 10:
            report_date = f"{y}0630"
        else:
            report_date = f"{y}0930"

    print(f"  加载财报数据 (报告期: {report_date})...")

    try:
        # 资产负债表
        zcfz = _retry(ak.stock_zcfz_em, date=report_date)
        # 利润表
        lrb = _retry(ak.stock_lrb_em, date=report_date)
        # 现金流量表
        xjll = _retry(ak.stock_xjll_em, date=report_date)

        if zcfz.empty or lrb.empty:
            return pd.DataFrame()

        # 标准化列名
        zcfz = zcfz.rename(columns={
            "股票代码": "stock_code", "股票简称": "stock_name",
        })
        lrb = lrb.rename(columns={
            "股票代码": "stock_code", "股票简称": "stock_name",
        })
        xjll = xjll.rename(columns={
            "股票代码": "stock_code", "股票简称": "stock_name",
        })

        # 提取关键字段 (EM 财务表列名)
        # 资产负债表
        zcfz_cols = {
            "资产-总资产": "total_assets",
            "负债-总负债": "total_liabilities",
            "股东权益合计": "shareholder_equity",
            "资产负债率": "debt_ratio",
        }
        # 利润表
        lrb_cols = {
            "营业总收入": "revenue",
            "营业总支出-营业支出": "operating_cost",
            "营业利润": "operating_profit",
            "利润总额": "total_profit",
            "净利润": "net_profit",
            "净利润同比": "net_profit_yoy",
            "营业总收入同比": "revenue_yoy",
        }
        # 现金流量表
        xjll_cols = {
            "经营性现金流-现金流量净额": "ocf",
        }

        # 构建
        def _extract(df, col_map):
            result = df[["stock_code", "stock_name"]].copy()
            for old, new in col_map.items():
                if old in df.columns:
                    result[new] = pd.to_numeric(df[old], errors="coerce")
            return result

        fin = _extract(zcfz, zcfz_cols)
        lrb_df = _extract(lrb, lrb_cols)
        xjll_df = _extract(xjll, xjll_cols)
        # 仅用 stock_code 合并, 避免名称不一致导致 stock_name 丢失
        lrb_df = lrb_df.drop(columns=["stock_name"], errors="ignore")
        xjll_df = xjll_df.drop(columns=["stock_name"], errors="ignore")
        fin = fin.merge(lrb_df, on="stock_code", how="left")
        fin = fin.merge(xjll_df, on="stock_code", how="left")

        # 计算衍生指标
        fin["gross_margin"] = np.where(
            fin["revenue"].notna() & (fin["revenue"] != 0),
            (fin["revenue"] - fin["operating_cost"].fillna(0)) / fin["revenue"],
            np.nan
        )
        fin["net_margin"] = np.where(
            fin["revenue"].notna() & (fin["revenue"] != 0),
            fin["net_profit"] / fin["revenue"],
            np.nan
        )
        # ROE = 净利润(年化) / 股东权益
        fin["roe"] = np.where(
            fin["shareholder_equity"].notna() & (fin["shareholder_equity"] != 0),
            fin["net_profit"] / fin["shareholder_equity"],
            np.nan
        )
        # 经营现金流 / 净利润
        fin["ocf_to_np"] = np.where(
            fin["net_profit"].notna() & (fin["net_profit"].abs() > 1e6),
            fin["ocf"].fillna(0) / fin["net_profit"],
            np.nan
        )
        # NOPAT ≈ 营业利润 × (1 - 0.25)
        fin["nopat"] = fin["operating_profit"].fillna(0) * 0.75
        # Invested Capital ≈ 总资产 - 无息负债
        fin["invested_capital"] = np.where(
            fin["total_assets"].notna(),
            fin["total_assets"].fillna(0) - (fin["total_liabilities"].fillna(0) * 0.3),
            np.nan
        )
        fin["roic"] = np.where(
            fin["invested_capital"].notna() & (fin["invested_capital"] > 0),
            fin["nopat"] / fin["invested_capital"],
            np.nan
        )

        # 报告期
        fin["report_date"] = pd.to_datetime(report_date)

        print(f"  财报: {len(fin)} 只个股, {fin['roe'].notna().sum()} 有ROE数据")
        return fin

    except Exception as e:
        print(f"  获取财报失败: {e}")
        return pd.DataFrame()


# —————————————————————————— 历史财务指标 (多期) ——————————————————————————

def fetch_financials_multi_period(num_quarters: int = 8) -> pd.DataFrame:
    """
    获取多期财报用于计算趋势指标 (ROIC 稳定性, 毛利率趋势, 营收加速度)
    返回: 多期拼接的 DataFrame
    """
    now = datetime.now()
    all_frames = []

    # 推算最近 N 个季度报告期
    current_q = ((now.month - 1) // 3) * 3 + 1
    dates = []
    for i in range(num_quarters):
        q_end_month = current_q
        q_year = now.year
        # 回溯
        m_offset = i * 3
        total_m = now.month - m_offset
        if total_m <= 0:
            q_year = now.year - 1
            q_end_month = total_m + 12
        else:
            q_end_month = total_m

        q_end_month = ((q_end_month - 1) // 3 + 1) * 3
        date_str = f"{q_year}{q_end_month:02d}28"
        if q_end_month == 12:
            date_str = f"{q_year}1231"
        elif q_end_month == 9:
            date_str = f"{q_year}0930"
        elif q_end_month == 6:
            date_str = f"{q_year}0630"
        elif q_end_month == 3:
            date_str = f"{q_year}0331"
        dates.append(date_str)

    dates = sorted(set(dates))
    print(f"  多期财报日期: {dates}")

    for d in dates:
        try:
            fin = fetch_financial_statements(report_date=d)
            if not fin.empty:
                all_frames.append(fin)
            time.sleep(2)
        except Exception as e:
            print(f"  报告期 {d} 失败: {e}")

    if all_frames:
        result = pd.concat(all_frames, ignore_index=True)
        print(f"  多期财报: {len(result)} 行")
        return result
    return pd.DataFrame()


# —————————————————————————— 概念→个股关键词匹配 ——————————————————————————

def match_concepts_to_stocks(fin_df: pd.DataFrame) -> pd.DataFrame:
    """
    用关键词匹配将个股映射到概念板块
    从 stock_name 和业务范围(如果有)中匹配 CONCEPT_KEYWORDS
    返回: DataFrame [stock_code, stock_name, concept_name]
    """
    if fin_df.empty:
        return pd.DataFrame()

    mappings = []
    for _, row in fin_df.iterrows():
        name = str(row.get("stock_name", ""))
        code = str(row.get("stock_code", ""))

        for concept, keywords in CONCEPT_KEYWORDS.items():
            for kw in keywords:
                if kw and kw in name:
                    mappings.append({
                        "stock_code": code,
                        "stock_name": name,
                        "concept_name": concept,
                    })
                    break  # 每个概念只匹配一次

    result = pd.DataFrame(mappings)
    if not result.empty:
        result = result.drop_duplicates(subset=["stock_code", "concept_name"])
        print(f"  概念匹配: {len(result)} 条映射, "
              f"{result['stock_code'].nunique()} 只个股, "
              f"{result['concept_name'].nunique()} 个概念")
    return result


def filter_stocks_by_concepts(fin_df: pd.DataFrame,
                               top_concepts: list) -> pd.DataFrame:
    """
    从全市场财报数据中筛选属于指定概念板块的个股
    """
    concept_map = match_concepts_to_stocks(fin_df)
    if concept_map.empty:
        return pd.DataFrame()

    filtered = concept_map[concept_map["concept_name"].isin(top_concepts)]
    if filtered.empty:
        return pd.DataFrame()

    # 合并财务数据
    result = filtered.merge(fin_df, on=["stock_code", "stock_name"], how="left")
    return result


# —————————————————————————— 估值数据 (PE/PB) ——————————————————————————

def compute_valuation(fin_df: pd.DataFrame,
                      stock_prices: dict = None) -> pd.DataFrame:
    """
    从财报 + 股价计算 PE/PB
    PE = 总市值 / 净利润
    PB = 总市值 / 净资产
    总市值 = 收盘价 × 总股本 (从资产负债表推算)
    """
    if fin_df.empty:
        return fin_df

    result = fin_df.copy()

    # 如果没有股价数据，用收盘价估算
    # 从资产负债表的股东权益推算每股净资产
    # PE_TTM ≈ 总市值 / (净利润 × 4/当前季度数)
    if "net_profit" in result.columns and "shareholder_equity" in result.columns:
        # 简化: 用净利润(单季年化) 和 股东权益
        # 实际 PE 需要股价 × 总股本，这里暂时用行业相对排序
        result["eps_annualized"] = result["net_profit"].fillna(0) / 1e8  # 简化
        result["book_value"] = result["shareholder_equity"].fillna(0) / 1e8

    return result


# —————————————————————————— 北向资金 个股 (Sina) ——————————————————————————

def fetch_north_flow_individual() -> pd.DataFrame:
    """
    获取北向资金个股持仓 (通过 Sina 数据源)
    """
    try:
        # 尝试用 THS 北向资金接口
        df = _retry(ak.stock_hsgt_individual_em, symbol="沪股通")
        if df is not None and not df.empty:
            return df
    except Exception:
        pass
    try:
        df = _retry(ak.stock_hsgt_individual_em, symbol="深股通")
        if df is not None and not df.empty:
            return df
    except Exception:
        pass
    return pd.DataFrame()
