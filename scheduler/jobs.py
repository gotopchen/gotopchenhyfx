"""
定时任务 — 数据更新和评分计算
可用 crontab / Windows Task Scheduler 或手动执行
"""

import time
import schedule
from datetime import datetime


def job_fetch_data():
    """每日拉取数据 (收盘后)"""
    from main import cmd_fetch
    print(f"[{datetime.now()}] 开始拉取数据...")
    try:
        cmd_fetch(None)
        print(f"[{datetime.now()}] 数据拉取完成")
    except Exception as e:
        print(f"[{datetime.now()}] 数据拉取失败: {e}")


def job_run_scoring():
    """每周生成评分"""
    from main import cmd_score
    print(f"[{datetime.now()}] 开始计算评分...")
    try:
        cmd_score(None)
        print(f"[{datetime.now()}] 评分计算完成")
    except Exception as e:
        print(f"[{datetime.now()}] 评分计算失败: {e}")


def job_run_backtest():
    """每月运行回测"""
    from main import cmd_backtest
    print(f"[{datetime.now()}] 开始回测...")
    try:
        cmd_backtest(None)
        print(f"[{datetime.now()}] 回测完成")
    except Exception as e:
        print(f"[{datetime.now()}] 回测失败: {e}")


def start_scheduler():
    """启动调度器 (阻塞运行)"""
    # 每个交易日 18:00 拉取数据
    schedule.every().monday.at("18:00").do(job_fetch_data)
    schedule.every().tuesday.at("18:00").do(job_fetch_data)
    schedule.every().wednesday.at("18:00").do(job_fetch_data)
    schedule.every().thursday.at("18:00").do(job_fetch_data)
    schedule.every().friday.at("18:00").do(job_fetch_data)

    # 每周六运行评分
    schedule.every().saturday.at("10:00").do(job_run_scoring)

    # 每月1号回测
    schedule.every().day.at("09:00").do(
        lambda: job_run_backtest() if datetime.now().day == 1 else None
    )

    print("调度器已启动。交易日18:00拉取数据，每周六评分，每月1号回测。")
    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="只运行一次全部任务")
    args = parser.parse_args()

    if args.once:
        job_fetch_data()
        job_run_scoring()
        job_run_backtest()
    else:
        start_scheduler()
