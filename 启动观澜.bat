@echo off
chcp 65001 >nul
title 观澜 · 概念板块资金流
cd /d D:\cc\hyfx
start "" http://localhost:8501
C:\Users\user\AppData\Local\Programs\Python\Python313\python -m streamlit run dashboard/app.py --server.port 8501
pause
