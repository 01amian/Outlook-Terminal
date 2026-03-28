#!/bin/bash
# Launcher that completely ignores SIGINT and runs the backtest
trap '' INT TERM
cd /Users/ahmedmian/Desktop/outlookStocks
python3 run_bt_v4_quick.py
echo "LAUNCHER_DONE"
