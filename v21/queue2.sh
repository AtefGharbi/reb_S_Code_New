#!/bin/bash
cd "$(dirname "$0")"
python3 calib21.py > results/log_calib.txt 2>&1
echo "calib2 finished $(date)" >> results/queue_log.txt
python3 exp21.py P > results/log_P.txt 2>&1
echo "P finished $(date)" >> results/queue_log.txt
python3 exp21.py D > results/log_D.txt 2>&1
echo "D finished $(date)" >> results/queue_log.txt
python3 exp21.py S > results/log_S.txt 2>&1
echo "S finished $(date)" >> results/queue_log.txt
python3 detbench21.py > results/log_ood.txt 2>&1
echo "ALL finished $(date)" >> results/queue_log.txt
