#!/bin/bash
# Watches Task_5a progress — estimates completion based on step timing
CHAR_PKL="Models/char_svm.pkl"
COMB_PKL="Models/combined_svm.pkl"

# Step B finished when char_svm.pkl was saved — use that as step C start
if [ -f "$CHAR_PKL" ]; then
  STEP_C_START=$(stat -f "%m" "$CHAR_PKL" 2>/dev/null || stat -c "%Y" "$CHAR_PKL")
fi

PREV_CPU=0
PREV_TIME=$(date +%s)

while true; do
  clear
  NOW=$(date +%s)
  echo "=== $(date) ==="

  # Process info
  INFO=$(ps aux | grep Task_5a | grep -v grep)
  if [ -z "$INFO" ]; then
    echo "Process not running."
    break
  fi

  CPU=$(echo "$INFO" | awk '{print $3}')
  MEM=$(echo "$INFO" | awk '{print $4}')
  CPUTIME=$(echo "$INFO" | awk '{print $10}')

  echo "  CPU: ${CPU}%   MEM: ${MEM}%   Total CPU time: ${CPUTIME}"

  # Time in step C
  if [ -n "$STEP_C_START" ]; then
    ELAPSED_C=$(( NOW - STEP_C_START ))
    MINS_C=$(( ELAPSED_C / 60 ))
    SECS_C=$(( ELAPSED_C % 60 ))
    echo "  Step C running: ${MINS_C}m ${SECS_C}s"

    # Heuristic: step B (100k features) took ~55 min, step C (150k) ≈ 55*1.5 = ~82 min
    EST_TOTAL=82
    PCT=$(( MINS_C * 100 / EST_TOTAL ))
    if [ $PCT -gt 99 ]; then PCT=99; fi
    BAR_FILLED=$(( PCT / 5 ))
    BAR_EMPTY=$(( 20 - BAR_FILLED ))
    BAR=$(printf '%0.s█' $(seq 1 $BAR_FILLED))$(printf '%0.s░' $(seq 1 $BAR_EMPTY))
    REMAIN=$(( EST_TOTAL - MINS_C ))
    echo "  Progress: [${BAR}] ~${PCT}%  (est. ~${REMAIN} min remaining)"
  fi

  # Done check
  if [ -f "$COMB_PKL" ]; then
    echo ""
    echo "  ✓  combined_svm.pkl SAVED — Task 5a DONE!"
    echo "  Run: make refresh"
    break
  else
    echo "  Waiting for combined_svm.pkl..."
  fi

  sleep 5
done
