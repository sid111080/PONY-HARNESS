#!/bin/bash
# телеметрия: раз в 30с — therm, память, swap
END=$((SECONDS + ${1:-2100}))
while [ $SECONDS -lt $END ]; do
  ts=$(date +%H:%M:%S)
  therm=$(pmset -g therm 2>/dev/null | grep -iE "warning|limit" | tr '\n' ';' | tr -s ' ')
  mem=$(memory_pressure 2>/dev/null | tail -1 | sed '/System-wide memory free percentage: //')
  swap=$(sysctl -n vm.swapusage | sed 's/vm.swapusage: //')
  echo "$ts | $therm | free=$mem | $swap"
  sleep 30
done
