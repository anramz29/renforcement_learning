#!/usr/bin/env bash
# Alerts (macOS notification + sound) if the laptop switches to battery power.
# Re-alerts if it happens again after being replugged.
was_on_ac=true
while true; do
  if pmset -g batt | grep -q "AC Power"; then
    was_on_ac=true
  else
    if [ "$was_on_ac" = true ]; then
      osascript -e 'display notification "Training is still running on battery -- plug back in so it does not slow down or sleep." with title "Laptop unplugged" sound name "Basso"'
    fi
    was_on_ac=false
  fi
  sleep 15
done
