#!/vendor/bin/sh
# SPDX-License-Identifier: Apache-2.0
# A Wi-Fi address that stays the same: ath11k gets none from this phone and makes up a new one at every start.
# It is made from the serial number (one way), so every phone has its own and nothing has to be stored.
T=/vendor/bin/toybox_vendor
s=$(getprop vendor.spartan.wlan.seed)    # the serial number, which SELinux does not let this script read itself
[ -n "$s" ] && [ "$s" != none ] || exit 0
h=$(printf 'spartan-wlan-%s' "$s" | $T sha256sum)
a=02
for i in 1 3 5 7 9; do a=$a:$(printf %s "$h" | $T cut -c$i-$((i + 1))); done
i=0
while [ ! -e /sys/class/net/wlan0 ] && [ $i -lt 100 ]; do sleep 0.2; i=$((i + 1)); done
[ -e /sys/class/net/wlan0 ] || { echo "wlan-address: no wlan0" > /dev/kmsg; exit 0; }
# Bit 0 of the flags: in use already, then leave it alone
[ $(($(cat /sys/class/net/wlan0/flags) & 1)) = 0 ] || { echo "wlan-address: too late" > /dev/kmsg; exit 0; }
if $T ifconfig wlan0 hw ether $a; then echo "wlan-address: set" > /dev/kmsg; else echo "wlan-address: failed" > /dev/kmsg; fi
