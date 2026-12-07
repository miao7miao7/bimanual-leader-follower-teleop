#!/bin/bash
set -euo pipefail
port="${1:-}"
iface="${2:-}"
speed="${3:-8}"
workspace_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
slcand_bin="$(command -v slcand || true)"

if [[ "$port" == native ]]; then
  [[ "$iface" =~ ^can[0-9]+$ ]] || { echo '接口必须是 can数字' >&2; exit 1; }
  [[ "$speed" == 6 || "$speed" == 8 ]] || { echo '不支持的速率 (6=500k, 8=1M)' >&2; exit 1; }
  driver="$(readlink -f "/sys/class/net/$iface/device/driver" 2>/dev/null || true)"
  drv_name="${driver##*/}"
  [[ "$drv_name" == gs_usb || "$drv_name" == peak_usb ]] || { echo "接口 $iface 不是 gs_usb/peak_usb 设备 ($drv_name)" >&2; exit 1; }
  /usr/sbin/modprobe can
  /usr/sbin/modprobe can_raw
  /usr/sbin/modprobe "$drv_name" 2>/dev/null || true
  /usr/sbin/ip link set "$iface" down 2>/dev/null || true
  bitrate=500000
  [[ "$speed" == 8 ]] && bitrate=1000000
  /usr/sbin/ip link set "$iface" type can bitrate "$bitrate" restart-ms 100
  /usr/sbin/ip link set "$iface" up
  /usr/sbin/ip -brief link show "$iface"
  exit 0
fi

[[ -n "$slcand_bin" && -x "$slcand_bin" ]] || { echo "找不到 slcand" >&2; exit 1; }
[[ "$port" =~ ^/dev/ttyACM[0-9]+$ ]] || { echo '设备必须是 /dev/ttyACM数字' >&2; exit 1; }
[[ "$iface" =~ ^can[0-9]+$ ]] || { echo '接口必须是 can数字' >&2; exit 1; }
[[ "$speed" == 6 || "$speed" == 8 ]] || { echo '不支持的速率' >&2; exit 1; }
[[ -c "$port" ]] || { echo "找不到串口 $port" >&2; exit 1; }

found=0
for proc in /proc/[0-9]*; do
  [[ -r "$proc/cmdline" ]] || continue
  mapfile -d '' -t args < "$proc/cmdline" || true
  [[ ${#args[@]} -gt 0 && "${args[0]##*/}" == slcand ]] || continue
  matches=0
  for arg in "${args[@]}"; do
    [[ "$arg" == "$port" || "$arg" == "$iface" ]] && matches=1
  done
  if (( matches )); then
    kill "${proc##*/}"
    found=1
  fi
done
if (( found )); then
  for _ in {1..30}; do
    [[ ! -e "/sys/class/net/$iface" ]] && break
    sleep 0.1
  done
fi
[[ ! -e "/sys/class/net/$iface" ]] || { echo "接口 $iface 仍存在或非 slcand 创建，无法自动替换" >&2; exit 1; }
/usr/sbin/modprobe can
/usr/sbin/modprobe can_raw
/usr/sbin/modprobe slcan
if ! /usr/bin/timeout -k 2s 8s "$slcand_bin" -o -c -f -s"$speed" "$port" "$iface"; then
  echo "USB-CAN 初始化超时或失败；请检查设备，必要时重新插拔 USB-CAN" >&2
  exit 1
fi
for _ in {1..30}; do
  [[ -e "/sys/class/net/$iface" ]] && break
  sleep 0.1
done
/usr/sbin/ip link set "$iface" up
/usr/sbin/ip -brief link show "$iface"
