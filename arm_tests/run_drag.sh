#!/usr/bin/env bash
# 重力補償手拖模式：先檢查手臂狀態，通過才啟動 arm_drag。
#   ./arm_tests/run_drag.sh              手機裝著
#   ./arm_tests/run_drag.sh --no-phone   手機拿掉
# 其他參數會原樣傳給 arm_drag（例如 --mon 顯示即時讀數）；PYTHON=... 可指定 Python。
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

case " $* " in *" -h "*|*" --help "*) sed -n '2,5s/^# \{0,1\}//p' "$0"; exit 0;; esac

if [ -z "${PYTHON:-}" ]; then
    for env in rl pineapple_deploy; do
        PYTHON="$HOME/miniconda3/envs/$env/bin/python"
        [ -x "$PYTHON" ] && break
    done
fi
[ -x "$PYTHON" ] || { echo "找不到 Python：$PYTHON（可用 PYTHON=... 指定）"; exit 1; }

echo "[檢查] 讀取手臂狀態 2 秒，手臂不會動..."
"$PYTHON" - <<'PY' || exit 1
import sys
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_

states, cmds = [], []
ChannelFactoryInitialize(1, "lo")
sub_state = ChannelSubscriber("rt/lowstate", LowState_)
sub_state.Init(lambda m: states.append([(x.q, x.temperature) for x in m.motor_state[:6]]), 10)
sub_cmd = ChannelSubscriber("rt/lowcmd", LowCmd_)
sub_cmd.Init(lambda m: cmds.append(1), 10)
time.sleep(2.0)

if len(states) < 100:
    sys.exit("[停止] 收不到手臂狀態，請確認手臂有電、bridge 已啟動。")
x = np.array(states, float)
q, temp = x[-1, :, 0], x[-1, :, 1]
print("[檢查] 關節角度 [rad]:", np.round(q, 3), " 最高溫度:", int(temp.max()), "°C")
bad = []
if cmds:
    bad.append("有其他程式正在控制手臂，請先關閉它")
if np.ptp(x[:, :, 0], axis=0).max() > 0.01:
    bad.append("手臂還在動，請放手等它靜止")
if np.abs(q[1:4]).max() > 0.4:
    bad.append("手臂不在收折位（J1、J2、J3 應接近 0），請扶著放回收折位")
if np.abs(q[[0, 4, 5]]).max() > 1.5:
    bad.append("J0、J4 或 J5 轉太多，請轉回接近 0")
if temp.max() > 55:
    bad.append("馬達過熱，請等降溫")
if bad:
    sys.exit("\n".join("[停止] " + b for b in bad))
print("[檢查] 通過")
PY

case " $* " in
    *" --no-phone "*) phone="沒裝手機（--no-phone）" ;;
    *) phone="手機裝著；如果已拿掉，請按 Ctrl+C 並加上 --no-phone 重跑" ;;
esac
cat <<MSG

重力模型：$phone
操作方式（急停請放在手邊）：
  按 Enter   手臂慢慢出力，固定在原位
  engage     3 秒後變軟，可用手拖動；輸入前請先扶住前臂
  hold       固定在目前位置；放手會往下掉時也用這個
  home       自動回收折位、放掉力矩並結束；請先清空回程路徑

MSG
exec "$PYTHON" -m arm_tests.arm_drag lo "$@"
