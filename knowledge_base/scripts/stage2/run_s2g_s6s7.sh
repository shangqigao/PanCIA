#!/usr/bin/env bash
# S6 then S7 in one go (user, 6 Dec): run_s2g_fit.sh (samples, fits, fit report), then run_s2g_validate.sh (stage 2 on real accepted
# groups, leave one site out; pre-registered gate claude/stage2_interface_g_S7_gate_2026-12-06.md). S7 starts only if S6 finished.
# Usage: caffeinate -i bash run_s2g_s6s7.sh        (re-run to resume either step)
cd "$(dirname "$0")"
bash run_s2g_fit.sh && bash run_s2g_validate.sh
