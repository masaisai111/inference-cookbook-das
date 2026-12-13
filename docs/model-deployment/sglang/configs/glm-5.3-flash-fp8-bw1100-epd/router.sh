#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
set -euo pipefail
cd /tmp
export NO_PROXY='*'
export no_proxy='*'
exec python3 -m sglang_router.launch_router \
    --host "${ROUTER_HOST}" \
    --port "${ROUTER_PORT}" \
    --prometheus-port "${ROUTER_PROM_PORT}" \
    --pd-disaggregation \
    --prefill http://${P_HOST}:${P_PORT} ${BOOTSTRAP_PORT} \
    --decode http://${D0_HOST}:${D_PORT} \
    --policy cache_aware \
    --request-timeout-secs 72000 \
    --worker-startup-timeout-secs 3600 \
    --disable-retries \
    --max-payload-size 536870912 \
    2>&1 | tee "$RESULT_DIR/router-$(date +%Y%m%d-%H%M%S).log"
