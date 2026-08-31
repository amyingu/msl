mkdir -p logs/4d2d

nohup bash -lc '
set -o pipefail
mkdir -p logs/4d2d

echo "[START] stage4 d2d serial: $(date)"
echo "[SKIP] 4d2d commands are not ready yet: $(date)"
echo "[END] stage4 d2d serial: $(date)"
' > logs/4d2d/4d2d_all_serial.log 2>&1 &
