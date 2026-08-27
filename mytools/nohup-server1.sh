mkdir -p log

nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset uci_har \
            --clients-per-modality 10 \
            --unit repeat_$i \
            --scheduler oracle \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
' > log/uci_har_stage3_oracle_B4.log 2>&1 &



nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset uci_har \
            --clients-per-modality 10 \
            --unit repeat_$i \
            --scheduler random \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
' > log/uci_har_stage3_random_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..05}; do
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
        for k in mean attention deepsets set_transformer; do
            PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
                --dataset uci_har \
                --clients-per-modality 10 \
                --unit repeat_$i \
                --scheduler ours \
                --discovery-method $j \
                --fusion $k \
                --clients-per-round 4 \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done
' > log/uci_har_stage3_ours_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset mhealth \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler oracle \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
' > log/mhealth_stage3_oracle_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset mhealth \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler random \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
' > log/mhealth_stage3_random_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..05}; do
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
        for k in mean attention deepsets set_transformer; do
            PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
                --dataset mhealth \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler ours \
                --discovery-method $j \
                --fusion $k \
                --clients-per-round 4 \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done
' > log/mhealth_stage3_ours_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..08}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset pamap2 \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler oracle \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
' > log/pamap2_stage3_oracle_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..08}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset pamap2 \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler random \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
' > log/pamap2_stage3_random_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..08}; do
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
        for k in mean attention deepsets set_transformer; do
            PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
                --dataset pamap2 \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler ours \
                --discovery-method $j \
                --fusion $k \
                --clients-per-round 4 \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done
' > log/pamap2_stage3_ours_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset iemocap \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler oracle \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
' > log/iemocap_stage3_oracle_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..05}; do
    for k in mean attention deepsets set_transformer; do
        PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
            --dataset iemocap \
            --clients-per-modality 10 \
            --unit fold_$i \
            --scheduler random \
            --fusion $k \
            --clients-per-round 4 \
            --seed 101 \
            --eval-every 5 \
            --device auto \
            --results-root results
    done
done
' > log/iemocap_stage3_random_B4.log 2>&1 &


nohup bash -lc '
cd /home/shuang/myWorkspace/msl
for i in {01..05}; do
    for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
        for k in mean attention deepsets set_transformer; do
            PYTHONUNBUFFERED=1 PYTHONPATH=src conda run --no-capture-output -n msl python experiments/training/train.py \
                --dataset iemocap \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler ours \
                --discovery-method $j \
                --fusion $k \
                --clients-per-round 4 \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done
' > log/iemocap_stage3_ours_B4.log 2>&1 &
