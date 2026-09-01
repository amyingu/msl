# SL(no-d2d)训练

# B sweep: 默认值、默认值的一半、默认值的一半+1。
# uci_har: 4 2 3; mhealth: 8 4 5; pamap2/iemocap: 6 3 4。

# uci_har的三种方法训练oracle randomsl ours
# oracle
for i in {01..05}; do
    for m in 4 2 3; do
        for k in mean attention deepsets set_transformer; do
            python experiments/training/train.py \
                --dataset uci_har \
                --clients-per-modality 10 \
                --unit repeat_$i \
                --scheduler oracle \
                --fusion $k \
                --clients-per-round $m \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done

# random
for i in {01..05}; do
    for m in 4 2 3; do
        for k in mean attention deepsets set_transformer; do
            python experiments/training/train.py \
                --dataset uci_har \
                --clients-per-modality 10 \
                --unit repeat_$i \
                --scheduler random \
                --fusion $k \
                --clients-per-round $m \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done

# ours
for i in {01..05}; do
    for m in 4 2 3; do
        for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
            for k in mean attention deepsets set_transformer; do
                python experiments/training/train.py \
                    --dataset uci_har \
                    --clients-per-modality 10 \
                    --unit repeat_$i \
                    --scheduler ours \
                    --discovery-method $j \
                    --fusion $k \
                    --clients-per-round $m \
                    --seed 101 \
                    --eval-every 5 \
                    --device auto \
                    --results-root results
            done
        done
    done
done

# mhealth的三种方法训练oracle randomsl ours
# oracle
for i in {01..05}; do
    for m in 8 4 5; do
        for k in mean attention deepsets set_transformer; do
            python experiments/training/train.py \
                --dataset mhealth \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler oracle \
                --fusion $k \
                --clients-per-round $m \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done

# random
for i in {01..05}; do
    for m in 8 4 5; do
        for k in mean attention deepsets set_transformer; do
            python experiments/training/train.py \
                --dataset mhealth \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler random \
                --fusion $k \
                --clients-per-round $m \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done

# ours
for i in {01..05}; do
    for m in 8 4 5; do
        for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
            for k in mean attention deepsets set_transformer; do
                python experiments/training/train.py \
                    --dataset mhealth \
                    --clients-per-modality 10 \
                    --unit fold_$i \
                    --scheduler ours \
                    --discovery-method $j \
                    --fusion $k \
                    --clients-per-round $m \
                    --seed 101 \
                    --eval-every 5 \
                    --device auto \
                    --results-root results
            done
        done
    done
done

# pamap2的三种方法训练oracle randomsl ours
# oracle
for i in {01..08}; do
    for m in 6 3 4; do
        for k in mean attention deepsets set_transformer; do
            python experiments/training/train.py \
                --dataset pamap2 \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler oracle \
                --fusion $k \
                --clients-per-round $m \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done

# random
for i in {01..08}; do
    for m in 6 3 4; do
        for k in mean attention deepsets set_transformer; do
            python experiments/training/train.py \
                --dataset pamap2 \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler random \
                --fusion $k \
                --clients-per-round $m \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done

# ours
for i in {01..08}; do
    for m in 6 3 4; do
        for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
            for k in mean attention deepsets set_transformer; do
                python experiments/training/train.py \
                    --dataset pamap2 \
                    --clients-per-modality 10 \
                    --unit fold_$i \
                    --scheduler ours \
                    --discovery-method $j \
                    --fusion $k \
                    --clients-per-round $m \
                    --seed 101 \
                    --eval-every 5 \
                    --device auto \
                    --results-root results
            done
        done
    done
done

# iemocap的三种方法训练oracle randomsl ours
# oracle
for i in {01..05}; do
    for m in 6 3 4; do
        for k in mean attention deepsets set_transformer; do
            python experiments/training/train.py \
                --dataset iemocap \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler oracle \
                --fusion $k \
                --clients-per-round $m \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done

# random
for i in {01..05}; do
    for m in 6 3 4; do
        for k in mean attention deepsets set_transformer; do
            python experiments/training/train.py \
                --dataset iemocap \
                --clients-per-modality 10 \
                --unit fold_$i \
                --scheduler random \
                --fusion $k \
                --clients-per-round $m \
                --seed 101 \
                --eval-every 5 \
                --device auto \
                --results-root results
        done
    done
done

# ours
for i in {01..05}; do
    for m in 6 3 4; do
        for j in isodata kmeans_2 kmeans_3 kmeans_4 kmeans_5 auto_kmeans gmm_bic; do
            for k in mean attention deepsets set_transformer; do
                python experiments/training/train.py \
                    --dataset iemocap \
                    --clients-per-modality 10 \
                    --unit fold_$i \
                    --scheduler ours \
                    --discovery-method $j \
                    --fusion $k \
                    --clients-per-round $m \
                    --seed 101 \
                    --eval-every 5 \
                    --device auto \
                    --results-root results
            done
        done
    done
done
