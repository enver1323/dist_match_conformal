export HYDRA_FULL_ERROR=1

uc_model=dist_match


# for gamma in 0.01 0.015 0.025 0.05 0.075
# for gamma in 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9
for gamma in 0.01 0.015 0.025 0.05 0.075
do
    # for seed in 20 30 40 50 60 70 80 90 100
    for seed in 20
    do
        # for dataset in "enbPI_electric" "enbPI_solar_atlanta" "enbPI_wind" "stock_meta" "stock_msft" "stock_aapl" "stock_nflx" "pems" "rain"
        for dataset in "stock_meta_5m" "stock_nflx_5m"
        do
            # for fc_model in "darts_forest" "darts_lightgbm" "darts_tcn"
            for fc_model in "darts_lightgbm" "darts_tcn"
            do
                key="${fc_model}_${uc_model}_${dataset}_s${seed}"
                log_dir="./logs/${uc_model}_${gamma}/"
                mkdir -p $log_dir

                nohup \
                python ./code/main.py \
                    "config/model_fc=$fc_model" \
                    "config/model_uc=$uc_model" \
                    "config/task=default" \
                    "config/dataset=$dataset" \
                    "config/evaluation=plot_test.yaml" \
                    "config.experiment_data.experiment_name=$key" \
                    "config.experiment_data.base_proj_dir=/data8/enver/projects/conformal/dist_bench/" \
                    "config.experiment_data.project_name=dist_match" \
                    "config.experiment_data.seed=$seed" \
                    "config.model_uc.match_method=ks_stat" \
                    "config.experiment_data.offline=true" \
                    "config.model_uc.match_threshold=$gamma" \
                > "$log_dir/$key.log" 2> "$log_dir/$key.err" &
            done
        done
    done
done
