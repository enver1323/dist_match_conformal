export HYDRA_FULL_ERROR=1

uc_model=dist_match

for seed in 20 30 40 50 60 70 80 90 100
do
    # for dataset in "enbPI_electric" "enbPI_solar_atlanta" "enbPI_wind" "stock_meta" "stock_msft" "stock_aapl" "stock_nflx" "pems"
    for dataset in "rain"
    do
        # for fc_model in "darts_forest" "darts_lightgbm" "darts_tcn"
        for fc_model in "darts_forest" "darts_lightgbm"
        do
            key="${fc_model}_${uc_model}_${dataset}_s${seed}"
            log_dir="./logs/${uc_model}"
            mkdir -p $log_dir

            nohup \
            python ./code/main.py \
                "config/model_fc=$fc_model" \
                "config/model_uc=$uc_model" \
                "config/task=default" \
                "config/dataset=$dataset" \
                "config/evaluation=plot_test.yaml" \
                "config.experiment_data.experiment_name=$key" \
                "config.experiment_data.base_proj_dir=/data5/users/enver/projects/conformal/dist_bench/" \
                "config.experiment_data.project_name=dist_match" \
                "config.experiment_data.seed=$seed" \
                "config.model_uc.match_method=ks" \
                "config.experiment_data.offline=true" \
            > "$log_dir/$key.log" 2> "$log_dir/$key.err" &
        done
    done
done