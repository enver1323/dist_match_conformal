export HYDRA_FULL_ERROR=1

uc_model=weighted_q

# for dataset in "enbPI_electric" "enbPI_solar_atlanta" "enbPI_wind" "stock_meta" "stock_nflx"
for dataset in "enbPI_electric" "enbPI_solar_atlanta" "enbPI_wind"
do
    # for fc_model in "darts_forest" "darts_lightgbm" "darts_tcn"
    for fc_model in "darts_lightgbm"
    do
        key="${fc_model}_${uc_model}_${dataset}"

        nohup \
        python ./code/main.py \
            "config/model_fc=$fc_model" \
            "config/model_uc=$uc_model" \
            'config/task=default' \
            "config/dataset=$dataset" \
            'config/evaluation=plot_test.yaml' \
            "config.experiment_data.experiment_name=$key" \
            "config.experiment_data.base_proj_dir=/data5/users/enver/projects/conformal/dist_bench/" \
            "config.experiment_data.project_name=dist_match" \
            "config.experiment_data.offline=true" \
        > "logs/$key.log" 2> "logs/$key.err" &
    done
done