export HYDRA_FULL_ERROR=1

uc_model=nextcp

# for dataset in "enbPI_electric" "enbPI_solar_atlanta" "enbPI_wind"
for dataset in "stock"
do
    # for fc_model in "darts_forest" "reg_ridge" "darts_lightgbm" "darts_dlinear" "darts_tide" "darts_tcn"
    for fc_model in "darts_forest"
    do
        python ./code/main.py \
            "config/model_fc=$fc_model" \
            "config/model_uc=$uc_model" \
            "config/task=default" \
            "config/dataset=$dataset" \
            "config/evaluation=plot_test.yaml" \
            "config.experiment_data.experiment_name=${fc_model}_${uc_model}_${dataset}" \
            "config.experiment_data.base_proj_dir=/data8/enver/projects/conformal/dist_bench/" \
            "config.experiment_data.project_name=dist_match" \
            "config.model_uc.rho=0.99"
    done
done