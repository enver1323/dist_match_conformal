export HYDRA_FULL_ERROR=1

uc_model="mcd"
fc_model="global_lstmmcd"


# for dataset in "enbPI_electric" "enbPI_solar_atlanta" "enbPI_wind" "stock_meta" "stock_nflx"
for dataset in "enbPI_solar_atlanta"
do
    key="${fc_model}_${uc_model}_${dataset}"
    nohup \
    python ./code/run_sweep_lstm_train_and_eval.py \
        "config/model_fc=$fc_model" \
        'config/task=default' \
        "config/dataset=$dataset" \
        "config.trainer.trainer_config.n_epochs=150" \
        "config.trainer.trainer_config.optim.lr=0.005" \
        "config.experiment_data.experiment_name=${fc_model}_${uc_model}_${dataset}" \
        "config.experiment_data.base_proj_dir=/data5/users/enver/projects/conformal/dist_bench/" \
        "config.experiment_data.project_name=dist_match" \
        "config.experiment_data.offline=true" \
    > "./logs/$key.log" 2> "./logs/$key.err" &
done