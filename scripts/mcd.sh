export HYDRA_FULL_ERROR=1

fc_model=global_lstmmdn


# for dataset in "enbPI_electric" "enbPI_solar_atlanta" "enbPI_wind"
# for dataset in "enbPI_electric"
for dataset in "enbPI_solar_atlanta" "enbPI_wind" "stock"
do
    # python ./code/main.py \
    python ./code/run_sweep_lstm_train_and_eval.py \
        "config/model_fc=$fc_model" \
        'config/task=default' \
        "config/dataset=$dataset" \
        "config.trainer.trainer_config.n_epochs=150" \
        "config.trainer.trainer_config.optim.lr=0.005" \
        "config.model_fc.model_params.plot_eval_after_train=false" \
        "config.experiment_data.experiment_name=${fc_model}_mcd_${dataset}" \
        "config.experiment_data.base_proj_dir=/data5/users/enver/projects/conformal/dist_bench/" \
        "config.experiment_data.project_name=dist_match" \
        "config.experiment_data.offline=true"
done