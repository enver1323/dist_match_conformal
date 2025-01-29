export HYDRA_FULL_ERROR=1
python ./code/main.py \
    'config/model_fc=darts_forest' \
    'config/model_uc=dist_match' \
    'config/task=default_3year_gn' \
    'config/dataset=sapflux_solo3_large' \
    'config.experiment_data.experiment_name=dist_match_forest_sapflux3' \
    'config.model_uc.past_window_len=100' \
    'config.experiment_data.base_proj_dir=/data8/enver/projects/conformal/dist_bench/' \
    'config.experiment_data.project_name=dist_match' \
    'config.experiment_data.offline=false'