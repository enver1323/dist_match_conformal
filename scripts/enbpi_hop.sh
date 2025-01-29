export HYDRA_FULL_ERROR=1
# python ./code/main.py \
#     'config/model_fc=darts_forest' \
#     'config/model_uc=eps_pred_hopfield' \
#     'config/task=default' \
#     'config/dataset=enbPI_wind' \
#     'config.experiment_data.experiment_name=forest_hf_wind' \
#     'config.experiment_data.base_proj_dir=/data8/enver/projects/conformal/dist_bench/' \
#     'config.experiment_data.project_name=dist_match' \
#     'config.experiment_data.offline=true'

python ./code/main.py \
    'config/model_fc=darts_forest' \
    'config/model_uc=eps_pred_hopfield' \
    'config/task=default' \
    'config/dataset=enbPI_solar_atlanta' \
    'config.experiment_data.experiment_name=forest_hf_solar' \
    'config.experiment_data.base_proj_dir=/data8/enver/projects/conformal/dist_bench/' \
    'config.experiment_data.project_name=dist_match' \
    'config.experiment_data.offline=true'

# python ./code/main.py \
#     'config/model_fc=darts_forest' \
#     'config/model_uc=eps_pred_hopfield' \
#     'config/task=default' \
#     'config/dataset=enbPI_electric' \
#     'config.experiment_data.experiment_name=forest_hf_electric' \
#     'config.experiment_data.base_proj_dir=/data8/enver/projects/conformal/dist_bench/' \
#     'config.experiment_data.project_name=dist_match' \
#     'config.experiment_data.offline=true'
