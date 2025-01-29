export HYDRA_FULL_ERROR=1
# python ./code/main.py \
#     'config/model_fc=darts_forest' \
#     'config/model_uc=dist_match' \
#     'config/task=default' \
#     'config/dataset=enbPI_wind' \
#     'config.experiment_data.experiment_name=forest_dist_wind' \
#     'config.experiment_data.base_proj_dir=/data8/enver/projects/conformal/dist_bench/' \
#     'config.experiment_data.project_name=dist_match' \
#     '~config.model_uc.qrf_param.batch_size'

# python ./code/main.py \
#     'config/model_fc=darts_forest' \
#     'config/model_uc=dist_match' \
#     'config/task=default' \
#     'config/dataset=enbPI_solar_atlanta' \
#     'config/evaluation=plot_test.yaml' \
#     'config.experiment_data.experiment_name=forest_dist_solar' \
#     'config.experiment_data.base_proj_dir=/data8/enver/projects/conformal/dist_bench/' \
#     'config.experiment_data.project_name=dist_match' \
#     '~config.model_uc.qrf_param.batch_size'

python ./code/main.py \
    'config/model_fc=darts_forest' \
    'config/model_uc=dist_match' \
    'config/task=default' \
    'config/dataset=enbPI_electric' \
    'config/evaluation=plot_test.yaml' \
    'config.experiment_data.experiment_name=forest_dist_electric' \
    'config.experiment_data.base_proj_dir=/data8/enver/projects/conformal/dist_bench/' \
    'config.experiment_data.project_name=dist_match' \
    'config.model_uc.input_mode=residual' \
    '~config.model_uc.qrf_param.batch_size'
