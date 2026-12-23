#!/bin/bash

# -----------------------------------------------------------------------------
# MTR 精度脚本 (8 卡, 完整 epoch, 仅训练验证收敛, 不评估)
#
# 用法:
#   bash script/train.sh --data_path /path/to/waymo --batch_size 112 --epochs 30
#   bash script/train.sh --data_path=/path/to/waymo --batch_size=112 --epochs=30
#   (data_path 缺省时使用 yaml 默认 data/waymo; batch_size 缺省 112; epochs 缺省 30)
# 前置: MTR 源码已 patch(见 patch/mtr.patch) 并放在与本 script 同级的 MTR/ 目录,
#       Waymo 训练数据按 DATA_ROOT 放好(training 一份即可)。
# 说明: 本脚本带 --not_eval_with_train 跳过评估, 仅验证训练可跑通 + loss 收敛,
#       不产出 minADE/minFDE(那需要 Waymo validation 数据, 当前未补)。
# -----------------------------------------------------------------------------

# ---- 参数 ----
data_path=""
batch_size=112
world_size=8
epochs=30

# 同时支持 --key value 与 --key=value 两种形式
while [ $# -gt 0 ]; do
    case "$1" in
        --data_path)    data_path="$2";    shift 2;;
        --data_path=*)  data_path="${1#*=}"; shift;;
        --batch_size)   batch_size="$2";   shift 2;;
        --batch_size=*) batch_size="${1#*=}"; shift;;
        --epochs)       epochs="$2";      shift 2;;
        --epochs=*)     epochs="${1#*=}"; shift;;
        *) shift;;
    esac
done

Network="MTR"

# ---- 定位 MTR 源码目录(本 script 的上级 MTR/) ----
cur_path=$(pwd)
cur_path_last_dirname=${cur_path##*/}
if [ x"${cur_path_last_dirname}" == x"script" ]; then
    script_path_dir=${cur_path}
    cd ..
    cur_path=$(pwd)
else
    script_path_dir=${cur_path}/script
fi

ASCEND_DEVICE_ID=0
if [ -d ${script_path_dir}/output/${ASCEND_DEVICE_ID} ]; then
    rm -rf ${script_path_dir}/output/${ASCEND_DEVICE_ID}
fi
mkdir -p ${script_path_dir}/output/${ASCEND_DEVICE_ID}

cd ${cur_path}/MTR
# dist_train.sh 内部以相对路径调用 train.py 与 cfgs/waymo/..., 故 cwd 必须是 tools/
cd tools

# 非平台场景时 source 环境变量
check_etp_flag=$(env | grep etp_running_flag || true)
etp_flag=$(echo ${check_etp_flag#*=})
if [ x"${etp_flag}" != x"true" ]; then
    source ${script_path_dir}/env_npu.sh
fi

# 精度场景: 不开 FLOPs 计数(避免 hook 开销影响), 带 --not_eval_with_train 跳过评估
export MTR_PROFILE=0
export MTR_COUNT_FLOPS=0

log_file="${script_path_dir}/output/train_8p_bs${batch_size}.log"
EXTRA_TAG="acc_bs${batch_size}_8p"

# data_path 通过 --set DATA_CONFIG.DATA_ROOT 覆盖 yaml(缺省用 yaml 的 data/waymo)
SET_ARGS=""
if [ -n "${data_path}" ]; then
    SET_ARGS="--set DATA_CONFIG.DATA_ROOT ${data_path}"
fi

# --not_eval_with_train: 训练末轮不跑 Waymo 评估(当前未补 validation sample)
PY_ARGS="--cfg_file cfgs/waymo/mtr+100_percent_data.yaml --batch_size ${batch_size} --epochs ${epochs} --extra_tag ${EXTRA_TAG} --logger_iter_interval 5 --workers 8 --not_eval_with_train ${SET_ARGS}"

start_time=$(date +%s)
echo "start_time=$(date -d @${start_time} "+%Y-%m-%d %H:%M:%S")"
bash scripts/dist_train.sh ${world_size} ${PY_ARGS} > ${log_file} 2>&1
wait
end_time=$(date +%s)
e2e_time=$((${end_time} - ${start_time}))

echo "------------------ Final result ------------------"

# 仅训练不评估: 取首/末 step loss 看 loss 收敛趋势(无 minADE/minFDE, 因跳过评估)
FirstLoss=$(grep -oP 'loss=\K[0-9.]+' ${log_file} | head -n 1)
LastLoss=$(grep -oP 'loss=\K[0-9.]+' ${log_file} | tail -n 1)
LastStepWall=$(grep -oP 'step_wall=\K[0-9.]+' ${log_file} | tail -n 10 | awk '{sum+=$1} END{print sum/NR}')

echo "FirstStep Loss : ${FirstLoss}"
echo "LastStep  Loss : ${LastLoss}"
echo "LastStepWall(s): ${LastStepWall}"
echo "E2E Training Duration sec : ${e2e_time}"

# ---- 训练收敛看护结果汇总 ----
BatchSize=${batch_size}
WORLD_SIZE=${world_size}
DeviceType=$(uname -m)
CaseName=${Network}_bs${BatchSize}_${WORLD_SIZE}'p'_'acc'

echo "Network = ${Network}" > ${script_path_dir}/output/${CaseName}.log
echo "RankSize = ${WORLD_SIZE}" >> ${script_path_dir}/output/${CaseName}.log
echo "BatchSize = ${BatchSize}" >> ${script_path_dir}/output/${CaseName}.log
echo "DeviceType = ${DeviceType}" >> ${script_path_dir}/output/${CaseName}.log
echo "CaseName = ${CaseName}" >> ${script_path_dir}/output/${CaseName}.log
echo "FirstLoss = ${FirstLoss}" >> ${script_path_dir}/output/${CaseName}.log
echo "LastLoss = ${LastLoss}" >> ${script_path_dir}/output/${CaseName}.log
echo "LastStepWall = ${LastStepWall}" >> ${script_path_dir}/output/${CaseName}.log
echo "E2ETrainingTime = ${e2e_time}" >> ${script_path_dir}/output/${CaseName}.log
