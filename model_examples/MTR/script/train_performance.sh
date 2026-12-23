#!/bin/bash

# -----------------------------------------------------------------------------
# MTR 性能脚本 (8 卡, 1 epoch, 开 FLOPs 计数, 输出 step_wall / mfu / tflops / FPS)
#
# 用法:
#   bash script/train_performance.sh --data_path /path/to/waymo --batch_size 112
#   bash script/train_performance.sh --data_path=/path/to/waymo --batch_size=112
#   (data_path 缺省时使用 yaml 默认 data/waymo; batch_size 缺省 112 = 14/卡 * 8)
# 前置: MTR 源码已 patch(见 patch/mtr.patch) 并放在与本 script 同级的 MTR/ 目录,
#       Waymo 数据按 DATA_ROOT 放好(processed_scenarios_training / _validation)。
# -----------------------------------------------------------------------------

# ---- 参数 ----
data_path=""
batch_size=112
world_size=8
epochs=1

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

# ---- 性能专用: 关 profiler, 开 FLOPs 计数 ----
export MTR_PROFILE=0
export MTR_COUNT_FLOPS=1
export MTR_PEAK_TFLOPS=216

log_file="${script_path_dir}/output/train_performance_8p_bs${batch_size}.log"
EXTRA_TAG="perf_bs${batch_size}_8p"

# data_path 通过 --set DATA_CONFIG.DATA_ROOT 覆盖 yaml(缺省用 yaml 的 data/waymo)
SET_ARGS=""
if [ -n "${data_path}" ]; then
    SET_ARGS="--set DATA_CONFIG.DATA_ROOT ${data_path}"
fi

PY_ARGS="--cfg_file cfgs/waymo/mtr+100_percent_data.yaml --batch_size ${batch_size} --epochs ${epochs} --extra_tag ${EXTRA_TAG} --logger_iter_interval 5 --workers 8 --not_eval_with_train ${SET_ARGS}"

start_time=$(date +%s)
echo "start_time=$(date -d @${start_time} "+%Y-%m-%d %H:%M:%S")"
bash scripts/dist_train.sh ${world_size} ${PY_ARGS} > ${log_file} 2>&1
wait
end_time=$(date +%s)
e2e_time=$((${end_time} - ${start_time}))

echo "------------------ Final result ------------------"

# step_wall: 取日志最后 10 个 step 的均值(去掉 warmup 抖动)
TrainingTime=$(grep -oP 'step_wall=\K[0-9.]+' ${log_file} | tail -n 10 | awk '{sum+=$1} END{print sum/NR}')
# 吞吐: samples/sec = batch_size * world_size / step_wall
ActualFPS=$(awk -v bs=${batch_size} -v w=${world_size} -v t=${TrainingTime} 'BEGIN{print (bs*w)/t}')
# MFU / TFLOPs: 取最后 10 个 step 均值
AvgMFU=$(grep -oP 'mfu=\K[0-9.]+' ${log_file} | tail -n 10 | awk '{sum+=$1} END{print sum/NR}')
AvgTFlops=$(grep -oP 'tflops=\K[0-9.]+' ${log_file} | tail -n 10 | awk '{sum+=$1} END{print sum/NR}')
ActualLoss=$(grep -oP 'loss=\K[0-9.]+' ${log_file} | tail -n 1)

echo "TrainingTime(step_wall avg last10) : ${TrainingTime}s"
echo "Final Performance samples/sec : ${ActualFPS}"
echo "AvgMFU : ${AvgMFU}%"
echo "AvgTFlops : ${AvgTFlops}"
echo "Final Train Loss : ${ActualLoss}"
echo "E2E Training Duration sec : ${e2e_time}"

# ---- 性能看护结果汇总 ----
BatchSize=${batch_size}
WORLD_SIZE=${world_size}
DeviceType=$(uname -m)
CaseName=${Network}_bs${BatchSize}_${WORLD_SIZE}'p'_'perf'

echo "Network = ${Network}" > ${script_path_dir}/output/${CaseName}.log
echo "RankSize = ${WORLD_SIZE}" >> ${script_path_dir}/output/${CaseName}.log
echo "BatchSize = ${BatchSize}" >> ${script_path_dir}/output/${CaseName}.log
echo "DeviceType = ${DeviceType}" >> ${script_path_dir}/output/${CaseName}.log
echo "CaseName = ${CaseName}" >> ${script_path_dir}/output/${CaseName}.log
echo "ActualFPS = ${ActualFPS}" >> ${script_path_dir}/output/${CaseName}.log
echo "TrainingTime = ${TrainingTime}" >> ${script_path_dir}/output/${CaseName}.log
echo "AvgMFU = ${AvgMFU}" >> ${script_path_dir}/output/${CaseName}.log
echo "AvgTFlops = ${AvgTFlops}" >> ${script_path_dir}/output/${CaseName}.log
echo "ActualLoss = ${ActualLoss}" >> ${script_path_dir}/output/${CaseName}.log
echo "E2ETrainingTime = ${e2e_time}" >> ${script_path_dir}/output/${CaseName}.log
