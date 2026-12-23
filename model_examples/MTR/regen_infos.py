#!/usr/bin/env python3
# 从已预处理的 per-scenario pkl 重建 processed_scenarios_training_infos.pkl
# infos pkl 的每个条目 = process_waymo_data_with_scenario_proto 中的轻量 info dict:
#   scenario_id, timestamps_seconds, current_time_index, sdc_track_index,
#   objects_of_interest, tracks_to_predict{track_index, difficulty, object_type}
# 这些字段恰好都存在于每个 per-scenario pkl(save_infos.update(info))。
import sys
import os
import glob
import pickle
import multiprocessing as mp

INFO_KEYS = [
    'scenario_id',
    'timestamps_seconds',
    'current_time_index',
    'sdc_track_index',
    'objects_of_interest',
    'tracks_to_predict',
]


def extract(pkl_path):
    with open(pkl_path, 'rb') as f:
        s = pickle.load(f)  # nosec B301: 读取本仓自产的 MTR 训练数据 pkl
    return {k: s[k] for k in INFO_KEYS}


def main():
    data_dir = sys.argv[1]  # .../processed_scenarios_training
    out_infos = sys.argv[2]  # .../processed_scenarios_training_infos.pkl
    files = sorted(glob.glob(os.path.join(data_dir, 'sample_*.pkl')))
    print(f'found {len(files)} pkls', flush=True)
    nworkers = int(os.environ.get('NWORKERS', '16'))
    with mp.Pool(nworkers) as p:
        infos = list(p.imap(extract, files, chunksize=64))
    # 保持与上游一致: 按 tfrecord 处理顺序(这里即按 scenario_id 排序后的文件名顺序)
    with open(out_infos, 'wb') as f:
        pickle.dump(infos, f)  # nosec B301: 写出训练数据 infos 索引
    print(f'saved {len(infos)} infos -> {out_infos}', flush=True)


if __name__ == '__main__':
    main()
