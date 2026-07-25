"""
模块名: mprofile
用途: 实验批量执行脚本（示例/模板）。
说明: 提供了一个完整的批量实验配置和执行示例。通过定义基础配置和覆盖参数，
      批量生成多个实验运行的 JSON 配置文件，然后使用多线程并发执行这些实验。
      支持本地执行和远程执行模式。
"""

import subprocess
import threading
import copy, os
import time
import json
from UTIL.colorful import *
# test sync to github
# ubuntu command to kill process: kill -9 $(ps -ef | fuqingxu |grep python | grep -v grep | awk '{print $ 2}')

# ----- 基础参数配置 -----
arg_base = ['python', 'main.py']                                # 基本执行命令
log_dir = '%s/'%time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())  # 日志目录（以时间命名）
run_group = "bench"                                              # 运行组名
n_run = 4                                                        # 实验运行次数

n_run_mode = ['local', 'remote']                                 # 执行模式列表

# 覆盖参数配置：每个参数对应 n_run 个值
conf_override = {
    "config.py->GlobalConfig-->note":       
                [
                    "train_origin_T(5itf) t5",
                    "train_origin_T(5itf) t6",
                    "train_origin_T(5itf) t7",
                    "train_origin_T(5itf) t8",
                ],

    "MISSION.collective_assault.collective_assault_parallel_run.py->ScenarioConfig-->random_jam_prob":       
                [
                    0.05,
                    0.05,
                    0.05,
                    0.05,
                ],

    "config.py->GlobalConfig-->seed":       
                [
                    22222221,
                    22222222,
                    22222223,
                    22222224,
                ],
    "config.py->GlobalConfig-->device":       
                [
                    "cuda:0",
                    "cuda:1",
                    "cuda:2",
                    "cuda:3", 
                ],
    "config.py->GlobalConfig-->gpu_party":       
                [
                    "off",
                    "off",
                    "off",
                    "off",
                ],
}

# 基础配置模板
base_conf = {
    "config.py->GlobalConfig": {
        "note": "example experiment",
        "env_name": "collective_assault",
        "env_path": "MISSION.collective_assault",
        "draw_mode": "Img",
        "num_threads": "64",
        "report_reward_interval": "64",
        "test_interval": "2048",
        "fold": "1",
        "seed": 22222222,
        "backup_files": [
            "example.jsonc",
            "ALGORITHM/conc",
            "MISSION/collective_assault/envs/collective_assault_env.py"
        ],
        "device": "cuda:0",
        "gpu_party": "Cuda0-Party0",
        "upload_after_test": True
    },

    "UTIL.exp_upload.py->DataCentralServer": {
        "addr": "172.18.112.16", 
        "usr": "fuqingxu", 
        "pwd": "clara"
    },

    "MISSION.collective_assault.collective_assault_parallel_run.py->ScenarioConfig": {
        "size": "5",
        "random_jam_prob": 0.05,
        "introduce_terrain": "True",
        "terrain_parameters": [
            0.05,
            0.2
        ],
        "num_steps": "180",
        "render": "False",
        "render_with_unity": "False",
        "MCOM_DEBUG": "False",
        "render_ip_with_unity": "cn-cd-dx-1.natfrp.cloud:55861",
        "half_death_reward": "True",
        "TEAM_NAMES": [
            "ALGORITHM.conc.foundation->ReinforceAlgorithmFoundation"
        ]
    },
    "ALGORITHM.conc.foundation.py->AlgorithmConfig": {
        "n_focus_on": 2,
        "actor_attn_mod": "False",
        "extral_train_loop": "False",
        "lr": 0.0005,
        "ppo_epoch": 24,
        "train_traj_needed": "64",
        "load_checkpoint": False
    }
}

# 注意：下划线在终端显示效果不好
assert '_' not in run_group, ('下划线的显示效果不好')

# 创建实验日志和 JSON 配置目录
exp_log_dir = log_dir+'exp_log'
if not os.path.exists('PROFILE/%s'%exp_log_dir):
    os.makedirs('PROFILE/%s'%exp_log_dir)
exp_json_dir = log_dir+'exp_json'
if not os.path.exists('PROFILE/%s'%exp_json_dir):
    os.makedirs('PROFILE/%s'%exp_json_dir)

# 生成 n_run 份配置文件
new_json_paths = []
for i in range(n_run):
    conf = copy.deepcopy(base_conf)
    new_json_path = 'PROFILE/%s/run-%d.json'%(exp_json_dir, i+1)
    for key in conf_override:
        assert n_run == len(conf_override[key]), ('检查！n_run是否对应')
        tree_path, item = key.split('-->')
        conf[tree_path][item] = conf_override[key][i]
    with open(new_json_path,'w') as f:
        json.dump(conf, f, indent=4)
    print(conf)
    new_json_paths.append(new_json_path)

# 构建最终命令行参数列表
final_arg_list = []
printX = [print红,print绿,print黄,print蓝,print紫,print靛,print亮红,print亮绿,print亮黄,print亮蓝,print亮紫,print亮靛]

for ith_run in range(n_run):
    final_arg = copy.deepcopy(arg_base)
    final_arg.append('--cfg')
    final_arg.append(new_json_paths[ith_run])
    final_arg_list.append(final_arg)
    print('')

def worker(ith_run):
    """
    工作线程函数：执行指定索引的实验。
    将输出重定向到日志文件。
    
    参数:
        ith_run: 实验运行索引
    """
    log_path = open('PROFILE/%s/run-%d.log'%(exp_log_dir, ith_run+1), 'w+')
    printX[ith_run%len(printX)](final_arg_list[ith_run])
    res = subprocess.run(final_arg_list[ith_run], stdout=log_path, stderr=log_path)
    print('worker end')

def clean_process(pid):
    """
    清理指定 PID 的进程及其所有子进程。
    
    参数:
        pid: 进程 ID
    """
    import psutil
    parent = psutil.Process(pid)
    for child in parent.children(recursive=True):
        try:
            print亮红('sending Terminate signal to', child)
            child.terminate()
            time.sleep(5)
            print亮红('sending Kill signal to', child)
            child.kill()
        except: pass
    parent.kill()

def clean_up():
    """清理当前进程的所有子进程"""
    print亮红('clean up!')
    parent_pid = os.getpid()
    clean_process(parent_pid)

if __name__ == '__main__':
    # 用户确认执行
    input('确认执行？')
    input('确认执行！')

    # 倒计时
    t = 0
    while (t >= 0):
        print('运行倒计时：', t)
        time.sleep(1)
        t -= 1

    # 启动多线程并行执行实验
    threads = [ threading.Thread( target=worker,args=(ith_run,) ) for ith_run in range(n_run) ]
    for thread in threads:
        thread.setDaemon(True)
        thread.start()
        print('错峰执行，启动', thread)
        DELAY = 3
        for i in range(DELAY):
            print('\r 错峰执行，启动倒计时%d     '%(DELAY-i), end='', flush=True)
            time.sleep(1)

    from atexit import register
    register(clean_up)
    
    # 监控所有线程是否执行完毕
    while True:
        is_alive = [thread.is_alive() for thread in threads]
        if any(is_alive):
            time_now = time.strftime("%Y-%m-%d %H-%M-%S", time.localtime()) 
            print(time_now, 'I am still running!', is_alive)
            print靛('current scipt:%s, current log:%s'%(os.path.abspath(__file__), 'PROFILE/%s/run-%d.log'%(exp_log_dir, ith_run+1)))
            time.sleep(60)
        else:
            break
    print('[profile] All task done!')
    for thread in threads:
        thread.join()
