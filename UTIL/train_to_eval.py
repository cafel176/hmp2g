"""
模块名: train_to_eval
用途: 训练转评估（Evaluation）的配置自动生成脚本。
说明: 读取训练阶段的 JSON 配置文件，自动生成评估模式的配置文件和对应目录，
      将训练配置修改为评估模式（单线程、不训练、加载 checkpoint 等），
      并复制训练结果目录到评估目录。
"""

json_path = 'RESULT/run1/raw_exp.jsonc'          # 训练实验的 JSON 配置文件路径
ALG_NAME = "ALGORITHM.hete_league_forward.foundation.py->AlgorithmConfig"  # 算法配置键名

def validate_path():
    """验证并设置工作目录和 Python 路径，确保脚本可以从任意位置运行"""
    import os, sys
    dir_name = os.path.dirname(__file__)
    root_dir_assume = os.path.abspath(os.path.dirname(__file__) +  '/..')
    os.chdir(root_dir_assume)
    sys.path.append(root_dir_assume)

validate_path()  # 验证路径，使得脚本可以在基础目录下运行
import commentjson as json
import shutil
import os
pj = os.path.join
bn = os.path.basename
dn = os.path.dirname
absp = os.path.abspath

# 读取训练配置文件
with open(json_path, 'r', encoding='utf8') as f:
    json_struct = f.read()

json_struct = json.loads(json_struct)

note = json_struct["config.py->GlobalConfig"]["note"]
if "config.py->GlobalConfig" in json_struct:
    # 修改主框架参数为评估模式
    json_struct["config.py->GlobalConfig"]["test_only"] = True          # 仅测试
    json_struct["config.py->GlobalConfig"]["num_threads"] = 1           # 单线程
    json_struct["config.py->GlobalConfig"]["report_reward_interval"] = 1
    json_struct["config.py->GlobalConfig"]["test_interval"] = 1e10      # 禁用训练中的测试
    json_struct["config.py->GlobalConfig"]["fold"] = 1                  # 单 fold
    json_struct["config.py->GlobalConfig"]["backup_files"] = []         # 不备份文件
    json_struct["config.py->GlobalConfig"]["device"] = 'cuda'           # 自动选择 GPU
    json_struct["config.py->GlobalConfig"]["note"] = json_struct["config.py->GlobalConfig"]["note"] + '-eval'  # 添加 -eval 后缀

if "MISSION.uhmap.uhmap_env_wrapper.py->ScenarioConfig" in json_struct:
    # 修改虚幻引擎 UHMap 环境的评估参数
    json_struct["MISSION.uhmap.uhmap_env_wrapper.py->ScenarioConfig"]["UElink2editor"] = False  # 不链接编辑器
    json_struct["MISSION.uhmap.uhmap_env_wrapper.py->ScenarioConfig"]["TimeDilation"] = 2       # 时间膨胀

if ALG_NAME in json_struct:
    # 设置算法从 checkpoint 加载
    json_struct[ALG_NAME]["load_checkpoint"] = True

# 写入评估配置文件
with open(pj(dn(json_path), 'auto_eval.jsonc'), 'w', encoding='utf8') as f:
    json.dump(json_struct, f, indent=4, ensure_ascii=False)

# 复制训练结果目录到评估目录
try: shutil.rmtree(absp(pj(dn(json_path), '..', note + '-eval')))
except: pass

shutil.copytree(src = absp(pj(dn(json_path), '..', note)), 
                dst = absp(pj(dn(json_path), '..', note + '-eval')))

fp = absp(pj(dn(json_path), '..', note + '-eval'))
json_fp = pj(fp, 'auto_eval.jsonc')
print(f'writing to {fp}')
print(f'run command: python main.py -c {json_fp}')
