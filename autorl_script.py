# ============================================================================
# AutoRL 自动超参数优化脚本
# 使用贝叶斯优化 (Bayesian Optimization) 自动搜索最优超参数组合
# ============================================================================
#
# 文件结构：
#   1. base / device: JSONC 格式的配置模板
#   2. get_score*: 评分函数（用于评估一组超参数的性能）
#   3. HmpBayesianOptimizationInterface: 贝叶斯优化接口（继承自 casmopolitan）
#   4. AutoRlTask: 自动 RL 任务主类
#
# 工作原理：
#   1. 在 base 配置中标记需要优化的超参数（使用 __AutorlDealWithScalar__ 前缀）
#   2. AutoRlTask.read_conf 解析这些标记，提取参数范围和类型
#   3. 贝叶斯优化器选择新的超参数组合
#   4. push_experiments_and_execute 将实验推送到远程服务器执行
#   5. post_part 收集实验结果并计算评分
# ============================================================================

base = """
{
    "AutoRL": {
        "MasterAutoRLKey": "test_auto_script",
        "target_server": {
            "addr": "localhost:2266",
            "usr": "hmp",
            "pwd": "hmp"
        },
        "master_seed": 2132,
        "timeout_hour": 999,
        "n_run_average": 4,
        "n_init": 20,
        "acq": "ei",
        "global_bo": true,
    },

    "config.py->GlobalConfig": {
        "note": "batchexp",
        "env_name": "sr_tasks->hunter_invader3d_v2",
        "env_path": "MISSION.sr_tasks.multiagent.scenarios.hunter_invader3d_v2",
        "draw_mode": "Img",
        "num_threads": 32,
        "report_reward_interval": 32,              // reporting interval
        "test_interval": 2048,                     // test every $test_interval episode
        // "test_interval": 128,                   // test every $test_interval episode
        "test_epoch": 128,                         // test every $test_interval episode
        "fold": 1,                                 // this 'folding' is designed for IPC efficiency, you can thank python GIL for such a strange design...
        "n_parallel_frame": 5e7,
        "max_n_episode": 5e5,
        // "max_n_episode": 2e6,
        "backup_files": [                               // backup files, pack them up
           "ALGORITHM/experimental_coopspace_vma_varnet_2",
           "MISSION/sr_tasks/multiagent"
        ],
        "device": "cuda",                             // choose from 'cpu' (no GPU), 'cuda' (auto select GPU), 'cuda:3' (manual select GPU)
        "gpu_party": "off"                            // default is 'off',
    },

    "MISSION.sr_tasks.multiagent.scenarios.hunter_invader3d_v2.py->ScenarioConfig": {
        "hunter_num": 15,
        "invader_num": 5,
        "num_landmarks": 6,
        "extreme_sparse": true,
        "render": false,
        "TEAM_NAMES": [ //select team algorithm
            "ALGORITHM.script_ai.manual->DummyAlgorithmFoundationHI3D",
            "ALGORITHM.experimental_coopspace_vma_varnet_2.reinforce_foundation->ReinforceAlgorithmFoundation"
        ]
    },


    "ALGORITHM.experimental_coopspace_vma_varnet_2.reinforce_foundation.py->CoopAlgConfig": {
        "train_traj_needed": 128,
        "n_pieces_batch_division": 1,
        "ppo_epoch": 16,
        "dropout_prob": 0.0,
        "entropy_coef": 0.05,                   "__AutorlDealWithScalar__entropy_coef":             {"Type":"Continuous",    "Range":[ 0.02,  0.08 ]},
        "lr": 0.0001,                           "__AutorlDealWithScalar__lr":                       {"Type":"ContinuousLog", "Range":[ -3,  -5  ]}, // 10**-3, 10**-5
        "max_internal_step": 3,                 "__AutorlDealWithScalar__max_internal_step":        {"Type":"Discrete",      "Range":[ 1,2,3,4,5,6 ]},
        "g_num": 6,                             "__AutorlDealWithScalar__g_num":                    {"Type":"Discrete",      "Range":[ 4,5,6,7,8,9 ]},

        // "fuzzy_controller_param": [ 1,2,3 ],    "__AutorlDealWithList__fuzzy_controller_param":   [
        //     {"Type":"Discrete",   "Range":[ 4,5,6 ]},
        //     {"Type":"Discrete",   "Range":[ 4,5,6 ]},
        //     {"Type":"Discrete",   "Range":[ 4,5,6 ]},
        //     {"Type":"Discrete",   "Range":[ 4,5,6 ]},
        // ],

        "decision_interval": 25,
        "head_start_cnt": 4,
        "head_start_hold_n": 1,
        "hidden_dim": 128,
    },
    "ALGORITHM.script_ai.manual.py->CoopAlgConfig": {
    }
}
"""
device = """
{
    "config.py->GlobalConfig-->device":
    [
        "cuda:6",
        "cuda:6",
        "cuda:5",
        "cuda:5",
    ],
    "config.py->GlobalConfig-->gpu_party":
    [
        "cuda-6#1",
        "cuda-6#2",
        "cuda-5#1",
        "cuda-5#2",
    ],



}
"""


import numpy as np
import commentjson as json
from THIRDPARTY.casmopolitan.bo_interface_new import BayesianOptimizationInterface


def get_score(conclusion_list):
    """评分函数入口：选择使用的评分策略"""
    # return get_score_acc_win(conclusion_list)
    return get_score_max_win_rate(conclusion_list)

def get_score_acc_win(conclusion_list):
    """基于累积胜率评分

    从实验结论中提取 'acc win ratio of=team-0' 的最后一个值作为评分。
    适用于单团队场景，关注累积胜率。
    """
    score_list = []
    for c in conclusion_list:
        conclusion_parsed = {}
        # parse
        for name, line, time in zip(c['name_list'], c['line_list'], c['time_list']):
            conclusion_parsed[name] = line
        s = conclusion_parsed['acc win ratio of=team-0']
        score_list.append(s[-1])
    return score_list


def get_score_max_win_rate(conclusion_list):
    """基于最高测试胜率评分

    从实验结论中提取 'test top-rank ratio of=team-1' 的最大值作为评分。
    适用于多团队场景，关注测试阶段的最佳排名比例。
    """
    score_list = []
    for c in conclusion_list:
        conclusion_parsed = {}
        # parse
        for name, line, time in zip(c['name_list'], c['line_list'], c['time_list']):
            conclusion_parsed[name] = line
        s = np.array(conclusion_parsed['test top-rank ratio of=team-1']).max()
        score_list.append(s)
    return score_list




class HmpBayesianOptimizationInterface(BayesianOptimizationInterface):
    """
    HMP 贝叶斯优化接口

    继承自 casmopolitan 库的 BayesianOptimizationInterface，
    实现了 compute_ 方法，将超参数搜索空间映射到 HMP 的配置格式，
    并通过远程服务器执行实验。

    核心流程：
        compute_ 方法：
            1. prev_part: 解析 X（超参数向量）-> 生成配置覆盖 -> 推送到远程执行
            2. post_part: 收集远程实验结果 -> 计算评分
    """
    # 获取基本的实验配置模板

    def compute_(self, X, normalize=False):
        """
        计算一组超参数 X 的性能评分

        参数：
            X: 超参数向量（由贝叶斯优化器选择）
            normalize: 是否归一化（未使用）

        返回值：
            y_result_array: 评分数组（用于优化器拟合）
        """
        X = np.array(X)
        batch = X.shape[0]
        async_struct = {
            'X': X,
            'future': [None]*batch,
            'y_result_array': np.zeros(shape=(batch, 1))
        }

        self.clean_profile_folder()

        for b in range(batch):
            _, async_struct['future'][b] = self.prev_part(async_struct['X'][b], batch=b)

        for b in range(batch):
            async_struct['y_result_array'][b] = self.post_part(async_struct['X'][b], get_score, async_struct['future'][b], batch=b)

        return async_struct['y_result_array']



    def prev_part(self, X, batch):
        """
        前置处理：将超参数向量 X 转换为 HMP 配置覆盖

        参数：
            X: 超参数向量（各维度对应不同的超参数）
            batch: 批次索引

        功能：
            1. 遍历 inject_info_list，根据每个参数的类型（Discrete/Continuous/ContinuousLog）
               将 X 中的值转换为实际超参数值
            2. 构建 conf_override 字典，用于覆盖默认配置
            3. 调用 push_experiments_and_execute 推送实验到远程服务器
        """
        conf_override = {"config.py->GlobalConfig-->seed": self.seed_list,"config.py->GlobalConfig-->note": self.note_list,}
        conf_override.update(self.device_conf)

        self.encounter_discrete = 0
        self.encounter_contious = 0
        parsed = []
        for i, injection in enumerate(self.inject_info_list):
            if (injection['Type']=='Discrete'):
                self.encounter_discrete += 1
            elif (injection['Type']=='Continuous') or (injection['Type']=='ContinuousLog'):
                self.encounter_contious += 1

            # 根据参数类型进行转换
            if injection['Type']=='Discrete':
                p_tmp = self.convert_categorical(from_x = X[i],  to_list=injection['Range'], p_index=i)
            elif (injection['Type']=='Continuous'):
                p_tmp = self.convert_continuous( from_x = X[i], to_range=injection['Range'], p_index=i)
            elif (injection['Type']=='ContinuousLog'):
                p_tmp = self.convert_continuous_log( from_x = X[i], to_range=injection['Range'], p_index=i)
            parsed.append(p_tmp)
            # 根据 key_path 的长度决定配置覆盖的格式
            if len(injection['key_path']) == 3:
                # 列表型参数（如 fuzzy_controller_param 的某个元素）
                l1,l2,l3 = injection['key_path']
                if f'{l1}-->{l2}' not in conf_override: conf_override[f'{l1}-->{l2}'] = [[None]*injection['list_len']] * self.n_run
                for n in range(self.n_run): conf_override[f'{l1}-->{l2}'][n][l3] = p_tmp

            elif len(injection['key_path']) == 2:
                # 标量型参数
                l1,l2 = injection['key_path']
                if f'{l1}-->{l2}' not in conf_override: conf_override[f'{l1}-->{l2}'] = {}
                conf_override[f'{l1}-->{l2}'] = [p_tmp] * self.n_run

            print(injection)


        self.logger.info(f'input X={X}, parsed {parsed}')



        self.internal_step_cnt += 1
        future_list = self.push_experiments_and_execute(conf_override, batch)
        return X, future_list

    def post_part(self, X, get_score, future_list, batch):
        """
        后置处理：收集实验结果并计算评分

        参数：
            X: 超参数向量
            get_score: 评分函数
            future_list: 远程实验的 future 对象列表
            batch: 批次索引

        返回值：
            res: 归一化后的评分（用于贝叶斯优化器拟合）
        """
        from UTIL.batch_exp import fetch_experiment_conclusion
        conclusion_list = fetch_experiment_conclusion(step=self.internal_step_cnt, future_list=future_list, n_run_mode=self.n_run_mode_withbatch[batch], timeout_hour=self.timeout_hour)
        y_array = get_score(conclusion_list)
        y = np.array(y_array).mean()
        self.logger.info(f'input X={X} | output {y_array}, average {y}')
        res = (y - self.y_offset)
        if self.optimize_direction == 'maximize': res = -res
        else: assert self.optimize_direction == 'minimize'
        return res

    def __init__(self, MasterAutoRLKey, base_conf, device_conf, normalize=False, seed=None, n_run=None):
        """
        初始化贝叶斯优化接口

        参数：
            MasterAutoRLKey: 优化任务的标识键
            base_conf: 基础配置（包含所有超参数定义）
            device_conf: 设备配置（GPU 分配）
            normalize: 是否归一化
            seed: 随机种子
            n_run: 每次评估的重复运行次数
        """
        super().__init__(MasterAutoRLKey)
        self.base_conf = base_conf
        self.device_conf = device_conf
        if self.base_conf["config.py->GlobalConfig"]["max_n_episode"] < 1000:
            input('conf_override["config.py->GlobalConfig-->max_n_episode"] < 1000, confirm?')
        self.internal_step_cnt = 0

        self.n_run = n_run
        self.seed = seed if seed is not None else 0
        self.seed_list = [self.seed + i for i in range(self.n_run)]
        self.note_list = [f'parallel-{i}' for i in range(self.n_run)]

        self.normalize = False
        self.y_offset = 0
        self.optimize_direction = 'maximize' # 'minimize'

    def convert_categorical(self, from_x, to_list, p_index):
        """将连续值转换为离散分类值

        参数：
            from_x: 优化器输出的连续值
            to_list: 离散值的候选列表
            p_index: 参数索引
        """
        assert p_index in self.P_CategoricalDims
        where = np.where(self.P_CategoricalDims==p_index)[0]
        assert len(to_list) == self.P_NumCategoryList[where]
        from_x_ = int(from_x)
        assert from_x_-from_x == 0
        return to_list[from_x_]

    def convert_continuous(self, from_x, to_range, p_index):
        """将归一化连续值映射到实际范围

        参数：
            from_x: [-1, 1] 范围内的归一化值
            to_range: [min, max] 实际范围
            p_index: 参数索引
        """
        assert p_index in self.P_ContinuousDims
        where = np.where(self.P_ContinuousDims==p_index)[0]
        new_range = to_range[1] - to_range[0]
        xx = ((from_x - self.P_ContinuousLowerBound[where]) * new_range / (self.P_ContinuousUpperBound[where] - self.P_ContinuousLowerBound[where])) + to_range[0]
        return float(xx)

    def convert_continuous_log(self, from_x, to_range, p_index):
        """将归一化连续值映射到对数范围（10的幂次）

        参数：
            from_x: [-1, 1] 范围内的归一化值
            to_range: [log10(min), log10(max)] 对数范围
            p_index: 参数索引

        例如：to_range=[-5, -3] 映射到 [1e-5, 1e-3]
        """
        assert p_index in self.P_ContinuousDims
        where = np.where(self.P_ContinuousDims==p_index)[0]
        new_range = to_range[1] - to_range[0]
        xx = ((from_x - self.P_ContinuousLowerBound[where]) * new_range / (self.P_ContinuousUpperBound[where] - self.P_ContinuousLowerBound[where])) + to_range[0]
        return 10**float(xx)

    def clean_profile_folder(self):
        """清理 PROFILE 文件夹中超过2小时的旧实验数据

        将过期的实验数据移动到 TEMP 目录，避免积累过多临时文件。
        """
        import shutil, os, glob, datetime, time
        if os.path.exists('PROFILE'):
            res = glob.glob('PROFILE/*')
            for exp in res:
                input_str = exp # "PROFILE/2023-03-03-09-56-59-Bo_AutoRL"
                # Extract the time substring
                time_str = input_str.split("/")[-1][:19]
                # Parse the time substring using datetime.strptime()
                time_then = datetime.datetime.strptime(time_str, "%Y-%m-%d-%H-%M-%S").timestamp()
                time_now = time.time()
                dt_hour = (time_now - time_then)/3600
                if dt_hour > 2:
                    shutil.copytree(exp, f'TEMP/{time_str}')
                    shutil.rmtree(exp)

    def push_experiments_and_execute(self, conf_override, batch):
        """
        推送实验配置到远程服务器并执行

        参数：
            conf_override: 配置覆盖字典
            batch: 批次索引

        返回值：
            future: 远程执行任务的 future 对象
        """
        # copy the experiments
        import shutil, os
        shutil.copyfile(__file__, os.path.join(os.path.dirname(__file__), 'batch_experiment_backup.py'))
        # run experiments remotely
        from UTIL.batch_exp import run_batch_exp
        print('Execute in server:', self.n_run_mode_withbatch[batch][0])
        future = run_batch_exp(self.sum_note, self.n_run, self.n_run_mode_withbatch[batch], self.base_conf, conf_override, __file__, skip_confirm=True, master_folder='AutoRL', logger=self.logger)
        return future





class AutoRlTask():
    """
    自动 RL 任务主类

    职责：
        1. 加载基础配置和设备配置
        2. 解析配置中的 AutoRL 标记，提取超参数信息
        3. 启动贝叶斯优化循环

    使用示例：
        autorl_task = AutoRlTask(baseconf=base, deviceconf=device)
        autorl_task.begin()
    """
    def __init__(self, baseconf, deviceconf):
        """初始化 AutoRL 任务

        参数：
            baseconf: JSONC 格式的基础配置字符串（含 AutoRL 标记）
            deviceconf: JSONC 格式的设备配置字符串（GPU 分配）
        """
        self.base_conf   = json.loads(baseconf)
        self.device_conf = json.loads(deviceconf)


    def begin(self):
        """启动贝叶斯优化循环

        流程：
            1. 解析命令行参数
            2. 创建贝叶斯优化接口实例
            3. 读取配置中的超参数标记
            4. 启动贝叶斯优化器
        """
        # from THIRDPARTY.casmopolitan.mixed_test_func import *
        import logging, torch, gpytorch
        import argparse
        import time
        from VISUALIZE.mcom import mcom
        from THIRDPARTY.casmopolitan.bo_interface_new import BayesianOptimisation

        MasterAutoRLKey = self.base_conf["AutoRL"]["MasterAutoRLKey"]
        # Set up the objective function
        parser = argparse.ArgumentParser('Run Experiments')
        parser.add_argument('--max_iters', type=int, default=300, help='Maximum number of BO iterations.')
        parser.add_argument('--lamda', type=float, default=1e-6, help='the noise to inject for some problems')
        # parser.add_argument('--ard', action='store_true', help='whether to enable automatic relevance determination')
        parser.add_argument('--ard', action='store_false', help='whether to enable automatic relevance determination')
        parser.add_argument('--random_seed_objective', type=int, default=20, help='The default value of 20 is provided also in COMBO')
        parser.add_argument('-d', '--debug', action='store_true', help='Whether to turn on debugging mode (a lot of output will be generated).')
        parser.add_argument('--no_save', action='store_true', help='If activated, do not save the current run into a log folder.')
        parser.add_argument('-k', '--kernel_type', type=str, default=None, help='specifies the kernel type')
        parser.add_argument('--infer_noise_var', action='store_true')

        args = parser.parse_args()
        args.batch_size = 1
        args.n_trials = 1
        args.seed = self.base_conf["AutoRL"]["master_seed"]
        args.save_path = f'AUTORL/{MasterAutoRLKey}/'
        args.acq = self.base_conf["AutoRL"]["acq"]
        args.n_init = self.base_conf["AutoRL"]["n_init"]
        args.global_bo = self.base_conf["AutoRL"]["global_bo"]
        options = vars(args)
        print(options)
        # Set numpy seed
        np.random.seed(args.seed)
        np.set_printoptions(3, suppress=True)
        torch.cuda.manual_seed(args.seed)


        if args.debug: logging.basicConfig(level=logging.INFO)
        assert args.acq in ['ucb', 'ei', 'thompson'], 'Unknown acquisition function choice ' + str(args.acq)
        # 创建日志记录器
        mcv = mcom(
            path = f'AUTORL/{MasterAutoRLKey}/',
            rapid_flush = True, draw_mode = 'Img',
            image_path = f'AUTORL/{MasterAutoRLKey}/decend.jpg',
            tag = 'BayesianOptimisation')
        mcv.rec_init(color='g')
        self.n_run = self.base_conf["AutoRL"]["n_run_average"]
        # 创建贝叶斯优化接口
        f = HmpBayesianOptimizationInterface(MasterAutoRLKey=MasterAutoRLKey, base_conf=self.base_conf, device_conf=self.device_conf, n_run=self.n_run)
        f.n_run_mode_withbatch =  [[self.base_conf["AutoRL"]["target_server"]]*self.n_run, ]
        f.sum_note = "Bo_AutoRL"
        f.timeout_hour = self.base_conf["AutoRL"]["timeout_hour"]

        # 解析配置中的超参数标记
        self.read_conf(f, self.base_conf)
        # 启动贝叶斯优化
        BayesianOptimisation(0, mcv, args, MasterAutoRLKey=MasterAutoRLKey, interface=f)

    def read_conf(self, f, base_conf):
        """
        解析配置中的 AutoRL 标记，提取超参数信息

        参数：
            f: HmpBayesianOptimizationInterface 实例（将被填充参数信息）
            base_conf: 基础配置字典

        处理逻辑：
            1. 移除 "AutoRL" 键
            2. 遍历所有配置项，查找以 __AutorlDealWithScalar__ 或 __AutorlDealWithList__ 开头的键
            3. 根据参数类型（Discrete/Continuous/ContinuousLog）提取范围信息
            4. 先处理 Discrete 类型，再处理 Continuous 类型（保持顺序）
            5. 填充 f 的 P_ContinuousDims、P_CategoricalDims 等属性
        """
        base_conf.pop("AutoRL")
        f.problem_type = 'categorical'
        self.type_cnt = {'Continuous':0, 'ContinuousLog':0, 'Discrete':0}
        self.inject_info_list = []
        f.P_ContinuousDims = []
        f.P_ContinuousLowerBound = []
        f.P_ContinuousUpperBound = []
        f.P_CategoricalDims = []
        f.P_NumCategoryList = []

        def deal_scalar(opt_item, keys, list_len=None):
            """处理单个超参数项：记录参数信息到 inject_info_list 和 f 的属性中

            参数：
                opt_item: 包含 'Type' 和 'Range' 的字典
                keys: 参数路径（如 (main_key, k) 或 (main_key, k, i)）
                list_len: 如果参数是列表中的一项，记录列表长度
            """
            Type = opt_item['Type']
            self.type_cnt[Type] += 1
            Range = opt_item['Range']
            this_is_n_th_parameter = len(self.inject_info_list)
            self.inject_info_list.append({
                "key_path": keys,
                "Type": Type,
                "Range": Range,
                "list_len": list_len
            })

            if Type == "Continuous":
                # 连续参数：归一化到 [-1, 1] 范围进行优化
                f.P_ContinuousDims.append(this_is_n_th_parameter)
                f.P_ContinuousLowerBound.append(-1)
                f.P_ContinuousUpperBound.append(+1)
                f.problem_type = 'mixed'
            elif Type == "ContinuousLog":
                # 对数连续参数：同样归一化到 [-1, 1]
                f.P_ContinuousDims.append(this_is_n_th_parameter)
                f.P_ContinuousLowerBound.append(-1)
                f.P_ContinuousUpperBound.append(+1)
                f.problem_type = 'mixed'
            elif Type == "Discrete":
                # 离散参数：记录候选类别数
                f.P_CategoricalDims.append(this_is_n_th_parameter)
                f.P_NumCategoryList.append(len(Range))
            return True


        # 第一遍：处理所有 Discrete 类型的参数
        for main_key in base_conf:
            sub_conf = base_conf[main_key]
            for sub_key in list(sub_conf.keys()):
                if sub_key.startswith('__AutorlDealWithScalar__'):
                    k = sub_key.replace('__AutorlDealWithScalar__','')
                    if sub_conf[sub_key]["Type"] in ("Discrete"):
                        opt_item = sub_conf.pop(sub_key)
                        deal_scalar(opt_item, keys=(main_key, k))
                if sub_key.startswith('__AutorlDealWithList__'):
                    k = sub_key.replace('__AutorlDealWithList__','')
                    if sub_conf[sub_key][0]["Type"] in ("Discrete"):
                        opt_list = sub_conf.pop(sub_key)
                        for i, opt_item in enumerate(opt_list):
                            deal_scalar(opt_item, keys=(main_key, k, i), list_len=len(opt_list))

        # 第二遍：处理所有 Continuous 和 ContinuousLog 类型的参数
        for main_key in base_conf:
            sub_conf = base_conf[main_key]
            for sub_key in list(sub_conf.keys()):
                if sub_key.startswith('__AutorlDealWithScalar__'):
                    k = sub_key.replace('__AutorlDealWithScalar__','')
                    if sub_conf[sub_key]["Type"] in ("Continuous", "ContinuousLog"):
                        opt_item = sub_conf.pop(sub_key)
                        deal_scalar(opt_item, keys=(main_key, k))
                if sub_key.startswith('__AutorlDealWithList__'):
                    k = sub_key.replace('__AutorlDealWithList__','')
                    if sub_conf[sub_key][0]["Type"] in ("Continuous", "ContinuousLog"):
                        opt_list = sub_conf.pop(sub_key)
                        for i, opt_item in enumerate(opt_list):
                            deal_scalar(opt_item, keys=(main_key, k, i), list_len=len(opt_list))

        f.inject_info_list = self.inject_info_list
        f.P_ContinuousDims = np.array(f.P_ContinuousDims)
        f.P_ContinuousLowerBound = np.array(f.P_ContinuousLowerBound)
        f.P_ContinuousUpperBound = np.array(f.P_ContinuousUpperBound)
        f.P_CategoricalDims = np.array(f.P_CategoricalDims)
        f.P_NumCategoryList = np.array(f.P_NumCategoryList)

        print('read done')

if __name__ == '__main__':
    """AutoRL 入口：创建任务实例并启动优化"""
    autorl_task = AutoRlTask(baseconf=base, deviceconf=device)
    autorl_task.begin()
