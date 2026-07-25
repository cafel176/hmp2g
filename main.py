# This Python file uses the following encoding: utf-8
"""
    Author: Fu Qingxu,CASIA
    Description: HMP 系统的程序入口文件，负责整个训练流程的启动和初始化
    本文件主要功能：
        1. 配置解析 (Config-Parsing)
        2. 多进程初始化 (Multiprocess-Initilization)
        3. GPU 自动选择 (GPU-Selection)
        4. 随机种子设置 (Seed-Setting)
    相关模块导航：
        处理并行环境             -->   task_runner.py & shm_env.py
        连接多团队与多种算法     -->   multi_team.py
        添加新环境               -->   MISSION.env_router.py
        添加新算法               -->   ALGORITHM.example_foundation.py
        通过 py 文件配置         -->   config.py
        通过 json 配置           -->   xx.json
        彩色打印                 -->   colorful.py
        自动 pip 部署器          -->   pip_find_missing.py
        高效并行执行             -->   shm_pool.pyx
        自动 GPU 选择            -->   auto_gpu.py
        hmap 日志/绘图桥接       -->   mcom.py & mcom_rec.py
        批量实验执行器           -->   mprofile.py
"""
import os, atexit, platform

def SET_NUM_THREADS(internal_threads):
    """限制所有底层数学库的线程数，避免多进程环境下线程数过多导致性能下降"""
    os.environ['NUM_THREADS'] = str(internal_threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(internal_threads)
    os.environ['MKL_NUM_THREADS'] = str(internal_threads)
    os.environ['OMP_NUM_THREADS'] = str(internal_threads)
SET_NUM_THREADS(1)

# do NOT edit this func
def pytorch_gpu_init(cfg):
    """
    PyTorch GPU 初始化函数
    功能：设置随机种子、选择 GPU 设备、配置显存使用
    参数：
        cfg: GlobalConfig 配置对象，包含 seed、device、gpu_party、gpu_fraction 等配置项
    步骤：
        1. 设置 PyTorch 线程数和随机种子
        2. 如果设备为 'cpu' 则跳过 GPU 相关配置
        3. 如果设备为 'cuda' 则自动选择 GPU
        4. 如果指定了具体 GPU（如 'cuda:0'）则手动绑定
        5. 支持 GPU 分区 (gpu_party) 和显存比例限制 (gpu_fraction)
    """
    import torch
    from UTIL.auto_gpu import sel_gpu
    torch.set_num_threads(int(os.environ['NUM_THREADS']))
    seed = cfg.seed; device = cfg.device
    torch.manual_seed(seed)
    torch.set_printoptions(precision=4, sci_mode=False)
    # e.g. device='cpu'
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
    if not 'cuda' in device: return
    if device == 'cuda': 
        # 自动选择最空闲的 GPU
        gpu_index = sel_gpu().auto_choice()
    else: # e.g. device='cuda:0'
        # 解析用户指定的 GPU 索引（支持多 GPU 逗号分隔格式）
        gpu_index = int(device.split(':')[-1]) if ',' not in device else device.split(':')[-1]
        # parse gpu_party, e.g. cuda-1#2
        if cfg.gpu_party.startswith('#'): 
            cfg.gpu_party = f"{cfg.device.replace(':', '-')}{cfg.gpu_party}"
        cfg.manual_gpu_ctl = True
        if cfg.gpu_fraction!=1: torch.cuda.set_per_process_memory_fraction(cfg.gpu_fraction, gpu_index)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_index)
    cfg.device = 'cuda' if ',' not in device else device # remove ':x', the selected gpu is cuda:0 from now on
    torch.cuda.manual_seed(seed)
    if cfg.use_float64:
        torch.set_default_dtype(torch.float64)


def register_daemon(cfg):
    """注册后台守护进程，用于周期性任务（如心跳检测、资源监控等）"""
    from UTIL.hmp_daemon import start_periodic_daemon
    start_periodic_daemon(cfg)


if __name__ == '__main__':
    """主程序入口：配置加载 -> 进程池创建 -> GPU初始化 -> Runner启动 -> 实验结束收尾"""
    import numpy
    import pyximport; pyximport.install(build_dir='./TEMP/build/', inplace=True, language_level=3, setup_args={'include_dirs': numpy.get_include()})
    from UTIL.colorful import *
    from UTIL.config_args import prepare_args
    from UTIL.shm_pool import SmartPool
    # 步骤1：解析命令行参数和 JSONC 配置，生成 GlobalConfig 对象
    cfg = prepare_args()
    register_daemon(cfg)

    # Set numpy seed
    numpy.random.seed(cfg.seed)
    numpy.set_printoptions(3, suppress=True)

    # Get mem-sharing process pool
    # 步骤2：创建共享内存进程池，fold 表示每个进程处理的环境数
    assert cfg.num_threads % cfg.fold == 0, ('Use n process to run n*m parallel threads!')
    smart_pool = SmartPool(fold=cfg.fold, proc_num=cfg.num_threads // cfg.fold, base_seed=cfg.seed)
    atexit.register(smart_pool.party_over)  # failsafe, handles shm leak

    # Pytorch has to be init AFTER the process pool starts, set pytorch seed
    # 步骤3：PyTorch 必须在进程池启动后再初始化，避免 CUDA 上下文冲突
    pytorch_gpu_init(cfg=cfg)

    # Prepare everything else
    # 步骤4：创建 Runner 实例并启动主训练循环
    from task_runner import Runner
    runner = Runner(process_pool=smart_pool)
    # GO! GO! GO!
    runner.run() 
    runner.conclude_experiment()

    # DONE!
    print绿('--- All jobs finished ---')
    smart_pool.party_over()

elif platform.system()!="Linux":
    # Linux uses fork for multi-processing, but Windows does not, reload config for Windows
    from UTIL.config_args import prepare_args
    cfg = prepare_args(vb=False)
