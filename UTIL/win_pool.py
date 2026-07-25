"""
模块名: win_pool
用途: Windows/Linux 通用的进程池实现（基于 Pipe）。
说明: 基于 multiprocessing.Pipe 实现的跨平台并行执行工具。
      相比 shm_pool（仅 Linux），此方案效率略低但兼容 Windows。
      使用 Pipe 进行进程间通信，支持添加目标对象和执行方法调用。
"""

import numpy as np
import time, psutil, platform, copy, multiprocessing
from multiprocessing import Pipe
from config import GlobalConfig
from .hmp_daemon import kill_process_and_its_children
from sys import stdout

def print_red(*kw,**kargs):
    """以红色打印"""
    print("\033[1;31m",*kw,"\033[0m",**kargs)

def print_green(*kw,**kargs):
    """以绿色打印"""
    print("\033[1;32m",*kw,"\033[0m",**kargs)

if not stdout.isatty():
    print_green = print_red = print

def child_process_load_config(machine_info):
    """
    子进程加载配置的函数（Windows 下必需）。
    由于 Windows 不支持 fork，子进程需要重新加载配置。
    
    参数:
        machine_info: 主进程的机器信息（需要与主进程保持一致）
    """
    from UTIL.config_args import prepare_args
    prepare_args(vb=False)
    GlobalConfig.machine_info = machine_info
    pass

class SuperProc(multiprocessing.Process):
    """
    子进程工作器。
    
    通过 Pipe 与主进程通信，接收命令并执行目标对象的方法。
    支持添加新目标和执行已有目标的方法。
    
    关键属性:
        p: 主通信 Pipe
        pH: 辅助通信 Pipe（用于添加目标）
        local_seed: 本地随机种子
        index: 进程索引
    """
    def __init__(self, pipe, pipeHelp, index, base_seed, machine_info):
        """
        初始化子进程工作器。
        
        参数:
            pipe: 主通信 Pipe
            pipeHelp: 辅助通信 Pipe
            index: 进程索引
            base_seed: 基础随机种子
            machine_info: 机器信息
        """
        super(SuperProc, self).__init__()
        self.p = pipe
        self.pH = pipeHelp
        self.local_seed = index + base_seed
        self.index = index
        self.machine_info = machine_info
        
    def automatic_generation(self, name, gen_fn, *arg):
        """在进程上动态创建并初始化指定名称的属性"""
        setattr(self, name, gen_fn(*arg))

    def automatic_execution(self, name, dowhat, *arg):
        """执行进程上指定属性的指定方法"""
        return getattr(getattr(self, name), dowhat)(*arg)

    def add_targets(self, new_target_args):
        """
        批量添加目标对象。
        
        参数:
            new_target_args: 目标参数列表，每项为 (name, gen_fn, arg) 元组
        """
        for new_target_arg in new_target_args:
            name, gen_fn, arg = new_target_arg
            if arg is None:
                self.automatic_generation(name, gen_fn)
            elif isinstance(arg, tuple):
                self.automatic_generation(name, gen_fn, *arg)
            else:
                self.automatic_generation(name, gen_fn, arg)

    def execute_target(self, recv_args):
        """
        批量执行目标方法。
        
        参数:
            recv_args: 执行参数列表，每项为 (name, dowhat, arg) 元组
            
        返回:
            执行结果列表
        """
        res_list = [None] * len(recv_args)
        for i, recv_arg in enumerate(recv_args):
            name, dowhat, arg = recv_arg
            if arg is None:
                res = self.automatic_execution(name, dowhat)
            elif isinstance(arg, tuple):
                res = self.automatic_execution(name, dowhat, *arg)
            else:
                res = self.automatic_execution(name, dowhat, arg)
            res_list[i] = res
        return res_list

    def run(self):
        """
        子进程主循环。
        持续从 Pipe 接收命令并执行，支持添加目标、执行方法、退出等命令。
        """
        import numpy
        numpy.random.seed(self.local_seed)
        # Windows 不支持 fork，需要为子进程重新加载配置
        if not platform.system()=="Linux":  
            child_process_load_config(self.machine_info)
        print('[win_pool]: process worker %d started'%self.index)
        try:
            while True:
                recv_args = self.p.recv()
                if not isinstance(recv_args, list):
                    if recv_args == 0:
                        self.add_targets(self.pH.recv())  # 切换到辅助通道添加目标
                    elif recv_args == -1:
                        print('Parallel worker exit')
                        break  # 终止信号
                    else:
                        assert False
                    continue
                result = self.execute_target(recv_args)
                self.p.send(result)  # 返回结果
        except KeyboardInterrupt:
            self.__del__()
        self.__del__()

    def __del__(self):
        """析构时关闭 Pipe 并清理子进程"""
        self.p.close()
        self.pH.close()
        kill_process_and_its_children(psutil.Process())


class SmartPool(object):
    """
    智能进程池（主进程协调器）。
    
    管理一组子进程工作器，提供添加目标对象和执行方法调用的接口。
    支持按索引选择性地执行特定任务。
    
    关键属性:
        proc_num: 进程数量
        task_fold: 每个进程的任务折叠数（任务分配粒度）
        thisSide: 主进程端的 Pipe 列表
        proc_pool: 子进程列表
    """
    def __init__(self, proc_num, fold, base_seed=None):
        """
        初始化进程池。
        
        参数:
            proc_num: 进程数量
            fold: 每个进程的任务折叠数
            base_seed: 基础随机种子（默认为随机生成）
        """
        self.proc_num = proc_num
        self.task_fold = fold
        self.thisSide, self.thatSide = zip(*[Pipe() for _ in range(proc_num)])
        self.thisSideHelp, self.thatSideHelp = zip(*[Pipe() for _ in range(proc_num)])
        self.base_seed = int(np.random.rand()*1e5) if base_seed is None else base_seed
        print('[win_pool]: SmartPool base rand seed', self.base_seed)
        self.proc_pool = [SuperProc(pipe=p, pipeHelp=pH, index=cnt, base_seed=self.base_seed, machine_info=GlobalConfig.machine_info)
                          for p, pH, cnt in zip(self.thatSide, self.thatSideHelp, range(proc_num))]
        for proc in self.proc_pool:
            proc.daemon = False
            proc.start()
            time.sleep(0.001)
        # 关闭子进程端的 Pipe 副本（避免引用计数问题）
        for i in range(proc_num):
            self.thatSide[i].close()
            self.thatSideHelp[i].close()

    def add_target(self, name, lam, args_list=None):
        """
        在所有子进程中添加目标对象。
        
        参数:
            name: 目标名称
            lam: 目标类的构造函数（或构造函数列表）
            args_list: 参数列表（按进程和 fold 分配）
        """
        lam_list = None
        if isinstance(lam, list): lam_list = lam
        for j in range(self.proc_num):
            tuple_list_to_be_send = []
            for i in range(self.task_fold):
                name_fold = name + str(i)
                args = None if args_list is None else args_list[i + j*self.task_fold]
                if lam_list is not None: lam = lam_list[i + j*self.task_fold]
                tuple_list_to_be_send.append((name_fold, lam, args))
            self.thisSide[j].send(0)    # 切换到辅助通道
            self.thisSideHelp[j].send(tuple_list_to_be_send)

    def exec_target(self, name, dowhat, args_list = None, index_list = None):
        """
        在子进程中执行目标方法。
        
        支持两种模式：
        - index_list=None：在所有子进程中执行所有 fold
        - index_list 指定：仅执行指定索引的任务
        
        参数:
            name: 目标名称
            dowhat: 要执行的方法名
            args_list: 参数列表
            index_list: 可选，指定要执行的任务索引列表
            
        返回:
            执行结果列表
        """
        if index_list is None:
            # 在所有子进程中执行所有 fold
            for j in range(self.proc_num):
                tuple_list_to_be_send = []
                for i in range(self.task_fold):
                    name_fold = name + str(i)
                    args = None if args_list is None else args_list[i + j*self.task_fold]
                    tuple_list_to_be_send.append((name_fold, dowhat, args))
                self.thisSide[j].send(tuple_list_to_be_send)
            res_sort = []
            for j in range(self.proc_num):
                res_sort.extend(self.thisSide[j].recv())
            return res_sort
        else:
            # 仅执行指定索引的任务
            tuple_List_List = [[None for _ in range(self.task_fold)] for _ in range(self.proc_num)]
            do_task_flag = [False for _ in range(self.proc_num)]
            do_task_fold = [[] for _ in range(self.proc_num)]
            result_recv_List_List = [[None for _ in range(self.task_fold)] for _ in range(self.proc_num)]
            
            # 根据索引分配任务
            for i, index in enumerate(index_list):
                which_proc = index // self.task_fold
                which_fold = index % self.task_fold
                name_fold = name + str(which_fold)
                args = None if args_list is None else args_list[i]
                tuple_List_List[which_proc][which_fold] = (name_fold, dowhat, args)
                do_task_flag[which_proc] = True
                
            # 发送任务
            for which_proc in range(self.proc_num):
                tuple_send_buffer = []
                for which_fold, item in enumerate(tuple_List_List[which_proc]):
                    if item is None: continue
                    tuple_send_buffer.append(item)
                    do_task_fold[which_proc].append(which_fold)
                if do_task_flag[which_proc]:
                    assert len(tuple_send_buffer) > 0
                    self.thisSide[which_proc].send(tuple_send_buffer)

            # 接收结果
            for which_proc in range(self.proc_num):
                if not do_task_flag[which_proc]:
                    continue
                recv_tmp = self.thisSide[which_proc].recv()
                for index, recv_item in enumerate(recv_tmp):
                    which_fold = do_task_fold[which_proc][index]
                    result_recv_List_List[which_proc][which_fold] = recv_item

            # 按原始索引排序结果
            res_sort = [None] * len(index_list)
            for i, index in enumerate(index_list):
                which_proc = index // self.task_fold
                which_fold = index % self.task_fold
                res_sort[i] = result_recv_List_List[which_proc][which_fold]
            return res_sort

    def party_over(self):
        """结束所有子进程"""
        self.__del__()

    def __del__(self):
        """析构时发送退出命令并清理所有子进程"""
        if hasattr(self, 'terminated'): 
            return
            
        print('[win_pool]: executing superpool del')
        print('[win_pool]: Sending exit command to workers ...')
        try:
            for i in range(self.proc_num):
                self.thisSide[i].send(-1)    # 发送终止信号
            self.terminated = True
        except: pass

        print('[win_pool]: Closing pipe ...')
        for i in range(self.proc_num):
            try:
                self.thisSide[i].close()
                self.thisSideHelp[i].close()
            except: pass

        N_SEC_WAIT = 2
        for i in range(N_SEC_WAIT):
            print_red('[win_pool]: terminate in %d, please wait for a clean up'%(N_SEC_WAIT-i));time.sleep(1)

        # 杀死所有子进程及其孙进程
        for proc in self.proc_pool: 
            try: 
                kill_process_and_its_children(proc)
            except Exception as e: 
                pass

        print_green('[shm_pool]: __del__ finish')
        self.terminated = True
