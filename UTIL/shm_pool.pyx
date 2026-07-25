"""
模块名: shm_pool
用途: 基于共享内存的高效并行执行工具（仅 Linux）。
说明: 类似 Ray 的并行执行框架，但针对单机场景进行了共享内存优化：
      1. 使用共享内存（SharedMemory）进行进程间数据传递
      2. 针对 numpy ndarray 做了专门的优化，避免 pickle 大数组
      3. 使用信号量（Semaphore）进行进程间同步
      4. 速度优于 Ray
      使用注意：SHARE_BUF_SIZE 控制共享内存大小，默认为每个进程 10MB。
"""

import time, pickle, platform, setproctitle, numpy, copy, traceback
from multiprocessing import Process, RawValue, Semaphore
from multiprocessing import shared_memory
from .hmp_daemon import kill_process_and_its_children
from ctypes import c_bool, c_uint32
from sys import stdout
SHARE_BUF_SIZE = 10485760  # 10 MB 共享内存缓冲区（用于参数传递）
REGULAR_BUF_SIZE = 500000  # 非 numpy 内容的最大缓冲区大小

# 信号灯状态定义
TRAFFIC_LIGHT_ERROR = 2       # 错误状态
TRAFFIC_LIGHT_CHILD_BUSY = 1  # 子进程忙碌
TRAFFIC_LIGHT_CHILD_FREE = 0  # 子进程空闲

class ChildExitException(Exception):
    """子进程异常退出异常"""
    pass

def print_red(*kw,**kargs):
    """以红色打印"""
    print("\033[1;31m",*kw,"\033[0m",**kargs)

def print_green(*kw,**kargs):
    """以绿色打印"""
    print("\033[1;32m",*kw,"\033[0m",**kargs)

if not stdout.isatty():
    print_green = print_red = print
    
# ----- 共享内存 numpy 优化相关函数 -----

class ndarray_indicator():
    """
    numpy 数组的共享内存指示器。
    
    当 numpy 数组被存入共享内存时，用此类记录其在共享内存中的位置和元信息，
    以便接收方从共享内存中直接读取，避免序列化和反序列化。
    
    关键属性:
        shape: 数组形状
        dtype: 数据类型
        shm_start: 共享内存中的起始位置
        shm_end: 共享内存中的结束位置
        count: 元素个数
    """
    def __init__(self, shape, dtype, shm_start, shm_end):
        self.shape = shape
        self.dtype = dtype
        self.shm_start = shm_start
        self.shm_end = shm_end
        self.count = (self.shm_end-self.shm_start)//self.dtype.itemsize

def convert_ndarray(numpy_ndarray, shm_pointer, shm):
    """
    将 numpy 数组写入共享内存，返回指示器。
    
    参数:
        numpy_ndarray: 要写入的 numpy 数组
        shm_pointer: 共享内存中的写入起始位置
        shm: 共享内存缓冲区
        
    返回:
        (ndarray_indicator, 更新后的 shm_pointer) 元组
    """
    nbyte = numpy_ndarray.nbytes
    shape = numpy_ndarray.shape
    dtype = numpy_ndarray.dtype
    assert shm_pointer+nbyte < SHARE_BUF_SIZE, ('share memory overflow, need at least %d, yet only have %d'%(shm_pointer+nbyte, SHARE_BUF_SIZE))
    shm_array_object = numpy.ndarray(shape, dtype=dtype, buffer=shm[shm_pointer:shm_pointer+nbyte])
    shm_array_object[:] = numpy_ndarray[:]
    NID = ndarray_indicator(shape, dtype, shm_pointer, shm_pointer+nbyte)
    shm_pointer = shm_pointer+nbyte
    return NID, shm_pointer

def deepin(obj, shm, shm_pointer):
    """
    递归遍历数据结构，将其中较大的 numpy 数组提取到共享内存中。
    
    支持嵌套的 list、dict、numpy.ndarray(object) 结构。
    
    参数:
        obj: 待处理的数据结构
        shm: 共享内存缓冲区
        shm_pointer: 当前写入位置
        
    返回:
        更新后的 shm_pointer
    """
    if isinstance(obj, list): iterator_ = enumerate(obj)
    elif isinstance(obj, dict): iterator_ = obj.items()
    elif isinstance(obj, numpy.ndarray) and obj.dtype=='object': iterator_ = enumerate(obj)
    else: 
        assert not isinstance(obj, tuple)
        return shm_pointer
    for k, v in iterator_:
        if isinstance(v, (list,dict)) and len(v)>0:
            shm_pointer = deepin(v, shm, shm_pointer)
        elif isinstance(v, tuple):
            item2 = list(v)
            shm_pointer = deepin(item2, shm, shm_pointer)
            obj[k] = tuple(item2)
        elif isinstance(v, numpy.ndarray) and len(v)>0:
            if v.dtype == 'object':
                shm_pointer = deepin(v, shm, shm_pointer)
            elif v.nbytes < 64:
                pass  # 小数组不优化，直接 pickle
            else:
                NID, shm_pointer = convert_ndarray(v, shm_pointer, shm)
                obj[k] = NID
        else:
            continue
    return shm_pointer

def opti_numpy_object(obj, shm, shm_pointer=REGULAR_BUF_SIZE):
    """
    优化对象中的 numpy 数组：将大数组写入共享内存，用指示器替换。
    
    参数:
        obj: 待处理的对象
        shm: 共享内存缓冲区
        shm_pointer: 写入起始位置（默认从 REGULAR_BUF_SIZE 开始，前面留给 pickle）
        
    返回:
        (处理后的对象, 最终写入位置) 元组
    """
    shm_pointer_terminal = deepin(obj, shm, shm_pointer)
    return obj, shm_pointer_terminal

def reverse_deepin(obj, shm):
    """
    递归遍历数据结构，将 ndarray_indicator 替换为从共享内存中读取的实际数组。
    是 deepin 的逆操作。
    
    参数:
        obj: 包含 ndarray_indicator 的数据结构
        shm: 共享内存缓冲区
    """
    if isinstance(obj, list): iterator_ = enumerate(obj)
    elif isinstance(obj, dict): iterator_ = obj.items()
    elif isinstance(obj, numpy.ndarray) and obj.dtype == 'object': iterator_ = enumerate(obj)
    else: return
    for k, v in iterator_:
        if isinstance(v, (list,dict)) and len(v)>0:
            reverse_deepin(v, shm)
        if isinstance(v, numpy.ndarray) and v.dtype == 'object' and len(v)>0:
            reverse_deepin(v, shm)
        elif isinstance(v, tuple):
            item2 = list(v)
            reverse_deepin(item2, shm)
            obj[k] = tuple(item2)
        elif isinstance(v, ndarray_indicator):
            obj[k] = numpy.frombuffer(shm, dtype=v.dtype, offset=v.shm_start, count=v.count).reshape(v.shape)
    return

def reverse_opti_numpy_object(obj, shm):
    """
    从共享内存中恢复优化前的对象（将指示器替换为实际数组）。
    是 opti_numpy_object 的逆操作。
    
    参数:
        obj: 包含 ndarray_indicator 的对象
        shm: 共享内存缓冲区
        
    返回:
        恢复后的对象
    """
    reverse_deepin(obj, shm)
    return obj

class SuperProc(Process):
    """
    子进程工作器（基于共享内存的高效分布式工作器）。
    
    每个子进程在独立的进程中运行，通过共享内存和信号量与主进程通信。
    支持动态添加目标对象和执行目标方法。
    
    关键属性:
        shared_memory: 共享内存句柄
        shared_memory_io_buffer: 共享内存 IO 缓冲区
        shared_memory_traffic_light: 信号灯（表示子进程状态）
        sem_push: 推送信号量（主进程通知子进程有新任务）
        sem_pull: 拉取信号量（子进程通知主进程任务完成）
        target_tracker: 已添加的目标名称列表
    """
    def __init__(self, index, smib, smiobli, smtl, buf_size_limit, base_seed, sem_push, sem_pull):
        super(SuperProc, self).__init__()
        self.shared_memory = smib
        self.shared_memory_io_buffer = smib.buf
        self.shared_memory_io_buffer_len_indicator = smiobli
        self.shared_memory_traffic_light = smtl
        self.buf_size_limit = buf_size_limit
        self.local_seed = index + base_seed
        self.index = index
        self.sem_push = sem_push
        self.sem_pull = sem_pull
        self.target_tracker = []
        
    def __del__(self):
        """析构时关闭共享内存并清理子进程"""
        if hasattr(self,'_deleted_'): return
        else: self._deleted_ = True
        self.shared_memory.close()
        for target_name in self.target_tracker: 
            setattr(self, target_name, None)    # 通过清空引用来触发 GC
        try: kill_process_and_its_children(self)
        except Exception as e: print_red('[shm_pool]: error occur when kill_process_and_its_children:\n', e)

    def automatic_generation(self, name, gen_fn, *arg):
        """在进程上动态创建并初始化指定名称的属性"""
        setattr(self, name, gen_fn(*arg))

    def add_targets(self, new_tarprepare_args):
        """
        批量添加目标对象。
        
        参数:
            new_tarprepare_args: 目标参数列表，每项为 (name, gen_fn, arg) 元组
        """
        for new_target_arg in new_tarprepare_args:
            name, gen_fn, arg = new_target_arg
            if name not in self.target_tracker: self.target_tracker.append(name)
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
            if dowhat == 'None':
                continue
            if arg is None:              
                res = getattr(getattr(self, name), dowhat)()
            elif isinstance(arg, tuple): 
                res = getattr(getattr(self, name), dowhat)(*arg)
            else:                        
                res = getattr(getattr(self, name), dowhat)(arg)
            res_list[i] = res
        return res_list

    def run(self):
        """子进程主循环：等待信号量，接收任务，执行并返回结果"""
        import numpy; numpy.random.seed(self.local_seed)
        setproctitle.setproctitle('HmapShmPoolWorker_%d'%self.index)
        try:
            while True:
                recv_args = self._recv_squence()  # 阻塞等待任务
                if not isinstance(recv_args, list):
                    if recv_args == 0: 
                        self._set_done()
                        self.add_targets(self._recv_squence())  # 添加新目标
                        self._set_done()
                    elif recv_args == -1:
                        self._set_done()  # 终止信号
                        break
                    else:
                        assert False, "unknown command"
                    continue
                else:
                    result = self.execute_target(recv_args)  # 执行任务
                    self._send_squence(result)  # 返回结果
        except KeyboardInterrupt:
            self._demand_exit()
            self.__del__()
        except:
            print_red(traceback.format_exc(), flush=True)
            self._demand_exit()
        self.__del__()

    def _demand_exit(self):
        """异常退出时设置错误标志"""
        self.shared_memory_traffic_light.value = TRAFFIC_LIGHT_ERROR
        self.sem_pull.release()

    def _recv_squence(self):
        """从共享内存接收任务（阻塞等待）"""
        self.sem_push.acquire()
        assert self.shared_memory_traffic_light.value == TRAFFIC_LIGHT_CHILD_BUSY
        bufLen = self.shared_memory_io_buffer_len_indicator.value
        recv_args = pickle.loads(self.shared_memory_io_buffer[:bufLen])
        recv_args = reverse_opti_numpy_object(recv_args, shm=self.shared_memory_io_buffer)
        return recv_args

    def _send_squence(self, send_obj):
        """将执行结果写入共享内存并通知主进程"""
        assert self.shared_memory_traffic_light.value == TRAFFIC_LIGHT_CHILD_BUSY
        send_obj, _ = opti_numpy_object(send_obj, shm=self.shared_memory_io_buffer)
        picked_obj = pickle.dumps(send_obj, protocol=pickle.HIGHEST_PROTOCOL)
        lenOfObj = len(picked_obj)
        assert lenOfObj <= REGULAR_BUF_SIZE, ('The non-numpy content size > 0.5MB, please check!', lenOfObj)
        self.shared_memory_io_buffer_len_indicator.value = lenOfObj
        self.shared_memory_io_buffer[:lenOfObj] = picked_obj
        self.shared_memory_traffic_light.value = TRAFFIC_LIGHT_CHILD_FREE  # 标记任务完成
        self.sem_pull.release()

    def _set_done(self):
        """设置完成标志"""
        self.shared_memory_traffic_light.value = TRAFFIC_LIGHT_CHILD_FREE
        self.sem_pull.release()

class SmartPool(object):
    """
    智能进程池（主进程协调器）。
    
    管理一组基于共享内存的子进程工作器，提供添加目标对象和
    执行方法调用的接口。是并行环境执行的核心组件。
    
    关键属性:
        proc_num: 进程数量
        task_fold: 每个进程的任务折叠数
        shared_memory_io_buffer_handle: 共享内存句柄列表
        semaphore_push: 推送信号量列表（每个子进程一个）
        semaphore_pull: 拉取信号量（所有子进程共享一个）
        proc_pool: 子进程列表
    """
    def __init__(self, proc_num, fold, base_seed=None):
        """
        初始化进程池，创建共享内存和子进程。
        
        参数:
            proc_num: 进程数量
            fold: 每个进程的任务折叠数
            base_seed: 基础随机种子
        """
        self.proc_num = proc_num
        self.task_fold = fold
        self.base_seed = int(numpy.random.rand()*1e5) if base_seed is None else base_seed
        self.buf_size_limit = SHARE_BUF_SIZE
        print_green('Linux multi-env using share memory')
        setproctitle.setproctitle('HmapRootProcess')
        self.shared_memory_io_buffer_handle = [shared_memory.SharedMemory(create=True, size=SHARE_BUF_SIZE) for _ in range(proc_num)]
        self.shared_memory_io_buffer_len_indicator = [RawValue(c_uint32, 0) for _ in range(proc_num)]
        self.shared_memory_traffic_light = [RawValue(c_uint32, False) for _ in range(proc_num)]
        self.last_time_response_handled = [True for _ in range(proc_num)]
        self.semaphore_push = [Semaphore(value=0) for _ in range(proc_num)]
        self.semaphore_pull = Semaphore(value=0)
        self.proc_pool = [SuperProc(cnt, smib, smiobli, smtl, SHARE_BUF_SIZE, self.base_seed, 
                                    sem_push, self.semaphore_pull)
                            for cnt, smib, smiobli, smtl, sem_push in 
                            zip(range(proc_num),
                                self.shared_memory_io_buffer_handle, self.shared_memory_io_buffer_len_indicator, 
                                self.shared_memory_traffic_light, self.semaphore_push
                            )]
        self.shared_memory_io_buffer = [shm.buf for shm in self.shared_memory_io_buffer_handle]
        self.t_profile = 0
        for proc in self.proc_pool:
            proc.start()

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
        # 发送命令通知所有工作器准备添加新目标
        for j in range(self.proc_num):
            self._send_squence(send_obj=0, target_proc=j)
        self.notify_all_children()
        for j in range(self.proc_num): self._wait_done(j)

        for j in range(self.proc_num):
            tuple_list_to_be_send = []
            for i in range(self.task_fold):
                name_fold = name + str(i)
                args = None if args_list is None else args_list[i + j*self.task_fold]
                if lam_list is not None: lam = lam_list[i + j*self.task_fold]
                tuple_list_to_be_send.append((name_fold, lam, args))
            self._send_squence(send_obj=tuple_list_to_be_send, target_proc=j)
        self.notify_all_children()
        for j in range(self.proc_num): self._wait_done(j)

    def exec_target(self, name, dowhat, args_list = None, index_list = None, ensure_safe = False):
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
            ensure_safe: 是否确保共享内存操作安全
            
        返回:
            执行结果列表
        """
        if index_list is not None:
            for j in range(self.proc_num):
                tuple_list_to_be_send = []
                for i in range(self.task_fold):
                    n_thread = i + j*self.task_fold
                    name_fold = name + str(i)
                    if n_thread in index_list:
                        args = None if args_list is None else args_list[index_list.index(n_thread)]
                        tuple_list_to_be_send.append((name_fold, dowhat, args))
                    else:
                        tuple_list_to_be_send.append((name_fold, 'None', 'None'))
                self._send_squence(send_obj=tuple_list_to_be_send, target_proc=j, ensure_safe=ensure_safe)
                self.semaphore_push[j].release()
        else:
            for j in range(self.proc_num):
                tuple_list_to_be_send = []
                for i in range(self.task_fold):
                    name_fold = name + str(i)
                    args = None if args_list is None else args_list[i + j*self.task_fold]
                    tuple_list_to_be_send.append((name_fold, dowhat, args))
                self._send_squence(send_obj=tuple_list_to_be_send, target_proc=j, ensure_safe=ensure_safe)
                self.semaphore_push[j].release()
        res_sort = self._recv_squence_all()
        return res_sort

    def _send_squence(self, send_obj, target_proc, ensure_safe=False):
        """
        底层发送：将任务写入共享内存。
        
        参数:
            send_obj: 要发送的对象
            target_proc: 目标进程索引
            ensure_safe: 是否确保安全（在需要时恢复对象）
        """
        assert self.last_time_response_handled[target_proc] == True
        send_obj, shm_pointer = opti_numpy_object(send_obj, shm=self.shared_memory_io_buffer[target_proc])
        picked_obj = pickle.dumps(send_obj, protocol=pickle.HIGHEST_PROTOCOL)
        lenOfObj = len(picked_obj)
        assert lenOfObj <= REGULAR_BUF_SIZE, ('The non-numpy content size > 0.5MB, please check!', lenOfObj)
        self.shared_memory_io_buffer_len_indicator[target_proc].value = lenOfObj
        self.shared_memory_io_buffer[target_proc][:lenOfObj] = picked_obj
        self.last_time_response_handled[target_proc] = False
        if ensure_safe and shm_pointer != REGULAR_BUF_SIZE:
            send_obj = reverse_opti_numpy_object(send_obj, shm=self.shared_memory_io_buffer[target_proc])
        self.shared_memory_traffic_light[target_proc].value = TRAFFIC_LIGHT_CHILD_BUSY

    def _recv_squence_all(self):
        """
        底层接收：从所有子进程收集结果。
        
        使用信号量等待所有子进程完成，然后从共享内存读取结果。
        
        返回:
            所有子进程的结果列表
        """
        res_sort  = [None] * (self.proc_num*self.task_fold)
        not_ready = [True] * self.proc_num
        n_acq = 0
        ready_n = 0
        while True:
            self.semaphore_pull.acquire()
            n_acq += 1
            for target_proc, not_r in enumerate(not_ready):
                if not not_r: continue
                if self.shared_memory_traffic_light[target_proc].value == TRAFFIC_LIGHT_CHILD_BUSY: continue
                if self.shared_memory_traffic_light[target_proc].value == TRAFFIC_LIGHT_ERROR: raise ChildExitException
                bufLen = self.shared_memory_io_buffer_len_indicator[target_proc].value
                recv_obj = pickle.loads(self.shared_memory_io_buffer[target_proc][:bufLen])
                recv_obj = reverse_opti_numpy_object(recv_obj, shm=self.shared_memory_io_buffer[target_proc])
                self.last_time_response_handled[target_proc] = True
                res_sort[target_proc*self.task_fold: (target_proc+1)*self.task_fold] = recv_obj
                not_ready[target_proc] = False
                ready_n += 1
            if ready_n == self.proc_num:
                break
        for _ in range(self.proc_num-n_acq):
            self.semaphore_pull.acquire()  # 清理多余的信号量
        return res_sort

    def _wait_done(self, target_proc):
        """等待指定子进程完成（仅用于 add_target）"""
        self.semaphore_pull.acquire()
        if self.shared_memory_traffic_light[target_proc].value == TRAFFIC_LIGHT_ERROR: raise ChildExitException
        self.last_time_response_handled[target_proc] = True

    def notify_all_children(self):
        """通知所有子进程有新的任务到达"""
        for j in range(self.proc_num): 
            self.semaphore_push[j].release()

    def party_over(self):
        """结束所有子进程"""
        self.__del__()

    def __del__(self):
        """析构时发送终止命令并清理所有共享内存和子进程"""
        if hasattr(self, 'terminated'): 
            return
            
        print_green('[shm_pool]: executing superpool del')
        try:
            for i in range(self.proc_num): self._send_squence(send_obj=-1, target_proc=i)
            self.notify_all_children()
        except: pass

        for shm in self.shared_memory_io_buffer_handle:
            try: shm.close(); shm.unlink()
            except: pass

        N_SEC_WAIT = 2
        for i in range(N_SEC_WAIT):
            print_red('[shm_pool]: terminate in %d'%(N_SEC_WAIT-i));time.sleep(1)

        for proc in self.proc_pool: 
            try: kill_process_and_its_children(proc)
            except Exception as e: pass

        print_green('[shm_pool]: __del__ finish')
        self.terminated = True

# 为兼容 Windows，重定向到基于 Pipe 的解决方案
if not platform.system()=="Linux":  
    from UTIL.win_pool import SmartPool
