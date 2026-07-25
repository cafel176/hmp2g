"""
模块名: gpu_share
用途: GPU 共享管理模块，支持多进程间共享同一 GPU 显存。
说明: 通过文件锁和 Unix Socket 通信实现多进程间的 GPU 显存共享。
      使用 GpuHolder 与 GPU_Eater 守护进程通信控制显存占用/释放，
      使用 GpuShareUnit 作为上下文管理器管理 GPU 锁的获取和释放。
"""

import platform, os, torch, uuid, time, psutil, json, random
from UTIL.network import UnixTcpClientP2P, UnixTcpServerP2P
from atexit import register
from .file_lock import FileLock

def pid_exist(pid_str):
    """检查 PID 是否存在"""
    pid = int(pid_str)
    return psutil.pid_exists(pid)

def read_json(fp):
    """
    读取 JSON 文件，如果文件不存在或内容为空则返回空字典。
    
    参数:
        fp: 文件路径
        
    返回:
        JSON 解析后的字典
    """
    if not os.path.exists(fp):
        with open(fp, "w") as f:
            pass
    try:
        with open(fp, "r+") as f: 
            json_data = json.load(f)
    except:
        json_data = {}
    return json_data

def write_json(fp, buf):
    """
    写入 JSON 文件。
    
    参数:
        fp: 文件路径
        buf: 待写入的数据
    """
    with open(fp, "w") as f:
        json.dump(buf, fp=f)
    return

def create_eater(unix_path):
    """
    创建 GPU_Eater 守护进程。
    
    参数:
        unix_path: Unix Socket 路径
    """
    from .gpu_eater import GPU_Eater
    proc = GPU_Eater(unix_path)
    proc.daemon = True
    proc.start()

class GpuHolder():
    """
    GPU 持有者客户端。
    
    通过 Unix Socket 与 GPU_Eater 守护进程通信，控制 GPU 显存的
    占用和释放。提供 need_gpu() 和 giveup_gpu() 接口。
    
    关键属性:
        client: Unix Socket 客户端
    """
    def __init__(self, device) -> None:
        """
        初始化 GPU 持有者。
        
        参数:
            device: GPU 分区标识（如 'cuda0_party0'）
        """
        unix_path = os.path.expanduser(f'~/HmapTemp/GpuLock/GpuEater_{device}')
        try:
            # 尝试连接已存在的 GpuHolder
            self.client = UnixTcpClientP2P(unix_path, obj='str')
            success = self.client.send_and_wait_reply('link')
            print('already have a GpuHolder online')
        except:
            assert False
            # 以下为创建新 GpuHolder 的代码（当前被断言阻止）
            print('creating GpuHolder')
            create_eater(unix_path)
            time.sleep(3)
            print('creating Finished')
            self.client = UnixTcpClientP2P(unix_path, obj='str')
            success = self.client.send_and_wait_reply('link')
        assert success == 'success'

    def __del__(self):
        """析构时发送离线通知"""
        if self.client is not None:
            self.client.send_and_wait_reply('offline')
            self.client.__del__()

    def need_gpu(self):
        """请求 GPU 显存释放"""
        ok = self.client.send_and_wait_reply('need_gpu')
        assert ok == 'ok'
    
    def giveup_gpu(self):
        """通知放弃 GPU 显存"""
        ok = self.client.send_and_wait_reply('giveup_gpu')
        assert ok == 'ok'

class GpuShareUnit():
    """
    GPU 共享单元。
    
    作为上下文管理器使用，通过文件锁机制实现多进程间对同一 GPU 的
    共享访问。进程在获取 GPU 锁时注册自身 PID，释放时注销。
    支持通过 GpuHolder 与 GPU_Eater 守护进程协调显存占用。
    
    关键属性:
        device: GPU 设备标识
        gpu_party: GPU 分区标识
        lock_path: 锁文件路径
        gpu_lock: 文件锁对象
        n_gpu_process_online: 当前在线共享此 GPU 的进程数
    """
    flesh = True  # 控制 PID 列表刷新标志
    
    def __init__(self, which_gpu, lock_path=None, manual_gpu_ctl=True, gpu_party='', gpu_ensure_safe=False):
        """
        初始化 GPU 共享单元。
        
        参数:
            which_gpu: GPU 设备索引
            lock_path: 锁文件路径（默认为 ~/HmapTemp/GpuLock）
            manual_gpu_ctl: 是否手动控制 GPU 锁
            gpu_party: GPU 分区标识（如 'cuda0_party0'）
            gpu_ensure_safe: 是否确保 GPU 安全（需要 GPU_Eater 守护进程）
        """
        self.device = which_gpu
        self.manual_gpu_ctl = True
        self.lock_path=lock_path
        self.gpu_party = gpu_party
        if self.gpu_party.startswith('#'):
            raise RuntimeError
        self.gpu_lock = None
        self.ensure_gpu_safe = gpu_ensure_safe
        self.pid_str = str(os.getpid())
        self.n_gpu_process_online = 1
        if self.ensure_gpu_safe:
            assert 'party0' in self.gpu_party; assert 'cuda' in self.gpu_party
            self.gpu_eater = GpuHolder(device=self.gpu_party)
        if gpu_party == 'off':
            self.manual_gpu_ctl = False
        if self.lock_path is None: 
            self.lock_path = os.path.expanduser('~/HmapTemp/GpuLock')
        if not os.path.exists(self.lock_path): 
            os.makedirs(self.lock_path)
        # GPU 分区注册文件路径
        self.register_file = self.lock_path+'/lock_gpu_%s_%s.json'%(self.device, self.gpu_party)
        register(self.__del__)
        
    def __del__(self):
        """析构时注销 PID 并释放文件锁"""
        if hasattr(self,'_deleted_'): 
            return
        else: 
            self._deleted_ = True     # 防止重复退出

        try:
            with FileLock(self.register_file+'.lock'):
                self.unregister_pid()
        except:
            pass

        try: self.gpu_lock.__exit__(None,None,None)
        except:pass

    def __enter__(self):
        """进入上下文：获取 GPU 锁"""
        self.get_gpu_lock()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """退出上下文：释放 GPU 锁"""
        self.release_gpu_lock()

    def get_gpu_lock(self):
        """
        获取 GPU 文件锁。
        等待锁可用后注册当前 PID，并通知 GPU_Eater 释放显存。
        """
        if self.manual_gpu_ctl:
            print('Waiting for GPU %s %s...'%(self.device, self.gpu_party), end='', flush=True)
            with FileLock(self.register_file+'.lock'):
                self.n_gpu_process_online = self.register_pid()
            fp = self.lock_path+'/gpu_lock_%s_%s'%(self.device, self.gpu_party)
            self.gpu_lock = FileLock(fp+'.lock')
            self.gpu_lock.__enter__()
            if self.ensure_gpu_safe: self.gpu_eater.need_gpu()
            print('Get GPU, currently shared with %d process!'%self.n_gpu_process_online)
        return

    def release_gpu_lock(self):
        """释放 GPU 文件锁并清空 PyTorch 缓存"""
        if self.manual_gpu_ctl:
            torch.cuda.empty_cache()
            if self.ensure_gpu_safe: self.gpu_eater.giveup_gpu()
            self.gpu_lock.__exit__(None,None,None)
        return
    
    def register_pid(self):
        """
        在注册文件中登记当前进程的 PID。
        定期清理已不存在的 PID 记录。
        
        返回:
            当前注册的进程总数
        """
        all_pids = read_json(self.register_file)
        need_write = False

        # 定期检查所有 PID 是否仍然存活
        if GpuShareUnit.flesh or random.random() < 0.05:
            for pid in list(all_pids.keys()):
                if not pid_exist(pid):
                    all_pids.pop(pid); print('removing dead item', pid)
                    need_write = True
            GpuShareUnit.flesh = False

        # 添加新条目（如果尚未注册）
        if self.pid_str not in all_pids:
            all_pids[self.pid_str] = {}
            need_write = True

        if need_write: write_json(self.register_file, all_pids)
        return len(all_pids)

    def unregister_pid(self):
        """从注册文件中移除当前进程的 PID"""
        all_pids = read_json(self.register_file)

        # 清理所有已不存在的 PID
        for pid in list(all_pids.keys()):
            if not pid_exist(pid):
                all_pids.pop(pid); print('removing dead item', pid)

        try:
            all_pids.pop(self.pid_str)
        except:
            pass

        write_json(self.register_file, all_pids)
