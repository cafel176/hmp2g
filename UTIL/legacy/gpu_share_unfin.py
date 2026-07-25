"""
模块名: legacy.gpu_share_unfin
用途: GPU 共享模块的旧版/未完成版本。
说明: 此文件是 GPU 共享功能的早期版本，使用 flock 文件锁实现。
      与当前版本的 gpu_share.py 相比，此版本使用了不同的锁机制
      和注册方式，保留了历史参考价值。
      注意：此文件中有一些未完成的代码（如 unregister_uuids_ 方法）。
"""

import flock, os, torch, uuid, time, glob
from atexit import register

class GpuShareUnit():
    """
    GPU 共享单元（旧版实现）。
    
    使用 flock 文件锁实现多进程间的 GPU 显存共享。
    支持按 GPU 分区注册 UUID，通过文件锁协调进程间的显存访问。
    
    关键属性:
        device: GPU 设备标识
        gpu_party: GPU 分区标识
        experiment_uuid: 实验唯一标识
        lock_path: 锁文件路径
        n_gpu_process_online: 当前在线进程数
        flag_req_all_party: 是否需要请求所有分区的标志
        parties_req: 需要请求的分区列表
    """
    def __init__(self, which_gpu, lock_path=None, manual_gpu_ctl=True, gpu_party=''):
        """
        初始化 GPU 共享单元。
        
        参数:
            which_gpu: GPU 设备索引
            lock_path: 锁文件路径（默认为 ~/GpuLock）
            manual_gpu_ctl: 是否手动控制 GPU 锁
            gpu_party: GPU 分区标识
        """
        self.device = which_gpu
        self.manual_gpu_ctl = True
        self.lock_path=lock_path
        self.gpu_party = gpu_party
        self.experiment_uuid = uuid.uuid1().hex + '\n'
        self.n_gpu_process_online = 1
        self.flag_req_all_party = False
        self.parties_req = None  # 如果单个分区的显存不够用，需要同时排队多个分区
        if gpu_party == 'off' or gpu_party == 'OFF' or gpu_party<0:
            self.manual_gpu_ctl = False
        if self.lock_path is None: 
            self.lock_path = os.path.expanduser('~/GpuLock')
        if not os.path.exists(self.lock_path): os.makedirs(self.lock_path)
        register(self.unregister_uuids_)
        
    def __exit__(self, exc_type, exc_value, traceback):
        """退出上下文管理器时释放 GPU 锁（如果不是全分区请求模式）"""
        if not self.flag_req_all_party:
            self.release_gpu_lock()

    def __enter__(self):
        """进入上下文管理器时获取 GPU 锁"""
        self._get_gpu_locks()
        return self

    def __del__(self):
        """析构时注销 UUID"""
        self.unregister_uuids_()

    def _get_gpu_locks(self):
        """
        获取 GPU 锁。
        根据 flag_req_all_party 决定是获取单个分区的锁还是所有分区的锁。
        """
        if not self.flag_req_all_party:
            self.parties_req = None
            self.__get_gpu_lock(self.device, self.gpu_party)
        else:
            self.parties_req = self.__find_all_active_party(self.device)
            if not (self.gpu_party in self.parties_req): self.parties_req.append(self.gpu_party)
            for each_party in self.parties_req: self.__get_gpu_lock(self.device, each_party)

    def __find_all_active_party(self, device):
        """
        查找指定 GPU 上所有活跃的分区。
        
        参数:
            device: GPU 设备标识
            
        返回:
            活跃分区名称列表
        """
        list_of_active_parties = []
        for indx in range(64):
            res = self.___get_party_n_share(device, gpu_party=str(indx))
            if res is None:
                break
            if res == 0:
                break
            if res >0:
                list_of_active_parties.append(str(indx))
        return list_of_active_parties

    def __get_gpu_lock(self, device, gpu_party):
        """
        获取指定 GPU 分区的文件锁。
        
        参数:
            device: GPU 设备标识
            gpu_party: GPU 分区标识
        """
        if self.manual_gpu_ctl:
            print('Waiting for GPU %s %s...'%(device, gpu_party), end='', flush=True)
            gpu_lock, gpu_lock_file = (None, None)
            self.n_gpu_process_online = self.register_uuid_(device, gpu_party)
            self.gpu_lock_file = open(self.lock_path+'/lock_gpu_%s_%s.glock'%(device, gpu_party), 'w+')
            self.gpu_lock = flock.Flock(self.gpu_lock_file, flock.LOCK_EX)
            self.gpu_lock.__enter__()
            print('Get GPU, currently shared with %d process!'%self.n_gpu_process_online)
        return

    def release_gpu_lock(self):
        """释放 GPU 文件锁"""
        self.flag_req_all_party = False
        if self.manual_gpu_ctl:
            if self.n_gpu_process_online >1: 
                torch.cuda.empty_cache()
                self.gpu_lock.__exit__(None,None,None)
                self.gpu_lock_file.close()
            else:
                print('不共享GPU')
        return
    
    def ___get_party_n_share(self, device, gpu_party):
        """
        获取指定分区的进程数量。
        
        参数:
            device: GPU 设备标识
            gpu_party: GPU 分区标识
            
        返回:
            注册的进程数，或 None（分区不存在）
        """
        try:
            flag = 'r'
            with open(self.lock_path+'/lock_gpu_%s_%s.register'%(device, gpu_party), mode=flag) as gpu_register_file:
                _lock = flock.Flock(gpu_register_file, flock.LOCK_EX); _lock.__enter__()
                lines = gpu_register_file.readlines()
                _lock.__exit__(None,None,None)
                return len(lines)
        except: 
            return None

    def register_uuid_(self, device, gpu_party):
        """
        注册当前实验的 UUID 到 GPU 分区注册文件。
        
        参数:
            device: GPU 设备标识
            gpu_party: GPU 分区标识
            
        返回:
            当前注册的进程总数
        """
        try:
            flag = 'w+' if not os.path.exists(self.lock_path+'/lock_gpu_%s_%s.register'%(device, gpu_party)) else 'r+'
            with open(self.lock_path+'/lock_gpu_%s_%s.register'%(device, gpu_party), mode=flag) as gpu_register_file:
                _lock = flock.Flock(gpu_register_file, flock.LOCK_EX); _lock.__enter__()
                lines = gpu_register_file.readlines()
                if not any([line==self.experiment_uuid for line in lines]):
                    lines.append(self.experiment_uuid)
                    gpu_register_file.seek(0); gpu_register_file.truncate(0)
                    gpu_register_file.writelines(lines)
                    gpu_register_file.flush()
                _lock.__exit__(None,None,None)
                return len(lines)
        except:
            print('GPU 队列异常!')
            return 999

    def unregister_uuids_(self, device, gpu_party):
        """
        批量注销 UUID（此方法存在语法错误，为未完成代码）。
        应遍历所有分区并调用 unregister_uuid_ 方法。
        """
        for __
            self.unregister_uuid_(device, gpu_party)
        try: self.gpu_lock.__exit__(None,None,None)
        except:pass
        try: self.gpu_lock_file.close()
        except:pass

    def unregister_uuid__(self, device, gpu_party):
        """
        从注册文件中移除当前实验的 UUID。
        
        参数:
            device: GPU 设备标识
            gpu_party: GPU 分区标识
        """
        flag = 'w+' if not os.path.exists(self.lock_path+'/lock_gpu_%s_%s.register'%(device, gpu_party)) else 'r+'
        with open(self.lock_path+'/lock_gpu_%s_%s.register'%(device, gpu_party), mode=flag) as gpu_register_file:
            _lock = flock.Flock(gpu_register_file, flock.LOCK_EX); _lock.__enter__()
            lines = gpu_register_file.readlines()
            gpu_register_file.seek(0); gpu_register_file.truncate(0)
            gpu_register_file.writelines([line for line in lines if line!=self.experiment_uuid])
            gpu_register_file.flush()
            _lock.__exit__(None,None,None)
            print('unregister')

    def req_all_party(self):
        """请求所有分区的 GPU 资源"""
        self.flag_req_all_party = True
