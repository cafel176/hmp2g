"""
模块名: gpu_eater
用途: GPU 内存占用守护进程，用于 GPU 共享场景下的显存控制。
说明: 作为一个独立的守护进程运行，通过 Unix Socket 监听其他进程的请求。
      支持占用 GPU 显存（防止其他进程使用）和释放显存两种状态，
      在一小时无请求后自动退出。
"""

def validate_path():
    """验证并设置工作目录和 Python 路径"""
    import os, sys
    dir_name = os.path.dirname(__file__)
    root_dir_assume = os.path.abspath(os.path.dirname(__file__) +  '/..')
    os.chdir(root_dir_assume)
    sys.path.append(root_dir_assume)

if __name__ == '__main__':
    validate_path()
    
from multiprocessing import Process
from UTIL.network import UnixTcpServerMultiClient
import os, time, re, torch
import threading

def check_devices_mem():
    """
    通过 nvidia-smi 查询当前所有可见 GPU 的显存使用情况。
    
    返回:
        包含各 GPU (total, used) 信息的列表，格式如 [[total, used], ...]
    """
    devices_info = os.popen(
        '"/usr/bin/nvidia-smi"' + 
        ' --query-gpu=memory.total,memory.used' +
        ' --format=csv,nounits,noheader'
    ).read().strip().split("\n")
    divices_mem_info = [x.split(',') for x in devices_info]
    divices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if divices is None:
        return divices_mem_info
    else:
        device_list = []
        for i in [int(x) for x in divices.split(',')]:
            device_list.append(divices_mem_info[i])
        return device_list

def occupy_device_mem(cuda_device, mem_info, free=1024):
    """
    占用指定 GPU 的显存（减去预留的空闲空间）。
    
    参数:
        cuda_device: GPU 设备索引
        mem_info: [total, used] 显存信息
        free: 预留的空闲显存大小（MB）
    """
    total, used = int(mem_info[0]), int(mem_info[1])
    block_mem = total - used - free  # 计算需要占用的显存量
    if block_mem > 0:
        print('Occupy device_{}\'s mem ...'.format(cuda_device))
        x = torch.zeros(
            (256, 1024, block_mem),
            dtype=torch.float32,
            device='cuda:{}'.format(cuda_device)
        )
        del x  # 立即释放（实际占用的显存会被 PyTorch 缓存保留）
        print('Occupy device_{}\'s mem finished'.format(cuda_device))
    else:
        print('Device_{}\'s out of memory'.format(cuda_device))

def occupy_gpus_mem(free=4096):
    """
    占用所有可见 GPU 的显存。
    
    参数:
        free: 每个 GPU 预留的空闲显存大小（MB）
    """
    for i, mem_info in enumerate(check_devices_mem()):
        occupy_device_mem(i, mem_info, free)
    print('Occupy all device\'s mem finished')

class GPU_Eater(Process):
    """
    GPU 显存占用守护进程。
    
    通过 Unix Socket 监听其他进程的请求，控制 GPU 显存的占用和释放。
    支持以下命令：
    - 'link': 心跳连接
    - 'need_gpu': 释放显存供其他进程使用
    - 'giveup_gpu': 重新占用显存
    - 'offline': 离线通知
    
    关键属性:
        unix_path: Unix Socket 路径
        party: GPU 分区标识（如 'cuda0_party0'）
        device: CUDA 设备标识
        previous_req: 上次收到请求的时间（用于超时检测）
    """
    def __init__(self, unix_path, party):
        super(GPU_Eater, self).__init__()
        self.unix_path = unix_path
        self.server = None
        self.party = party
        match_res = re.match(pattern=r'cuda(.)_party(.)', string=party)
        cudax, self.party_index = match_res[1], match_res[2]
        assert self.party_index == '0'
        self.device = f'cuda:{cudax}'
        cudax_int = int(cudax)
        os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = cudax
        self.previous_req = time.time()

    def __del__(self):
        """析构时关闭服务器并终止进程"""
        if self.server is not None:
            self.server.close()
        self.terminate()
        
    def run_timer(self):
        """
        定时器线程：每分钟检查是否超过 1 小时无请求，
        超时则自动退出。
        """
        while True:
            time.sleep(60)
            delta_time = time.time() - self.previous_req
            print(f'inactive for {delta_time} seconds')
            if delta_time > 3600:  # 1 小时超时
                self.__del__()
                break

    def release_gpu(self):
        """释放 GPU 显存缓存"""
        torch.cuda.empty_cache()
        pass

    def hold_gpu(self):
        """重新占用 GPU 显存（预留 2GB 空闲）"""
        occupy_gpus_mem(free=2048)
        pass

    def on_receive_data(self, data):
        """
        处理接收到的命令数据。
        
        参数:
            data: 命令字符串
            
        返回:
            处理结果字符串
        """
        print('data incoming')
        if data == 'link':
            self.previous_req = time.time()
            reply = 'success'
        elif data == 'need_gpu':
            self.release_gpu()
            self.previous_req = time.time()
            reply = 'ok'
        elif data == 'giveup_gpu':
            self.hold_gpu()
            self.previous_req = time.time()
            reply = 'ok'
        elif data == 'offline':
            self.previous_req = time.time()
            reply = 'ok'
        else:
            assert False
        print(data)
        return reply

    def run(self):
        """进程入口：启动 Unix Socket 服务器并等待客户端连接"""
        print('started')
        try: os.unlink(self.unix_path)
        except: pass
        t = threading.Thread(target=self.run_timer)
        t.daemon = True
        t.start()
        self.server = UnixTcpServerMultiClient(self.unix_path, obj='str')
        self.server.on_receive_data = lambda data: self.on_receive_data(data)
        self.server.be_online()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='gpu_party')
    parser.add_argument('--party', type=str)
    args = parser.parse_args()
    party = args.party
    unix_path = os.path.expanduser(f'~/HmapTemp/GpuLock/GpuEater_{party}')
    o = GPU_Eater(unix_path, party)
    o.run()
