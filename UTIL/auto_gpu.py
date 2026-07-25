"""
模块名: auto_gpu
用途: 自动 GPU 选择与设备管理。
说明: 通过查询 nvidia-smi 获取各 GPU 的状态信息（显存使用、功耗等），
      自动选择最空闲的 GPU 设备。支持按剩余显存大小、显存利用率、
      功耗等多种排序模式。优先选择未指定的 GPU 设备。
"""

import os, time
from UTIL.colorful import print黄

class sel_gpu():
    '''
    GPU 自动选择器。
    
    通过 nvidia-smi 查询所有可用 GPU 设备的状态信息，进行排序后自动选出
    最空闲的设备。内部记录每个 GPU 是否已被指定，优先选择未指定的 GPU。
    
    关键属性:
        qargs: 查询参数列表
        gpus: 查询到的 GPU 信息列表
        gpu_num: GPU 数量
    '''
    def __init__(self,qargs=[]):
        '''
        初始化 GPU 选择器。
        
        参数:
            qargs: 额外的 nvidia-smi 查询参数（可选）
        '''
        self.qargs=qargs

    def _sort_by_memory(self,gpus,by_size=False):
        """
        按显存使用情况对 GPU 进行排序。
        
        参数:
            gpus: GPU 信息列表
            by_size: 若为 True，按剩余显存大小排序；否则按剩余显存比例排序
            
        返回:
            排序后的 GPU 列表
        """
        for gpu in gpus:    
            # 优先使用 A100 显卡，对其剩余显存进行加权放大
            if 'A100' in gpu['gpu_name']:
                gpu['memory.free'] *= 1.25
                gpu['memory.total'] *= 1.25

        if by_size:
            print黄('Sorted by free memory size')
            res = sorted(gpus,key=lambda d:d['memory.free'],reverse=True)
            return res
        else:
            print黄('Sorted by free memory rate')
            return sorted(gpus,key=lambda d:float(d['memory.free'])/ d['memory.total'],reverse=True)

    def _sort_by_power(self,gpus):
        """按功耗排序（暂未实现具体逻辑）"""
        return sorted(gpus,key='by_power')
    
    def _sort_by_custom(self,gpus,key,reverse=False,qargs=[]):
        """
        按自定义键值对 GPU 进行排序。
        
        参数:
            gpus: GPU 信息列表
            key: 排序键（字符串或函数）
            reverse: 是否降序排列
            qargs: 查询参数列表
        """
        if isinstance(key,str) and (key in qargs):
            return sorted(gpus,key=lambda d:d[key],reverse=reverse)
        if isinstance(key,type(lambda a:a)):
            return sorted(gpus,key=key,reverse=reverse)
        raise ValueError("The argument 'key' must be a function or a key in query args,please read the documention of nvidia-smi")

    def auto_choice(self,mode=0):
        '''
        自动选择最空闲的 GPU 设备。
        
        参数:
            mode: 选择模式
                  0 - 按剩余显存大小排序（默认）
                  1 - 按显存利用率排序
                  2 - 按功耗排序
                  其他 - 按剩余显存比例排序
        
        返回:
            GPU 索引（int）
        '''
        from UTIL.colorful import print黄
        self.gpus=self.query_gpu(self.qargs)
        for gpu in self.gpus:
            gpu['specified']=False
        self.gpu_num=len(self.gpus)

        # 更新 GPU 状态信息
        for old_infos,new_infos in zip(self.gpus,self.query_gpu(self.qargs)):
            old_infos.update(new_infos)
        unspecified_gpus=[gpu for gpu in self.gpus if not gpu['specified']] or self.gpus
        
        if mode==0:
            chosen_gpu=self._sort_by_memory(unspecified_gpus,True)[0]
            print黄('Choosing the GPU device has largest free memory...\n')
        elif mode==1:
            chosen_gpu=self._sort_by_power(unspecified_gpus)[0]
            print黄('Choosing the GPU device has highest free memory rate...\n')
        elif mode==2:
            chosen_gpu=self._sort_by_power(unspecified_gpus)[0]
            print黄('Choosing the GPU device by power...\n')
        else:
            chosen_gpu=self._sort_by_memory(unspecified_gpus)[0]
            print黄('Given an unaviliable mode,will be chosen by memory\n')
        chosen_gpu['specified']=True
        index=chosen_gpu['index']
        print黄('Using GPU {i}:\n{info}'.format(i=index,info='\n'.join([str(k)+':'+str(v) for k,v in chosen_gpu.items()])))
        return int(index)

    @staticmethod
    def check_gpus():
        '''
        检查 GPU 可用性。
        验证系统是否有可用的 NVIDIA GPU 以及 nvidia-smi 工具是否正常。
        
        返回:
            如果 GPU 可用返回 True，否则返回 False
        '''
        import torch
        if not torch.cuda.is_available():
            print黄('This script could only be used to manage NVIDIA GPUs,but no GPU found in your device')
            return False

        with os.popen('nvidia-smi -h') as f:
            if not 'NVIDIA System Management' in f.read():
                print黄("'nvidia-smi' tool not found.")
                f.close()
                return False
            f.close()
        return True

    @staticmethod
    def parse(line,qargs):
        '''
        解析一行 nvidia-smi 返回的 CSV 格式文本。
        
        参数:
            line: nvidia-smi 输出的一行文本
            qargs: 查询参数列表
        
        返回:
            包含 GPU 信息的字典
        '''
        numberic_args = ['memory.free', 'memory.total', 'power.draw', 'power.limit']    # 可计数的参数
        power_manage_enable=lambda v:(('Not Support' not in v) and ('[N/A]' not in v))  # 显卡是否支持电源管理（笔记本可能不支持）
        to_numberic=lambda v:float(v.upper().strip().replace('MIB','').replace('W','')) # 带单位字符串去掉单位
        process = lambda k,v:((int(to_numberic(v)) if power_manage_enable(v) else 1) if k in numberic_args else v.strip())
        return {k:process(k,v) for k,v in zip(qargs,line.strip().split(','))}

    def query_gpu(self, qargs=[]):
        '''
        查询所有 GPU 的状态信息。
        
        参数:
            qargs: 额外的查询参数
        
        返回:
            GPU 信息字典列表，每个字典包含索引、名称、显存、功耗等信息
        '''
        qargs =['index','gpu_name', 'memory.free', 'memory.total', 'power.draw', 'power.limit']+ qargs
        cmd = 'nvidia-smi --query-gpu={} --format=csv,noheader'.format(','.join(qargs))
        results = os.popen(cmd).readlines()
        return [self.parse(line,qargs) for line in results]

    @staticmethod
    def by_power(d):
        '''
        辅助函数，按功耗计算 GPU 的负载比例。
        
        参数:
            d: GPU 信息字典
            
        返回:
            功耗使用比例（当前功耗/最大功耗）
        '''
        power_infos=(d['power.draw'],d['power.limit'])
        if any(v==1 for v in power_infos):
            print黄('Power management unable for GPU {}'.format(d['index']))
            return 1
        return float(d['power.draw'])/d['power.limit']
