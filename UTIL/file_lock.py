"""
模块名: file_lock
用途: 基于 filelock 库的文件锁封装，提供跨进程文件锁定功能。
说明: 在多进程并发访问共享资源时，使用文件锁确保同一时刻只有一个进程
      能够操作受保护的资源。同时提供文件内容判空辅助函数。
"""

# pip install filelock
from filelock import FileLock as FileLockBase

class FileLock(FileLockBase):
    """
    文件锁类，继承自 filelock.FileLock。
    对 filelock 库的文件锁进行了简单的封装，强制要求锁文件以 .lock 结尾。
    
    关键属性:
        lock_file: 锁文件路径（必须以 .lock 结尾）
        timeout: 获取锁的超时时间（-1 表示无限等待）
    """
    def __init__(self, lock_file, timeout: float = -1) -> None:
        """
        初始化文件锁。
        
        参数:
            lock_file: 锁文件路径，必须以 .lock 结尾
            timeout: 获取锁的超时时间，默认为 -1（无限等待）
        """
        assert lock_file.endswith('.lock')
        super().__init__(lock_file, timeout)


def is_file_empty(file_path):
    """
    判断文件内容是否为空。
    
    参数:
        file_path: 文件路径
        
    返回:
        如果文件内容为空字符串或仅包含换行符，返回 True；否则返回 False
    """
    with open(file_path, 'r') as f: 
        file_content = f.read()
    if file_content == '' or file_content == '\n': 
        return True
    else:
        return False
