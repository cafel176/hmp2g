"""
模块名: exp_helper
用途: 实验辅助工具，提供 SSH/SFTP 连接、实验上传、数据变更检测等功能。
说明: 包含自定义的 SFTP 客户端（支持递归目录传输）、单例装饰器、
      实验数据变化检测、以及远程实验上传等功能。
"""

import paramiko, os, time
from UTIL.colorful import print亮紫, print亮靛
from UTIL.tensor_ops import __hash__

def singleton(cls):
    """
    单例模式装饰器。
    确保一个类在整个进程中只有一个实例。
    
    参数:
        cls: 被装饰的类
        
    返回:
        包装后的类（首次调用创建实例，后续返回已有实例）
    """
    _instance = {}

    def inner(*args, **kwargs):
        if cls not in _instance:
            _instance[cls] = cls(*args, **kwargs)
        return _instance[cls]
    
    return inner

class ChainVar(object):
    """
    链式变量类。
    定义变量之间的依赖关系，当一个变量变化时自动更新依赖它的其他变量。
    
    关键属性:
        chain_func: 链式计算函数
        chained_with: 依赖的变量名列表
    """
    def __init__(self, chain_func, chained_with):
        self.chain_func = chain_func
        self.chained_with = chained_with

class DataCentralServer(object):  # ADD_TO_CONF_SYSTEM //DO NOT remove this comment//
    """
    中央数据服务器配置类。
    配置远程实验数据上传的目标服务器地址、用户名和密码。
    标记 ADD_TO_CONF_SYSTEM 表示该类会被自动纳入配置系统。
    """
    addr = 'None'
    usr = 'None'
    pwd = 'None'

@singleton
class changed():
    """
    数据变化检测器（单例）。
    通过哈希比对检测数据是否发生变化，用于避免重复处理相同数据。
    
    关键属性:
        _storage: 哈希值存储字典
    """
    def __init__(self):
        self._storage = {}
    
    def check(self, value, key):
        """
        检查指定 key 对应的数据是否发生变化。
        
        参数:
            value: 当前数据值
            key: 数据键名
            
        返回:
            如果数据发生变化返回 True，否则返回 False
        """
        if key in self._storage:
            new_hash = __hash__(value)
            if self._storage[key] == new_hash:
                return False
            else:
                self._storage[key] = new_hash
                return True
        else:
            self._storage[key] = __hash__(value)
            return True

from stat import S_ISDIR

# 感谢 skoll 在 stackoverflow 上的分享：
# https://stackoverflow.com/questions/4409502/directory-transfers-with-paramiko
class MySFTPClient(paramiko.SFTPClient):
    """
    自定义 SFTP 客户端，继承自 paramiko.SFTPClient。
    增加递归目录上传/下载、目录创建等功能。
    
    关键属性:
        transmitted_file_cnt: 已传输文件计数
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.transmitted_file_cnt = 0

    def on_file_transmitted(self, file):
        """文件传输完成后的回调，递增计数器并打印进度"""
        self.transmitted_file_cnt += 1
        print(f'\r transfering file {self.transmitted_file_cnt}', end='', flush=True)

    def put_dir(self, source, target, ignore_list=[]):
        """
        递归上传整个目录到远程服务器。
        
        参数:
            source: 本地源目录路径
            target: 远程目标目录路径
            ignore_list: 需要忽略的文件/目录名列表
        """
        for item in os.listdir(source):
            if item in ignore_list: continue
            if os.path.isfile(os.path.join(source, item)):
                self.put(os.path.join(source, item), '%s/%s' % (target, item))
                self.on_file_transmitted(file = os.path.join(source, item))
            else:
                self.mkdir('%s/%s' % (target, item), ignore_existing=True)
                self.put_dir(os.path.join(source, item), '%s/%s' % (target, item), ignore_list)
    
    def isfile(self, path):
        """判断远程路径是否为文件"""
        try:
            return not S_ISDIR(self.stat(path).st_mode)
        except IOError:
            return True

    def get_dir(self, source, target, ignore_list=[]):
        """
        递归从远程服务器下载整个目录到本地。
        
        参数:
            source: 远程源目录路径
            target: 本地目标目录路径
            ignore_list: 需要忽略的文件/目录名列表
        """
        for item in self.listdir(source):
            if item in ignore_list: continue
            if self.isfile(os.path.join(source, item).replace('\\','/')):
                self.get(os.path.join(source, item).replace('\\','/'), '%s/%s' % (target, item))
            else:
                if os.path.exists('%s/%s' % (target, item)):
                    print('local dir already exists:', '%s/%s' % (target, item))
                    continue
                os.mkdir('%s/%s' % (target, item))
                self.get_dir(os.path.join(source, item).replace('\\','/'), '%s/%s' % (target, item), ignore_list)

    def mkdir(self, path, mode=511, ignore_existing=False):
        """
        创建远程目录，支持忽略已存在目录的错误。
        
        参数:
            path: 远程目录路径
            mode: 目录权限
            ignore_existing: 如果目录已存在是否忽略错误
        """
        try:
            super(MySFTPClient, self).mkdir(path, mode)
        except IOError as e:
            if e.__class__ == FileNotFoundError:
                raise
            if ignore_existing:
                pass
            else:
                raise

def get_ssh_sftp(addr, usr, pwd):
    """
    获取 SSH 和 SFTP 连接。
    
    参数:
        addr: 服务器地址（可包含端口号）
        usr: 用户名
        pwd: 密码
        
    返回:
        (ssh_client, sftp_client) 元组
    """
    ssh = paramiko.SSHClient() 
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.load_host_keys(os.path.expanduser(os.path.join("~", ".ssh", "known_hosts")))
    port = 22
    if ':' in addr: addr, port = addr.split(':')
    ssh.connect(addr, username=usr, password=pwd, port=port)
    sftp = MySFTPClient.from_transport(ssh.get_transport())
    return ssh, sftp

def upload_exp(cfg):
    """
    上传实验结果的包装函数（静默捕获异常）。
    
    参数:
        cfg: 全局配置对象
    """
    try: upload_exp_(cfg)
    except: pass

def upload_exp_(cfg):
    """
    将实验结果上传到中央数据服务器。
    
    参数:
        cfg: 全局配置对象，包含日志路径和实验名称等信息
    """
    path = cfg.logdir
    name = cfg.note
    try:
        addr = DataCentralServer.addr
        usr = DataCentralServer.usr
        pwd = DataCentralServer.pwd
        assert addr != 'None' and (addr is not None)
        assert usr != 'None' and (usr is not None)
        assert pwd != 'None' and (pwd is not None)
    except:
        print('No experiment data central server is configured, 没有配置中央日志服务器')
        return
    remote_path = '/home/%s/CenterHmp/'%usr
    ssh = paramiko.SSHClient() 
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.load_host_keys(os.path.expanduser(os.path.join("~", ".ssh", "known_hosts")))
    ssh.connect(addr, username=usr, password=pwd)
    put_str = '[%s] [%s] %s'%(cfg.note, time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime()), str(cfg.machine_info).replace('\'',''))
    ssh.exec_command(command='echo -e "%s" >> %s/active.log'%(put_str, remote_path), timeout=1)
    sftp = MySFTPClient.from_transport(ssh.get_transport())
    print亮紫('uploading results: %s --> %s'%(path, '%s/%s'%(remote_path, name)))
    sftp.mkdir(remote_path, ignore_existing=True)
    sftp.mkdir('%s/%s'%(remote_path, name), ignore_existing=True)
    sftp.put_dir(path, '%s/%s'%(remote_path, name))
    sftp.close()
    print亮紫('upload complete')

def read_json_handle_empty(fp):
    """
    读取 JSON 文件，处理文件不存在或内容为空的情况。
    
    参数:
        fp: 文件路径
        
    返回:
        解析后的字典（文件不存在或为空时返回空字典）
    """
    import json
    if not os.path.exists(fp):
        with open(fp, "w") as f:
            pass
    try:
        with open(fp, "r+") as f: 
            json_data = json.load(f)
    except:
        json_data = {}
    return json_data

def write_json_handle_empty(fp, buf):
    """
    写入 JSON 文件。
    
    参数:
        fp: 文件路径
        buf: 待写入的数据
    """
    import json
    with open(fp, "w") as f:
        json.dump(buf, fp=f)
    return
