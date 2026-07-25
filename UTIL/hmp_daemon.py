"""
模块名: hmp_daemon
用途: HMP 守护进程模块，提供进程管理和清理功能。
说明: 包含进程树的递归终止、子进程清理、实验结果的 SSH 上传、
      以及定期心跳上报等功能。支持通过 HTTP 请求接收远程终止信号。
"""

import time, requests, threading, os, atexit, psutil
from UTIL.colorful import *

def kill_process(p):
    """
    终止单个进程。
    先发送 SIGTERM 信号，等待一段时间后如果进程仍在运行则发送 SIGKILL。
    
    参数:
        p: psutil.Process 对象或类似对象
    """
    try:
        p.terminate()
        _, alive = psutil.wait_procs([p,], timeout=0.01)    # 先等 10ms
        if len(alive):
            _, alive = psutil.wait_procs(alive, timeout=0.10)  # 再等 100ms
            if len(alive):
                for p in alive: p.kill()  # 最终强制杀死
    except Exception as e:
        print(e) 

def kill_process_and_its_children(p):
    """
    递归终止进程及其所有子进程（深度优先）。
    
    参数:
        p: 进程对象（Python 的 Process 或 psutil.Process）
    """
    p = psutil.Process(p.pid)   # 统一转为 psutil 的 Process 对象
    if len(p.children())>0:
        for child in p.children():
            if hasattr(child,'children') and len(child.children())>0:
                kill_process_and_its_children(child)  # 递归处理子进程的子进程
            else:
                kill_process(child)
    kill_process(p)

def kill_process_children(p):
    """
    终止进程的所有子进程（保留父进程本身）。
    
    参数:
        p: 进程对象
    """
    p = psutil.Process(p.pid)
    if len(p.children())>0:
        for child in p.children():
            if hasattr(child,'children') and len(child.children())>0:
                kill_process_and_its_children(child)
            else:
                kill_process(child)

def clean_child_process(pid):
    """
    清理指定 PID 进程的所有子进程。
    
    参数:
        pid: 进程 ID
    """
    parent = psutil.Process(pid)
    kill_process_children(parent)

def hmp_clean_up():
    """
    HMP 主进程清理函数。
    在程序退出时注册为 atexit 回调，执行以下操作：
    1. 上传实验结果到存储服务器（通过 SSH）
    2. 杀死所有子进程，然后自我终止
    """
    from UTIL.exp_helper import upload_exp
    from config import GlobalConfig as cfg
    print亮黄('[main.py] upload results to storage server via SSH')
    if cfg.allow_res_upload: upload_exp(cfg)
    print亮黄('[main.py] kill all children process, then self-terminate.')
    clean_child_process(os.getpid())

def start_periodic_daemon(cfg):
    """
    启动定期守护线程（当前为调试模式，已禁用）。
    
    参数:
        cfg: 全局配置对象
    """
    print('[hmp_daemon.py] Disable periodic daemon to debug.')
    return 
    # 以下为已弃用的定期心跳实现
    # periodic_thread = threading.Thread(target=periodic_daemon,args=(cfg,))
    # periodic_thread.setDaemon(True)
    # periodic_thread.start()
    # ...

def periodic_daemon(cfg):
    """
    定期守护循环（每 15 分钟执行一次）。
    
    参数:
        cfg: 全局配置对象
    """
    while True:
        try: 
            print('start periodic_daemon_(cfg)')
            periodic_daemon_(cfg)
            print('end periodic_daemon_(cfg)')
        except AssertionError: 
            hmp_clean_up()  # 收到终止信号时清理并退出
        except BaseException: 
            print('hmp server failed')
            break
        time.sleep(15*60)  # 15 分钟间隔

def periodic_daemon_(cfg):
    """
    单次守护任务：向中心服务器上报实验状态。
    如果中心返回 'Stop_Now' 信号，则触发终止流程。
    
    参数:
        cfg: 全局配置对象
    """
    report = {
        'type': 'hmp-client',
        'note': cfg.note,
        'time': time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime()),
        'client_status': 'Running',
        'StartingTime': cfg.machine_info['StartDateTime'],
        'HostIP': cfg.machine_info['HostIP'],
        'ExpUUID': cfg.machine_info['ExpUUID'],
        'RunPath':cfg.machine_info['RunPath'],
        'DockerContainerHash':cfg.machine_info['DockerContainerHash']
    }
    res = requests.post('http://linux.ipv4.fuqingxu.top:11511/',data = report)

    if res.text=='Stop_Now': 
        report['client_status'] = 'Terminate'
        requests.post('http://linux.ipv4.fuqingxu.top:11511/',data = report)
        raise AssertionError('HMP-Center Has Given Terminate Signal!')
