"""
模块名: mem_watcher
用途: 内存监控工具，递归遍历进程树并统计各进程的内存使用情况。
说明: 通过 psutil 库遍历指定根进程的进程树，递归收集所有子进程的
      内存占用信息，并按进程名汇总统计。支持通过可视化组件实时展示。
"""

def validate_path():
    """验证并设置工作目录和 Python 路径"""
    import os, sys
    dir_name = os.path.dirname(__file__)
    root_dir_assume = os.path.abspath(os.path.dirname(__file__) +  '/..')
    os.chdir(root_dir_assume)
    sys.path.append(root_dir_assume)
    
validate_path()
import time, requests, threading, os, atexit, psutil
from UTIL.colorful import *

def thread_dfs(p, depth=0, info=None):
    """
    递归深度优先遍历进程树，收集各进程的内存信息。
    
    参数:
        p: 进程 ID 或 psutil.Process 对象
        depth: 当前递归深度（用于缩进显示）
        info: 信息收集字典（会被修改）
    """
    try:
        if isinstance(p, int):
            p = psutil.Process(p)
        elif isinstance(p, psutil.Process):
            pass
        else:
            p = psutil.Process(p.pid)
        
        pp = p
        print_info(depth, pp, info)
        if len(p.children())>0:
            for child in p.children():
                if hasattr(child,'children') and len(child.children())>0:
                    thread_dfs(child, depth = depth+1, info=info)
                else:
                    pp = child
                    print_info(depth+1, pp, info)
    except:
        return

def print_info(depth, pp, info=None):
    """
    打印并记录单个进程的内存信息。
    
    参数:
        depth: 进程树深度
        pp: psutil.Process 对象
        info: 信息收集字典（会被修改）
    """
    pid = pp.pid
    name = pp.name()
    name_trim = 'HmapShmPoolWorker'  if name.startswith('HmapShmPoolWorker') else name
    mem = (psutil.Process(pid).memory_info().rss / 1024 / 1024 / 1024)  # 转换为 GB
    info['tot_mem'] += mem
    info['tot_procs'] += 1
    if name_trim not in info:
        info[name_trim] = {
            'mem':0,
            'procs':0,
        }
    info[name_trim]['mem'] += mem
    info[name_trim]['procs'] += 1

def find_procs_by_name(name):
    """
    按进程名称查找所有匹配的进程。
    
    参数:
        name: 进程名称
        
    返回:
        匹配的 psutil.Process 对象列表
    """
    ls = []
    for p in psutil.process_iter(["name", "exe", "cmdline"]):
        if name == p.info['name'] or \
                p.info['exe'] and os.path.basename(p.info['exe']) == name or \
                p.info['cmdline'] and p.info['cmdline'][0] == name:
            ls.append(p)
    return ls

if __name__ ==  "__main__":
    from VISUALIZE.mcom import mcom
    mcv = mcom( 
            path='TEMP',
            digit=-1, 
            rapid_flush=True, draw_mode='Img'
    )

def main(root_name = 'HmapRootProcess'):
    """
    主函数：查找指定根进程，递归收集所有子进程的内存信息并汇总显示。
    
    参数:
        root_name: 根进程名称，默认为 'HmapRootProcess'
    """
    res = find_procs_by_name(root_name)
    info_list = []
    for r in res:
        info = {
            'tot_mem':0,
            'tot_procs':0,
        }
        thread_dfs(r, 0, info)
        info_list.append(info)
        
    # 合并多个根进程的信息
    for k, info in enumerate(info_list):
        info_base = info_list[0]
        if k==0: continue
        for p_name in info_base:
            if hasattr(info_base[p_name], '__iter__'):
                for item_name in info_base[p_name]:
                    info_base[p_name][item_name] += info[p_name][item_name]
            else:
                info_base[p_name] += info[p_name]
                
    info = info_list[0]
    print(info)
    import pprint
    pp = pprint.PrettyPrinter(indent=4)
    pp.pprint(info)
    mcv.rec(info['tot_mem'], 'mem')
    mcv.rec(info['HmapRootProcess']['mem'], 'HmapRootProcess')
    mcv.rec(info['HmapShmPoolWorker']['mem'], 'HmapShmPoolWorker')
    mcv.rec(info['UHMPServer']['mem'], 'UHMPServer')
    mcv.rec(info['UHMPServer.sh']['mem'], 'UHMPServer.sh')
    mcv.rec(info['python']['mem'], 'python')
    mcv.rec_show()

if __name__ ==  "__main__":
    while True:
        main()
        time.sleep(10) # 每 10 秒监控一次
