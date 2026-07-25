"""
模块名: batch_exp
用途: 批量实验运行管理工具。
说明: 支持本地和远程两种模式下的批量实验执行。能够自动生成配置文件、
      通过 SSH 传输代码到远程服务器、使用 byobu 创建远程会话执行实验、
      以及拉取远程实验结果。支持实验重试和超时控制。
"""

import subprocess
import threading
import copy, os
import time
import json
from UTIL.network import get_host_ip
from UTIL.colorful import *

def get_info(script_path):
    """
    获取当前运行环境的信息。
    
    参数:
        script_path: 脚本路径
        
    返回:
        包含主机 IP、运行路径、脚本路径、启动时间等信息的字典
    """
    info = {
        'HostIP': get_host_ip(),
        'RunPath': os.getcwd(),
        'ScriptPath': os.path.abspath(script_path),
        'StartDateTime': time.strftime("%Y-%m-%d %H-%M-%S", time.localtime())
    }
    try:
        info['DockerContainerHash'] = subprocess.getoutput(r'cat /proc/self/cgroup | grep -o -e "docker/.*"| head -n 1 |sed "s/docker\\/\\(.*\\)/\\1/" |cut -c1-12')
    except: 
        info['DockerContainerHash'] = 'None'
    return info

def run_batch_exp(summary_note, n_run, n_run_mode, base_conf, conf_override, script_path, 
                  skip_confirm=False, master_folder='MultiServerMission', auto_rl=False, debug=False, logger=None):
    """
    运行批量实验的主函数。
    
    支持本地执行和远程服务器执行两种模式。远程模式下会自动：
    1. 通过 SFTP 上传代码到远程服务器
    2. 通过 SSH 创建 byobu 会话执行实验
    3. 返回远程实验的 checkpoint 路径信息
    
    参数:
        summary_note: 实验摘要说明
        n_run: 实验运行次数
        n_run_mode: 运行模式列表（每个元素为 None 表示本地，或包含 addr/usr/pwd 的字典）
        base_conf: 基础配置字典
        conf_override: 覆盖配置字典（每个参数对应 n_run 个值）
        script_path: 脚本路径
        skip_confirm: 是否跳过执行确认
        master_folder: 远程主文件夹名称
        auto_rl: 是否为自动强化学习模式
        debug: 调试模式（仅执行第 0 次运行并输出到控制台）
        logger: 日志记录器
        
    返回:
        远程实验的 future 列表（每个包含 checkpoint 路径等信息）
    """
    arg_base = ['python', 'main.py']
    time_mark_only = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    time_mark = time_mark_only + '-' + summary_note
    log_dir = '%s/'%time_mark
    exp_log_dir = log_dir+'exp_log'
    if not os.path.exists('PROFILE/%s'%exp_log_dir):
        os.makedirs('PROFILE/%s'%exp_log_dir)
    exp_json_dir = log_dir+'exp_json'
    if not os.path.exists('PROFILE/%s'%exp_json_dir):
        os.makedirs('PROFILE/%s'%exp_json_dir)

    # 生成 n_run 份配置文件
    conf_list = []
    new_json_paths = []
    for i in range(n_run):
        conf = copy.deepcopy(base_conf)
        new_json_path = 'PROFILE/%s/run-%d.json'%(exp_json_dir, i+1)
        for key in conf_override:
            assert n_run == len(conf_override[key]), ('检查！n_run是否对应', key)
            tree_path, item = key.split('-->')
            conf[tree_path][item] = conf_override[key][i]
        with open(new_json_path,'w') as f:
            json.dump(conf, f, indent=4)
        conf_list.append(conf)
        new_json_paths.append(new_json_path)

    if not auto_rl:
        print红('\n')
        print红('\n')
        print红('\n')

    # 彩色打印函数列表（用于区分不同运行的输出）
    printX = [
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
    ]
    
    # 打印各运行间的参数差异
    conf_base_ = conf_list[0]
    for k_ in conf_base_:
        conf_base = conf_base_[k_]
        for key in conf_base:
            different = False
            for i in range(len(conf_list)):
                if conf_base[key]!=conf_list[i][k_][key]:
                    different = True
                    break
            if different:
                for i in range(len(conf_list)):
                    printX[i](key, conf_list[i][k_][key])
            else:
                print(key, conf_base[key])

    # 构建最终命令行参数
    final_arg_list = []
    for ith_run in range(n_run):
        final_arg = copy.deepcopy(arg_base)
        final_arg.append('--cfg')
        final_arg.append(new_json_paths[ith_run])
        final_arg_list.append(final_arg)
        print('')

    def local_worker_std_console(ith_run):
        """
        本地工作器（输出到控制台）。
        
        参数:
            ith_run: 运行索引
        """
        printX[ith_run%len(printX)](final_arg_list[ith_run])
        subprocess.run(final_arg_list[ith_run])

    def local_worker(ith_run):
        """
        本地工作器（输出到日志文件）。
        
        参数:
            ith_run: 运行索引
        """
        log_path = open('PROFILE/%s/run-%d.log'%(exp_log_dir, ith_run+1), 'w+')
        printX[ith_run%len(printX)](final_arg_list[ith_run])
        subprocess.run(final_arg_list[ith_run], stdout=log_path, stderr=log_path)

    def remote_worker(ith_run):
        """
        远程工作器：在远程服务器上执行实验。
        
        步骤：
        1. 传输代码文件到远程服务器
        2. 通过 SSH 创建 byobu 会话
        3. 在远程会话中执行实验命令
        4. 返回实验的 checkpoint 路径等信息
        
        参数:
            ith_run: 运行索引
            
        返回:
            包含 checkpoint、conclusion、mark 等信息的 future 字典
        """
        from UTIL.exp_helper import get_ssh_sftp
        
        addr = n_run_mode[ith_run]['addr']
        if 'exe_here' in addr: 
            # 在当前目录执行模式
            _, addr = addr.split('=>')
            usr = n_run_mode[ith_run]['usr']
            pwd = n_run_mode[ith_run]['pwd']
            ssh, sftp = get_ssh_sftp(addr, usr, pwd)
            src_path = os.getcwd()
        else:
            usr = n_run_mode[ith_run]['usr']
            pwd = n_run_mode[ith_run]['pwd']
            ssh, sftp = get_ssh_sftp(addr, usr, pwd)
            sftp.mkdir('/home/%s/%s'%(usr, master_folder), ignore_existing=True)
            sftp.mkdir('/home/%s/%s/%s'%(usr, master_folder, time_mark), ignore_existing=True)
            src_path = '/home/%s/%s/%s/src'%(usr, master_folder, time_mark)
            try:
                sftp.mkdir(src_path, ignore_existing=False)
                if auto_rl:
                    ignore_list=['__pycache__','TEMP','RESULT', '.git', 'threejsmod', 'md_imgs', 'DOCS', 'AUTORL']
                else:
                    ignore_list=['__pycache__','TEMP','RESULT']
                sftp.put_dir('./', src_path, ignore_list=ignore_list)
                sftp.close()
                print紫('upload complete')
            except:
                sftp.close()
                print紫('do not need upload')

        addr_ip, addr_port = addr.split(':')

        if logger is not None and ith_run==0:
            logger.info(f"{summary_note} [Deploy Code] Attach cmd: ssh {usr}@{addr_ip} -p {addr_port} -t \"byobu attach -t {time_mark_only}\"")
        
        if logger is None:
            print('byobu attach -t %s'%time_mark_only)

        print亮蓝("Attach cmd: ssh %s@%s -p %s -t \"byobu attach -t %s\""%(usr, addr_ip, addr_port, time_mark_only))
        
        # 创建新的 byobu 会话
        stdin, stdout, stderr = ssh.exec_command(command='byobu new-session -d -s %s'%time_mark_only, timeout=1)
        print亮紫('byobu new-session -d -s %s'%time_mark_only)
        time.sleep(1)

        # 创建 byobu 窗口
        byobu_win_name = '%s--run-%d'%(time_mark_only, ith_run)
        stdin, stdout, stderr = ssh.exec_command(command='byobu new-window -t %s'%time_mark_only, timeout=1)
        time.sleep(1)

        # 发送 cd 命令到远程会话
        cmd = 'cd  ' + src_path
        stdin, stdout, stderr = ssh.exec_command(command='byobu send-keys -t %s "%s" C-m'%(time_mark_only, cmd), timeout=1)
        time.sleep(1)

        # 记录执行信息
        cmd = ' '.join(['echo',  str(get_info(script_path)) ,'>>', './private_remote_execution.log'])
        stdin, stdout, stderr = ssh.exec_command(command='byobu send-keys -t %s "%s" C-m'%(time_mark_only, cmd), timeout=1)
        time.sleep(1)

        # 发送实验执行命令
        cmd = ' '.join(final_arg_list[ith_run])
        stdin, stdout, stderr = ssh.exec_command(command='byobu send-keys -t %s "%s" C-m'%(time_mark_only, cmd), timeout=1)
        print亮紫('byobu send-keys "%s" C-m'%cmd)
        time.sleep(1)

        print亮蓝("command send is done!")
        time.sleep(2)

        note = conf_list[ith_run]['config.py->GlobalConfig']['note']
        future = {
            'checkpoint': '/home/%s/%s/%s/src/RESULT/%s'%(usr, master_folder, time_mark, note),
            'conclusion': '/home/%s/%s/%s/src/RESULT/%s/experiment_conclusion.pkl'%(usr, master_folder, time_mark, note),
            'mark': time_mark,
            'time_mark': time_mark_only,
        }
        return future

    def worker(ith_run):
        """工作器分发：根据 n_run_mode 选择本地或远程执行"""
        if n_run_mode[ith_run] is None: 
            return local_worker(ith_run)
        else:
            return remote_worker(ith_run)
     
    def clean_process(pid):
        """
        清理指定进程及其所有子进程。
        
        参数:
            pid: 进程 ID
        """
        import psutil
        parent = psutil.Process(pid)
        for child in parent.children(recursive=True):
            try:
                print亮红('sending Terminate signal to', child)
                child.terminate()
                time.sleep(5)
                print亮红('sending Kill signal to', child)
                child.kill()
            except: pass
        parent.kill()

    def clean_up():
        """清理当前进程的所有子进程"""
        print亮红('clean up!')
        parent_pid = os.getpid()
        clean_process(parent_pid)

    if debug:
        local_worker_std_console(0)
        return None

    if not skip_confirm:
        input('Confirm execution? 确认执行?')
        input('Confirm execution! 确认执行!')

    def count_down(DELAY):
        """倒计时函数"""
        while DELAY > 0: 
            time.sleep(1); DELAY -= 1; print(f'\rCounting down {DELAY}', end='', flush=True)

    count_down(5)

    future = []
    for ith_run in range(n_run):
        future.append(worker(ith_run))
        count_down(10)

    print('all submitted')
    return future

def objload(file):
    """
    从文件加载 pickle 对象。
    
    参数:
        file: 文件路径
        
    返回:
        反序列化的对象（文件不存在时返回 None）
    """
    import pickle, os
    if not os.path.exists(file): 
        return
    with open(file, 'rb') as f:
        return pickle.load(f)

def clean_byobu_interface(future_list, n_run_mode):
    """
    清理远程服务器的 byobu 会话。
    
    参数:
        future_list: future 列表
        n_run_mode: 运行模式列表
    """
    for ith_run, future in enumerate(future_list):
        from UTIL.exp_helper import get_ssh_sftp
        addr = n_run_mode[ith_run]['addr']
        usr = n_run_mode[ith_run]['usr']
        pwd = n_run_mode[ith_run]['pwd']
        ssh, sftp = get_ssh_sftp(addr, usr, pwd)
        time_mark_only = future['time_mark']
        stdin, stdout, stderr = ssh.exec_command(command='byobu kill-session -t %s'%(time_mark_only), timeout=1)
        print亮紫('byobu kill-session -t %s'%(time_mark_only))
        time.sleep(1)

def fetch_experiment_conclusion(step, future_list, n_run_mode, timeout_hour=4):
    """
    从远程服务器拉取实验结论数据。
    
    等待远程实验完成后，通过 SFTP 下载实验结论 pickle 文件。
    支持超时控制，超时后自动清理 byobu 会话。
    
    参数:
        step: 当前步骤编号
        future_list: future 列表
        n_run_mode: 运行模式列表
        timeout_hour: 超时时间（小时）
        
    返回:
        实验结论列表
    """
    n_run = len(future_list)
    conclusion_list = []

    time_out = timeout_hour * 3600
    time_start = time.time()

    for ith_run, future in enumerate(future_list):
        from UTIL.exp_helper import get_ssh_sftp
        addr = n_run_mode[ith_run]['addr']
        usr = n_run_mode[ith_run]['usr']
        pwd = n_run_mode[ith_run]['pwd']
        ssh, sftp = get_ssh_sftp(addr, usr, pwd)
        
        def remote_exist(remote_file, sftp):
            """检查远程文件是否存在"""
            try:
                sftp.stat(future['conclusion'])
                return True
            except:
                return False
                
        while not remote_exist(future['conclusion'], sftp):
            used_time = time.time() - time_start
            print('Waiting', addr, future['conclusion'], 'Timeout in:', time_out - used_time)
            if used_time > time_out: 
                clean_byobu_interface(future_list, n_run_mode)
                raise TimeoutError
            time.sleep(10)
        if not os.path.exists('./RESULT/AutoRL/'): os.makedirs('./RESULT/AutoRL/')
        sftp.get(future['conclusion'], f'./RESULT/AutoRL/conclusion_{step}_{ith_run}.pkl')
        conclusion_list.append(objload(f'./RESULT/AutoRL/conclusion_{step}_{ith_run}.pkl'))

    clean_byobu_interface(future_list, n_run_mode)
    return conclusion_list
