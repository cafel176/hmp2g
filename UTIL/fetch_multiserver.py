"""
模块名: fetch_multiserver
用途: 多服务器实验结果自动拉取工具。
说明: 通过 SSH/SFTP 连接到多个远程实验服务器，扫描指定日期之后的实验目录，
      自动下载实验结果到本地 fetch/ 目录。
"""

from UTIL.exp_helper import get_ssh_sftp
from UTIL.colorful import *
import time,os

'''
Fetch experiment results from worker servers
从工作节点服务器拉取实验结果
'''

# 远程服务器配置列表（地址、用户名、密码）
n_run_mode = [
    {   # @3
        "addr": "172.18.116.149:2233",
        "usr": "fuqingxu",
        "pwd": "clara"
    }
]

download_dir = './fetch/'                          # 本地下载目录
after_date = '2022-03-22-17-22-00'                 # 仅拉取此日期之后的实验
consider_days = None                                # 自动计算的考虑天数范围

info_list = {}
to_download = {}
for ith_run in range(len(n_run_mode)):
    addr = n_run_mode[ith_run]['addr']
    usr = n_run_mode[ith_run]['usr']
    pwd = n_run_mode[ith_run]['pwd']
    ssh, sftp = get_ssh_sftp(addr, usr, pwd)
    experiments_path = sftp.listdir(path='./MultiServerMission/')
    # 将实验列表按时间从最早到最晚排序
    experiments_path = reversed(sorted(experiments_path))
    for index, exp_time in enumerate(experiments_path):
        time_then = time.mktime(time.strptime(exp_time,"%Y-%m-%d-%H-%M-%S"))
        time_now = time.mktime(time.localtime())
        diff_time_days = (time_now - time_then)/3600/24
        if consider_days is None:
            consider_days = (time_now - time.mktime(time.strptime(after_date,"%Y-%m-%d-%H-%M-%S")))/3600/24
        if diff_time_days > consider_days: continue  # 跳过超出时间范围的实验
        path_ckpt = './MultiServerMission/%s/src/RESULT/'%exp_time
        try:
            list_of_sub_exp = sftp.listdir(path=path_ckpt)
        except:
            print('No RESULT directory found!')
            continue
        key = str(ith_run)+'-'+str(index)
        print亮绿(key,':',exp_time)
        for sep in list_of_sub_exp:
            print亮紫('\t- ',sep)
        info_list[key] = {'ith_run':ith_run, 'index':index, 'path':path_ckpt}
        target_path = (download_dir+'/%s/'%exp_time.replace(':','-'))
        try:
            os.mkdir(target_path)
            sftp.get_dir(source=path_ckpt,target=target_path)   # 下载实验结果
        except BaseException as e:
            print('This directory already exists, skipping:', target_path)

print('download complete')
