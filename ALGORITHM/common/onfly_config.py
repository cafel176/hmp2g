"""
飞行中配置模块
定义 ConfigOnFly 类，支持在训练运行时通过文件动态修改配置参数。
"""
import os, time, torch, traceback, shutil
from config import GlobalConfig
from UTIL.colorful import *

class ConfigOnFly():
    """飞行中配置管理器
    
    通过读取外部文件（cmd_io.txt）中的命令，在训练运行时动态修改配置。
    支持实时执行 Python 命令。
    
    关键属性:
        input_file_dir (str): 命令输入文件路径
    """
    def _create_config_fly(self):
        """创建命令输入文件
        
        如果文件不存在，在日志目录下创建 cmd_io.txt。
        """
        logdir = GlobalConfig.logdir
        self.input_file_dir = '%s/cmd_io.txt' % logdir
        if not os.path.exists(self.input_file_dir):
            with open(self.input_file_dir, 'w+', encoding='utf8') as f: f.writelines(["# Write cmd at next line: ", ""])

    def _config_on_fly(self):
        """执行飞行中配置
        
        读取 cmd_io.txt 文件，逐行执行其中的 Python 命令。
        已执行的命令会被注释标记。
        """
        if not os.path.exists(self.input_file_dir): return

        with open(self.input_file_dir, 'r', encoding='utf8') as f:
            cmdlines = f.readlines()

        cmdlines_writeback = []
        any_change = False

        for cmdline in cmdlines:
            if cmdline.startswith('#') or cmdline=="\n" or cmdline==" \n":
                cmdlines_writeback.append(cmdline)
            else:
                any_change = True
                try:
                    print亮绿('[foundation.py] ------- executing: %s ------'%cmdline)
                    exec(cmdline)
                    cmdlines_writeback.append('# [execute successfully]\t'+cmdline)
                except:
                    print红(traceback.format_exc())
                    cmdlines_writeback.append('# [execute failed]\t'+cmdline)

        if any_change:
            with open(self.input_file_dir, 'w+', encoding='utf8') as f:
                f.writelines(cmdlines_writeback)
