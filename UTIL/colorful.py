"""
模块名: colorful
用途: 提供带颜色的终端打印函数，支持多种颜色的标准/亮色打印。
说明: 在 Linux 下直接使用 ANSI 转义码控制终端颜色输出；
      在 Windows 下使用 colorama 库进行初始化以支持 ANSI 转义码。
      当标准输出被重定向到文件时，自动退化为普通 print 以避免日志文件混乱。
"""

import platform
from sys import stdout

if platform.system()=="Linux":
    pass  # Linux 原生支持 ANSI 转义码
else: 
    from colorama import init
    init()  # Windows 下初始化 colorama 以支持 ANSI 转义码

# Do you like the elegance of Chinese characters?

# ----- 标准颜色打印函数（0; 表示正常亮度）-----
def print红(*kw,**kargs):
    """以红色打印输出"""
    print("\033[0;31m",*kw,"\033[0m",**kargs)
def print绿(*kw,**kargs):
    """以绿色打印输出"""
    print("\033[0;32m",*kw,"\033[0m",**kargs)
def print黄(*kw,**kargs):
    """以黄色打印输出"""
    print("\033[0;33m",*kw,"\033[0m",**kargs)
def print蓝(*kw,**kargs):
    """以蓝色打印输出"""
    print("\033[0;34m",*kw,"\033[0m",**kargs)
def print紫(*kw,**kargs):
    """以紫色打印输出"""
    print("\033[0;35m",*kw,"\033[0m",**kargs)
def print靛(*kw,**kargs):
    """以靛色（青色）打印输出"""
    print("\033[0;36m",*kw,"\033[0m",**kargs)

# ----- 亮色打印函数（1; 表示高亮/加粗）-----
def print亮红(*kw,**kargs):
    """以亮红色（加粗）打印输出"""
    print("\033[1;31m",*kw,"\033[0m",**kargs)
def print亮绿(*kw,**kargs):
    """以亮绿色（加粗）打印输出"""
    print("\033[1;32m",*kw,"\033[0m",**kargs)
def print亮黄(*kw,**kargs):
    """以亮黄色（加粗）打印输出"""
    print("\033[1;33m",*kw,"\033[0m",**kargs)
def print亮蓝(*kw,**kargs):
    """以亮蓝色（加粗）打印输出"""
    print("\033[1;34m",*kw,"\033[0m",**kargs)
def print亮紫(*kw,**kargs):
    """以亮紫色（加粗）打印输出"""
    print("\033[1;35m",*kw,"\033[0m",**kargs)
def print亮靛(*kw,**kargs):
    """以亮靛色/青色（加粗）打印输出"""
    print("\033[1;36m",*kw,"\033[0m",**kargs)

# ----- 以下为重复定义（兼容旧版用法）-----
# （注意：以下函数与上面同名函数重复，后续定义会覆盖前面的）
# 保留它们是出于兼容性考虑
def print亮红(*kw,**kargs):
    print("\033[1;31m",*kw,"\033[0m",**kargs)
def print亮绿(*kw,**kargs):
    print("\033[1;32m",*kw,"\033[0m",**kargs)
def print亮黄(*kw,**kargs):
    print("\033[1;33m",*kw,"\033[0m",**kargs)
def print亮蓝(*kw,**kargs):
    print("\033[1;34m",*kw,"\033[0m",**kargs)
def print亮紫(*kw,**kargs):
    print("\033[1;35m",*kw,"\033[0m",**kargs)
def print亮靛(*kw,**kargs):
    print("\033[1;36m",*kw,"\033[0m",**kargs)
    
# ----- 英文别名（方便不习惯中文函数名的用户）-----
print_red = print红
print_green = print绿
print_yellow = print黄
print_blue = print蓝
print_purple = print紫
print_indigo = print靛

print_bold_red = print亮红
print_bold_green = print亮绿
print_bold_yellow = print亮黄
print_bold_blue = print亮蓝
print_bold_purple = print亮紫
print_bold_indigo = print亮靛
    
if not stdout.isatty():
    # 如果 stdout 被重定向到文件，禁用颜色转义码以避免日志文件混乱
    print红 = print
    print绿 = print
    print黄 = print
    print蓝 = print
    print紫 = print
    print靛 = print
    print亮红 = print
    print亮绿 = print
    print亮黄 = print
    print亮蓝 = print
    print亮紫 = print
    print亮靛 = print
    print_red = print
    print_green = print
    print_yellow = print
    print_blue = print
    print_purple = print
    print_indigo = print
    print_bold_red = print
    print_bold_green = print
    print_bold_yellow = print
    print_bold_blue = print
    print_bold_purple = print
    print_bold_indigo = print
