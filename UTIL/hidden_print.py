"""
模块名: hidden_print
用途: 提供临时隐藏标准输出(stdout)的上下文管理器。
说明: 用于在不需要显示输出时静默执行代码块，例如在加载某些会产生日志输出的模块时。
"""

import sys, os

class HiddenPrints:
    """
    上下文管理器，用于临时隐藏标准输出。
    在 __enter__ 时将 stdout 重定向到 os.devnull，
    在 __exit__ 时恢复原始 stdout。
    
    使用示例:
        with HiddenPrints():
            # 此处的 print 输出将被隐藏
            print('这行不会显示')
    """
    def __enter__(self):
        """进入上下文：将 stdout 重定向到空设备"""
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文：恢复原始 stdout"""
        sys.stdout.close()
        sys.stdout = self._original_stdout
