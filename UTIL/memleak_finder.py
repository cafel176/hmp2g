"""
模块名: memleak_finder
用途: 内存泄漏检测工具，基于 pympler 库的内存差异分析。
说明: 提供快速的内存分配差异对比功能，用于辅助定位 Python 代码中的内存泄漏问题。
"""

from pympler import tracker
tr = tracker.SummaryTracker()

def memdb_print_diff():
    """
    打印内存分配差异报告。
    使用 pympler 的 SummaryTracker 记录当前内存快照，
    并与上一次调用时的快照对比，输出差异信息。
    可用于在可疑代码段前后调用，观察新增的对象类型和数量。
    """
    tr.print_diff()
