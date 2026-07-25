"""
模块：动作集编码/解码（actionset_v3）
提供动作字符串与数字编码之间的转换。
用于在 HMP 和 UE 之间传输动作数据。
"""
import numpy as np
ActDigitLen = 100
def strActionToDigits(act_string):
    """将动作字符串转换为数字数组。"""
    t = [ord(c) for c in act_string]
    d_len = len(t)
    assert d_len <= ActDigitLen, ("Action string is tooo long! Don't be wordy. Or you can increase ActDigitLen above.")
    pad = [-1 for _ in range(ActDigitLen-d_len)]
    return (t+pad)

def digitsToStrAction(digits):
    """将数字数组还原为动作字符串。"""
    if all([a==0 for a in digits]): return 'ActionSet3::N/A;N/A'
    arr = [chr(d) for d in digits.astype(int) if d >= 0]
    return ''.join(arr)
