"""
模块名: data_struct
用途: 提供基础数据结构和字符串处理辅助函数。
说明: 包含一个去重列表容器 UniqueList，以及字符串前缀/后缀去除工具函数。
"""

class UniqueList():
    """
    去重列表容器。
    确保列表中的元素唯一性，提供去重添加和扩展功能。
    支持迭代器和长度查询，行为类似标准列表但自动去重。
    
    关键属性:
        _list: 内部存储列表
    """
    def __init__(self, list_input=None):
        """
        初始化去重列表。
        
        参数:
            list_input: 可选，初始列表，其中的重复元素会被自动去重
        """
        self._list = []
        if list_input is not None:
            self.extend_unique(list_input)
    
    def append_unique(self, item):
        """
        添加元素到列表末尾（如果元素已存在则跳过）。
        
        参数:
            item: 待添加的元素
            
        返回:
            如果成功添加返回 True，元素已存在返回 False
        """
        if item in self._list:
            return False
        else:
            self._list.append(item)
    
    def extend_unique(self, list_input):
        """
        批量添加多个元素（自动去重）。
        
        参数:
            list_input: 元素列表
        """
        for item in list_input:
            self.append_unique(item)
    
    def has(self, item):
        """检查元素是否已在列表中"""
        return (item in self._list)
    
    def len(self):
        """返回列表长度"""
        return len(self._list)
    
    def __len__(self):
        """支持 len() 函数"""
        return len(self._list)

    def get(self):
        """获取内部列表"""
        return self._list

    def __iter__(self):
        """支持迭代"""
        return self._list.__iter__()

def remove_suffix(s, sub):
    """
    移除字符串末尾的子串。
    
    参数:
        s: 原始字符串
        sub: 需要移除的后缀
        
    返回:
        移除后缀后的字符串，如果不以该后缀结尾则返回原字符串
    """
    return s[:-len(sub)] if s.endswith(sub) else s

def remove_prefix(s, sub):
    """
    移除字符串开头的子串。
    
    参数:
        s: 原始字符串
        sub: 需要移除的前缀
        
    返回:
        移除前缀后的字符串，如果不以该前缀开头则返回原字符串
    """
    return s[len(sub):] if s.startswith(sub) else s
