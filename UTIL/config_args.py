"""
模块名: config_args
用途: 配置注入系统（核心模块），负责从 JSON 配置文件加载参数并注入到全局配置类。
说明: 这是 HMP 框架的配置系统核心，实现了：
      1. 从 JSON 文件读取实验配置
      2. 将配置注入到对应的 Python 配置类中
      3. 支持链式变量（ChainVar），当依赖变量变化时自动更新
      4. 自动备份实验文件、创建日志目录
      5. 支持临时算法目录的创建和管理
      6. 支持从代码中自动发现所有配置类并导出为 JSON 摘要
"""

import argparse, os, time, func_timeout, re
from ast import Global
from shutil import copyfile, copytree, ignore_patterns, rmtree
from .colorful import *
from .data_struct import remove_prefix, remove_suffix

class ChainVar(object):
    """
    链式变量类。
    
    定义变量之间的依赖关系，当一个变量变化时自动更新依赖它的其他变量。
    使用函数式计算，chain_func 接收 chained_with 中的变量值作为参数。
    
    关键属性:
        chain_func: 链式计算函数
        chained_with: 依赖的变量名列表
    """
    def __init__(self, chain_func, chained_with):
        self.chain_func = chain_func
        self.chained_with = chained_with

class ChainVarSimple(object):
    """
    简化版链式变量类。
    
    使用字符串模板定义变量间的依赖关系，支持类似 cfg.xxx 的表达式。
    例如：chained_with 为 ['n_agents']，chain_func_str 为 "cfg.n_agents * 2"
    
    关键属性:
        chained_with: 依赖的变量名列表（用 $ 符号包裹，如 $n_agents$）
        chain_func_str: 链式计算表达式字符串
    """
    def __init__(self, str):
        self.chained_with = re.findall(re.compile(r'\$(.*?)\$'), str)
        self.chain_func_str = re.sub(r'\$(.*?)\$', r"cfg.\1", str)

def perform_varible_chain_react(cv:ChainVarSimple, cfg):
    """
    执行链式变量的计算。
    通过 exec 执行表达式字符串，计算依赖变量的新值。
    
    参数:
        cv: ChainVarSimple 对象
        cfg: 配置对象
        
    返回:
        计算后的值
    """
    res = [None]    # 使用列表包装，因为 exec 无法直接修改外部作用域的变量
    exec(f'res[0]={cv.chain_func_str}')
    assert res[0] is not None
    return res[0]

# ChainVar 关系的命名必须以 '_cv' 或 '_CV' 结尾
def is_chained_key(key):
    """
    判断配置键是否为链式变量。
    
    参数:
        key: 配置键名
        
    返回:
        (是否为链式变量, 去除后缀后的键名) 元组
    """
    if key.endswith('_cv'):
        return True, remove_suffix(key, '_cv')
    elif key.endswith('_CV'):
        return True, remove_suffix(key, '_CV')
    else:
        return False, key

def prepare_args(vb=True):
    """
    准备并加载所有参数（核心入口函数）。
    
    执行流程：
    1. 解析命令行参数（--cfg 指定配置文件路径）
    2. 读取 JSON 配置文件
    3. 准备临时算法目录（如有需要）
    4. 将配置注入到对应的配置类中
    5. 检查日志路径冲突
    6. 创建日志目录并备份文件
    
    参数:
        vb: 是否输出详细信息（verbose）
        
    返回:
        加载后的 GlobalConfig 对象
    """
    if vb: prepare_tmp_folder()
    parser = argparse.ArgumentParser(description='HMP')
    parser.add_argument('-c', '--cfg', help='Path of the configuration file')
    parser.add_argument('-s', '--skip', action='store_true', help='skip logdir check')
    args, unknown = parser.parse_known_args()
    load_via_json = (hasattr(args, 'cfg') and args.cfg is not None)
    assert load_via_json
    skip_logdir_check = (hasattr(args, 'skip') and (args.skip is not None) and args.skip) or (not vb)

    if len(unknown) > 0 and vb: print亮红('Warning! In json setting mode, %s is ignored'%str(unknown))
    
    import commentjson as json
    if vb: print亮绿('reading configuration at', args.cfg)
    
    with open(args.cfg, encoding='utf8') as f: json_data = json.load(f)
    
    # 检查并准备临时算法目录
    if vb: prepare_alg_tmp_folder(json_data)
    
    # 将 JSON 配置注入到 Python 配置类中
    load_config_via_json(json_data, vb)
    
    # 读取注入后的全局配置
    from config import GlobalConfig as cfg
    
    # 检查日志路径冲突，必要时修改实验名称
    note_name_overide = None
    if not skip_logdir_check: 
        note_name_overide = check_experiment_log_path(cfg.logdir)
        if note_name_overide is not None: 
            override_config_file('config.py->GlobalConfig', {'note':note_name_overide}, vb)
    
    # 创建日志目录
    if not os.path.exists(cfg.logdir): os.makedirs(cfg.logdir)
    
    # 备份实验的关键文件
    if (not cfg.recall_previous_session) and vb: 
        copyfile(args.cfg, '%s/experiment.jsonc'%cfg.logdir)
        if not os.path.exists('%s/raw_exp.jsonc'%cfg.logdir):
            copyfile(args.cfg, '%s/raw_exp.jsonc'%cfg.logdir)
        backup_files(cfg.backup_files, cfg.logdir, args.cfg)
        cfg.machine_info = register_machine_info(cfg.logdir)
    
    # 标记配置已就绪
    cfg.cfg_ready = True
    return cfg

def load_config_via_json(json_data, vb):
    """
    从 JSON 数据加载配置到对应的 Python 配置类。
    
    遍历 JSON 中的每个配置组，将其注入到对应的 Python 类中。
    同时检查配置之间的依赖关系。
    
    参数:
        json_data: JSON 配置数据字典
        vb: 是否输出详细信息
    """
    for cfg_group in json_data:
        if cfg_group == 'config.py->GlobalConfig': random_seed_warning(json_data[cfg_group])
        dependency = override_config_file(cfg_group, json_data[cfg_group], vb)
        if dependency is not None:
            for dep in dependency:
                assert any([dep in k for k in json_data.keys()]), 'Arg check failure, There is something missing!'
    check_config_relevence(json_data)
    return None

def override_config_file(cfg_group, new_cfg, vb):
    """
    将 JSON 配置覆盖到指定的 Python 配置类。
    
    根据 cfg_group 的格式（如 'config.py->GlobalConfig'）定位到对应的
    Python 文件和类，然后将 new_cfg 中的每个配置项注入到该类中。
    支持链式变量的自动更新。
    
    参数:
        cfg_group: 配置组标识，格式为 '文件名->类名'
        new_cfg: 新的配置值字典
        vb: 是否输出详细信息
        
    返回:
        依赖的配置组列表（如果有），否则返回 None
    """
    import importlib
    assert '->' in cfg_group
    str_pro = '------------- %s -------------'%cfg_group
    if vb:  print绿(str_pro)
    file_, class_ = cfg_group.split('->')
    if '.py' in file_: 
        if file_.endswith('.py'): file_ = file_[:-3]    # 移除 .py 后缀
    default_configs = getattr(importlib.import_module(file_), class_)
    for key in new_cfg:
        if new_cfg[key] is None: continue
        my_setattr(conf_class=default_configs, key=key, new_value=new_cfg[key], vb=vb)
    altered_cv = secure_chained_vars(default_configs, new_cfg, vb)
    if vb:
        print绿(''.join(['-']*len(str_pro)),)
        arg_summary(default_configs, new_cfg, altered_cv)
        print绿(''.join(['-']*len(str_pro)),'\n\n\n')
    if 'TEAM_NAMES' in new_cfg:
        return [item.split('->')[0] for item in new_cfg['TEAM_NAMES'] if not item.startswith('TEMP')]
    return None

def secure_chained_vars(default_cfg, new_cfg, vb):
    """
    安全地处理链式变量。
    
    当链式变量的依赖变量发生变化时，自动重新计算链式变量的值。
    
    参数:
        default_cfg: 默认配置类
        new_cfg: 新的配置值字典
        vb: 是否输出详细信息
        
    返回:
        被修改的链式变量名列表
    """
    default_cfg_dict = default_cfg.__dict__
    altered_cv = []
    for key in default_cfg_dict:
        is_chain, o_key = is_chained_key(key)
        if not is_chain: continue
        if o_key in new_cfg: continue  # 如果原始变量也被覆盖，不触发链式更新
        assert hasattr(default_cfg, o_key), ('twin var does not have original')
        chain_var = getattr(default_cfg, key)   
        need_reflesh = False
        for chain_by_var in chain_var.chained_with:
            if chain_by_var in new_cfg: need_reflesh = True
        if not need_reflesh: continue
        if isinstance(chain_var, ChainVarSimple): 
            replace_item = perform_varible_chain_react(cv=chain_var, cfg=default_cfg)
        else:
            replace_item = chain_var.chain_func(*[getattr(default_cfg, v) for v in chain_var.chained_with])
        original_item = getattr(default_cfg, o_key)
        if vb: print靛('[config] warning, %s is chained by %s, automatic modifying:'%(o_key,
                            str(chain_var.chained_with)), original_item, '-->', replace_item)
        setattr(default_cfg, o_key, replace_item)
        altered_cv.append(o_key)
    return altered_cv

def check_config_relevence(json_data):
    """
    检查配置的相关性：确保环境选择与环境配置匹配。
    
    参数:
        json_data: JSON 配置数据
    """
    env_name = json_data['config.py->GlobalConfig']['env_name']
    env_path = json_data['config.py->GlobalConfig']['env_path']
    for key in json_data.keys():
        if 'MISSION' in key: assert env_path in key, ('configering wrong env!')

def random_seed_warning(json_data):
    """
    如果未指定随机种子，给出警告。
    
    参数:
        json_data: JSON 配置数据
    """
    if 'seed' not in json_data:
        from config import GlobalConfig as cfg
        print亮红('Random seed not given, using %d'%cfg.seed)
        time.sleep(5)

def prepare_tmp_folder():
    """
    准备临时文件夹。
    创建本地 TEMP 目录和全局临时目录（用于 GPU 锁和端口查找）。
    """
    def init_dir(dir):
        if not os.path.exists(dir):  os.makedirs(dir)
    local_temp_folder = './TEMP'
    global_temp_folder = os.path.expanduser('~/HmapTemp')
    init_dir(local_temp_folder)
    init_dir(global_temp_folder+'/GpuLock')
    init_dir(global_temp_folder+'/PortFinder')

def prepare_alg_tmp_folder(json_data):
    """
    准备临时算法目录。
    
    支持将算法目录镜像为 TEMP 开头的临时目录，用于实验期间对算法代码的
    只读使用。这确保了实验的可复现性——算法代码在实验期间不会被意外修改。
    
    参数:
        json_data: JSON 配置数据
    """
    try:
        mission_key = [k for k in json_data.keys() if k.startswith('MISSION')][0]
        TEAM_NAMES = json_data[mission_key]['TEAM_NAMES']
        for tname in TEAM_NAMES:
            if not tname.startswith('TEMP'): continue
            path = tname.split('->')[0].replace('.','/')
            trace_success = False
            max_depth = 5
            for _ in range(max_depth):
                parent = os.path.relpath(path+'/..')
                if os.path.basename(parent) == 'ALGORITHM': 
                    src_path = os.path.relpath(path, start=os.path.relpath(parent+'/..'))
                    trace_success = True
                    break
                path = parent
            if trace_success:
                import glob
                from stat import S_IREAD, S_IRGRP, S_IROTH, S_IWRITE
                def readonly_handler(func, path, execinfo):
                    try:
                        os.chmod(path, S_IWRITE)
                        func(path)
                    except:
                        pass
                    return
                rmtree(path, onerror=readonly_handler)
                print亮绿(f'[config] Copying mirror algorithm from {src_path} to {path}')
                copytree(src_path, path)
                # 将镜像文件设为只读，防止实验过程中被修改
                for f in glob.glob(path+'/**/*.py', recursive=True): os.chmod(f, S_IREAD|S_IRGRP|S_IROTH)
    except:
        print亮红('[config] Errors occurs when executing prepare_alg_tmp_folder')
        time.sleep(5)
        return

def register_machine_info(logdir):
    """
    注册机器信息到日志目录。
    记录主机 IP、实验 UUID、运行路径、启动时间等信息到 info.json 文件。
    
    参数:
        logdir: 日志目录路径
        
    返回:
        机器信息字典
    """
    import socket, json, subprocess, uuid
    from .network import get_host_ip
    info = {
        'HostIP': get_host_ip(),
        'ExpUUID': uuid.uuid1().hex,
        'RunPath': os.getcwd(),
        'StartDateTime': time.strftime("%Y-%m-%d %H-%M-%S", time.localtime())
    }
    try:
        info['DockerContainerHash'] = subprocess.getoutput(r'cat /proc/self/cgroup | grep -o -e "docker/.*"| head -n 1 |sed "s/docker\\/\\(.*\\)/\\1/" |cut -c1-12')
    except: 
        info['DockerContainerHash'] = 'None'
    with open('%s/info.json'%logdir, 'w+') as f:
        json.dump(info, f, indent=4)
    return info

def backup_files(files, logdir, jsonfile):
    """
    备份实验关键文件到日志目录。
    
    支持远程备份操作（通过 cfg.remote_server_ops 配置）和本地备份。
    
    参数:
        files: 需要备份的文件/目录路径列表
        logdir: 日志目录路径
        jsonfile: JSON 配置文件路径
    """
    from config import GlobalConfig as cfg
    if cfg.remote_server_ops != "":
        remote_server_ops = cfg.remote_server_ops.replace("LOCALFILE", jsonfile).replace(
            "REMOTEFILE", 
            time.strftime("%Y_%m_%d_%H_%M_%S__", time.localtime())+ cfg.note  + '__' + os.path.basename(jsonfile))
        os.popen(remote_server_ops)
    
    for file in files:
        if os.path.isfile(file):
            print绿('[config] Backup File:',file)
            bkdir = '%s/backup_files/'%logdir
            if not os.path.exists(bkdir): os.makedirs(bkdir)
            copyfile(file, '%s/%s'%(bkdir, os.path.basename(file)))
        else:
            print亮绿('[config] Backup Folder:',file)
            assert os.path.isdir(file), ('cannot find', file)
            copytree(file, '%s/backup_files/%s'%(logdir, os.path.basename(file)), 
                dirs_exist_ok=True, ignore=ignore_patterns("__pycache__"))
    return 

def check_experiment_log_path(logdir):
    """
    检查实验日志路径是否已存在，如果存在则询问用户是否覆盖或重命名。
    
    参数:
        logdir: 日志目录路径
        
    返回:
        新的实验名称（如果用户选择重命名），否则返回 None
    """
    res = None
    if os.path.exists(logdir):
        if os.path.exists(logdir+'test_stage'): return None
        print亮红('Current log path:', logdir)
        print亮红('Warning! you will overwrite old logs if continue!')
        print亮红("Pause for 60 seconds before continue (or press Enter to confirm!)")
        try:
            res = askChoice()
            if res == '': res = None
        except func_timeout.exceptions.FunctionTimedOut as e:
            res = None
    return res

@func_timeout.func_set_timeout(60)
def askChoice():
    """
    带有 60 秒超时的用户输入函数。
    用于在日志路径冲突时等待用户选择。
    """
    return input('>>')

def arg_summary(config_class, modify_dict = {}, altered_cv = []):
    """
    打印配置参数的摘要信息。
    使用不同颜色区分：绿色为默认值、红色为被覆盖的值、靛色为链式变量自动更新的值。
    
    参数:
        config_class: 配置类
        modify_dict: 被修改的参数字典
        altered_cv: 被链式变量自动更新的参数名列表
    """
    for key in config_class.__dict__: 
        if '__' in key: continue
        is_chain, _ = is_chained_key(key)
        if is_chain: continue
        if (not key in modify_dict) or (modify_dict[key] is None): 
            if key not in altered_cv: 
                print绿(key.center(25), '-->', str(getattr(config_class,key)))
            else: 
                print靛(key.center(25), '-->', str(getattr(config_class,key)))
        else: 
            print红(key.center(25), '-->', str(getattr(config_class,key)))

def my_setattr(conf_class, key, new_value, vb):
    """
    安全地设置配置类的属性值，自动进行类型转换。
    
    支持的类型转换：
    - float: 从字符串转换为 float
    - bool: 从 'True'/'False' 字符串转换为 bool
    - int: 从字符串转换为 int
    - str/list/dict: 直接赋值
    
    参数:
        conf_class: 配置类
        key: 属性名
        new_value: 新值
        vb: 是否输出详细信息
    """
    assert hasattr(conf_class, key), (conf_class, 'has no such config item: **%s**'%key)
    setting_name = key
    replace_item = new_value
    original_item = getattr(conf_class, setting_name)
    if vb: print绿('[config] override %s:'%setting_name, original_item, '-->', replace_item)
    if isinstance(original_item, float):
        replace_item = float(replace_item)
    elif isinstance(original_item, bool):
        if replace_item == 'True':
            replace_item = True
        elif replace_item == 'False':
            replace_item = False
        elif isinstance(replace_item, bool):
            replace_item = replace_item
        else:
            assert False, ('enter True or False, but have:', replace_item)
    elif isinstance(original_item, int):
        assert int(replace_item) == float(replace_item), ("warning, this var **%s** has an int default, but given a float override!"%key)
        replace_item = int(replace_item)
    elif isinstance(original_item, str):
        replace_item = replace_item
    elif isinstance(original_item, list):
        assert isinstance(replace_item, list)
    elif isinstance(original_item, dict):
        assert isinstance(replace_item, dict)
    else:
        assert False, ('not support this type')
    setattr(conf_class, setting_name, replace_item)
    return

def find_all_conf():
    """
    自动发现项目中所有标记了 ADD_TO_CONF_SYSTEM 的配置类。
    
    扫描项目中的所有 .py 文件，查找包含 'ADD_TO_CONF_SYSTEM' 标记的类定义。
    
    返回:
        配置类信息列表，每项包含 line、file、class_name、class 字段
    """
    import glob
    py_script_list = glob.glob('./**/*.py', recursive=True)
    conf_class_gather = []
    for python_file in py_script_list:
        with open(python_file,encoding='UTF-8') as f:
            lines = f.readlines()
        for line in lines:
            if 'ADD_TO_CONF_SYSTEM' not in line: continue
            if 'class ' not in line: continue
            conf_class_gather.append({'line':line, 'file':python_file})
    def getBetween(str, str1, str2):
        strOutput = str[str.find(str1)+len(str1):str.find(str2)]
        return strOutput
    for target in conf_class_gather:
        class_name = getBetween(target['line'], 'class ', '(')
        target['class_name'] = class_name
        target['file'] = target['file'].replace('/', '.').replace('..', '')
        import importlib
        target['class'] = getattr(importlib.import_module(target['file'].replace('.py', '')), class_name)
    return conf_class_gather

def make_json(conf_list):
    """
    将发现的配置类及其当前值导出为 JSON 文件。
    生成的 all_conf.json 文件包含了所有配置项的当前值摘要。
    
    参数:
        conf_list: find_all_conf() 返回的配置类信息列表
    """
    import json
    out = {}
    for conf in conf_list:
        local_conf = {}
        config_class = conf['class']
        for key in config_class.__dict__: 
            if '__' in key: continue
            is_chain, _ = is_chained_key(key)
            if is_chain: continue
            item_to_be_serialize = getattr(config_class, key)
            try:
                json.dumps(item_to_be_serialize)
            except:
                item_to_be_serialize = '[cannot be json]' + str(item_to_be_serialize)
            local_conf[key] = item_to_be_serialize
        out[conf['file']] = local_conf
    with open('all_conf.json', 'w') as f:
        json.dump(out, f, indent=4)
        print亮紫('the conf summary is successfully saved to all_conf.json')

if __name__ == '__main__':
    conf_list = find_all_conf()
    res_json = make_json(conf_list)
