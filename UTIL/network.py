"""
模块名: network
用途: 网络通信模块，提供多种进程间通信（IPC）和网络通信的实现。
说明: 支持 UDP/TCP 协议、Unix Domain Socket、流式数据包分割协议
      （Fox-Protocol）等多种通信方式。包含服务端和客户端的完整实现，
      支持字节流、字符串、pickle 对象等多种数据格式。
"""

import socket, threading, pickle, uuid, os, atexit, time, json, psutil
from UTIL.file_lock import FileLock
port_finder = os.path.expanduser('~/HmapTemp') + '/PortFinder/find_free_port_no_repeat.json'

def check_pid(pid):
    """检查进程 ID 是否存在"""
    return psutil.pid_exists(pid)

def find_free_port():
    """
    查找系统空闲端口。
    
    使用 socket 绑定到端口 0 让系统自动分配空闲端口。
    
    返回:
        空闲端口号
    """
    from contextlib import closing
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(('', 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]

def find_free_port_no_repeat():
    """
    查找不重复的空闲端口（带锁和注册机制）。
    
    通过文件锁和注册文件确保同一个端口不会被两个进程同时使用。
    在程序退出时会自动释放端口。
    
    返回:
        (端口号, 释放函数) 元组
    """
    fp = port_finder
    def read():
        """读取端口注册文件"""
        if not os.path.exists(fp):
            with open(fp, "w") as f: pass
        try:
            with open(fp, "r+") as f: ports_to_be_taken = json.load(f)
        except:
            ports_to_be_taken = {}
        return ports_to_be_taken
    
    def write(ports_to_be_taken):
        """写入端口注册文件（清理已过期的记录）"""
        for port in list(ports_to_be_taken.keys()):
            if not check_pid(ports_to_be_taken[port]['pid']):
                ports_to_be_taken.pop(port)
                print('removing dead item', port)
        with open(fp, "w") as f:
            json.dump(ports_to_be_taken, fp=f)

    with FileLock(fp+'.lock'):
        ports_to_be_taken = read()
        while True:
            new_port = find_free_port()
            if str(new_port) not in ports_to_be_taken:
                break
            else:
                print('port taken, change another')
        print('find port:', new_port)

        ports_to_be_taken[str(new_port)] = {
            'time': time.time(),
            'pid': os.getpid(),
        } 
        write(ports_to_be_taken)

    def release_fn(port):
        """释放端口注册"""
        with FileLock(fp+'.lock'):
            ports_to_be_taken = read()
            if str(port) in ports_to_be_taken: 
                ports_to_be_taken.pop(str(port))
            else:
                pass
            write(ports_to_be_taken)
        return release_fn
    
    import atexit
    atexit.register(release_fn, port=new_port)

    return new_port, release_fn

def get_host_ip():
    """
    获取本机 IP 地址。
    
    通过连接 8.8.8.8 的 UDP 套接字获取本机网络接口的 IP 地址。
    
    返回:
        本机 IP 地址字符串
    """
    ip = None
    try:
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        s.connect(('8.8.8.8',80))
        ip=s.getsockname()[0]
    finally:
        s.close()
    return ip

BUFSIZE = 10485760  # 10MB 的接收缓冲区大小
DEBUG_NETWORK = False

# ==================== UDP 通信（IPv4）====================

class UdpServer:
    """
    UDP 服务器（IPv4）。
    
    基于 UDP 协议的单次请求-响应服务器，接收一个数据报并回复。
    支持 bytes、str、pickle 三种数据格式。
    
    关键属性:
        ip_port: 服务器地址 (ip, port) 元组
        server: UDP socket 对象
        most_recent_client: 最近一次通信的客户端地址
    """
    def __init__(self, ip_port, obj='bytes') -> None:
        """
        初始化 UDP 服务器。
        
        参数:
            ip_port: 服务器地址 (ip, port) 元组
            obj: 数据传输格式（'bytes' 原始字节, 'str' 字符串, 'pickle' 序列化对象）
        """
        self.ip_port = ip_port
        self.server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.server.bind(self.ip_port)
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        return

    def wait_next_dgram(self):
        """等待接收下一个数据报"""
        data, self.most_recent_client = self.server.recvfrom(BUFSIZE)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data :', data)
        return data

    def reply_last_client(self, data):
        """回复最近一次通信的客户端"""
        assert self.most_recent_client is not None
        if DEBUG_NETWORK: print('reply_last_client :', self.most_recent_client, ' data :', data)
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.server.sendto(data, self.most_recent_client)
        return

    def __del__(self):
        self.server.close()
        return

class UdpTargetedClient:
    """
    UDP 客户端（IPv4）。
    
    向指定服务器发送数据报并可选等待回复。
    支持 bytes、str、pickle 三种数据格式。
    
    关键属性:
        target_ip_port: 目标服务器地址
        client: UDP socket 对象
    """
    def __init__(self, target_ip_port, obj='bytes') -> None:
        self.target_ip_port = target_ip_port
        self.client = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        return

    def send_dgram_to_target(self, data):
        """向目标发送数据报（不等待回复）"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.client.sendto(data, self.target_ip_port)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.target_ip_port, ' data :', data)
        return

    def send_and_wait_reply(self, data):
        """向目标发送数据报并等待回复"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.client.sendto(data, self.target_ip_port)
        data, _ = self.client.recvfrom(BUFSIZE)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.target_ip_port, ' data :', data)
        return data

# ==================== UDP 通信（Unix Domain Socket）====================

class UnixUdpServer:
    """
    Unix Domain Socket UDP 服务器。
    
    基于 Unix Domain Socket 的 UDP 服务器，用于同一台机器上的进程间通信。
    比 IPv4 UDP 效率更高，无需端口分配。
    """
    def __init__(self, unix_path, obj='bytes') -> None:
        try: os.makedirs(os.path.dirname(unix_path))
        except: pass
        self.unix_path = unix_path
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.server.bind(self.unix_path)
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        return

    def wait_next_dgram(self):
        data, self.most_recent_client = self.server.recvfrom(BUFSIZE)
        if DEBUG_NETWORK: print('self.most_recent_client',self.most_recent_client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data :', data)
        return data

    def reply_last_client(self, data):
        assert self.most_recent_client is not None
        if DEBUG_NETWORK: print('reply_last_client :', self.most_recent_client, ' data :', data)
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.server.sendto(data, self.most_recent_client)
        return

    def __del__(self):
        self.server.close()
        os.unlink(self.unix_path)
        return

class UnixUdpTargetedClient:
    """
    Unix Domain Socket UDP 客户端。
    
    向指定的 Unix Domain Socket 服务器发送数据报。
    """
    def __init__(self, target_unix_path, self_unix_path=None, obj='bytes') -> None:
        self.target_unix_path = target_unix_path
        if self_unix_path is not None:
            self.self_unix_path = self_unix_path  
        else:
            self.self_unix_path = target_unix_path+'_client_'+uuid.uuid1().hex[:5]
        self.client = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.client.bind(self.self_unix_path)
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        return

    def send_dgram_to_target(self, data):
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.client.sendto(data, self.target_unix_path)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.target_unix_path, ' data :', data)
        return

    def send_and_wait_reply(self, data):
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.client.sendto(data, self.target_unix_path)
        data, _ = self.client.recvfrom(BUFSIZE)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.target_unix_path, ' data :', data)
        return data
    
    def __del__(self):
        self.client.close()
        os.unlink(self.self_unix_path)
        return

# ==================== 流式数据包分割协议（Fox-Protocol）====================

class StreamingPackageSep:
    """
    流式数据包分割器（Fox 协议）。
    
    在 TCP 流式传输中，用于将连续的数据流分割为独立的数据包。
    使用特殊的分隔符标记数据包的边界，支持接收不完整的数据片段
    并在数据到达时自动组装。
    
    关键属性:
        buff: 接收缓冲区列表
        myEOF: 数据包结束标记（分隔符）
    """
    def __init__(self):
        self.buff = [b'']
        self.myEOF = b'\xaa\x55\xaaHMP\xaa\x55'    # 数据包分隔符（使用 010101 或 101010 模式的字节）

    def lower_send(self, data, connection):
        """
        底层发送：在数据末尾添加分隔符后发送。
        
        参数:
            data: 要发送的字节数据
            connection: socket 连接对象
        """
        if DEBUG_NETWORK: assert self.myEOF not in data, 'This is (almost) not possible!'
        data = data + self.myEOF
        if DEBUG_NETWORK: print('data length:', len(data))
        connection.send(data)

    def lowest_recv(self, connection):
        """
        底层接收：从连接中读取数据，按分隔符分割成独立数据包。
        
        参数:
            connection: socket 连接对象
            
        返回:
            已完成的独立数据包列表
        """
        while True:
            recvData = connection.recv(BUFSIZE)
            split_res = recvData.split(self.myEOF)
            assert len(split_res) != 0
            if len(split_res) == 1:
                # 没有分隔符，说明数据不完整，追加到缓冲区末尾
                self.buff[-1] = self.buff[-1] + split_res[0]
                if self.myEOF in self.buff[-1]: self.handle_flag_breakdown()
            else:
                n_split = len(split_res)
                for i, r in enumerate(split_res):
                    self.buff[-1] = self.buff[-1] + r
                    if i == 0 and (self.myEOF in self.buff[-1]): 
                        self.handle_flag_breakdown()
                    if i != n_split-1: 
                        self.buff.append(b'')
                    else:  
                        if r == b'': continue
            if len(self.buff)>=2:
                buff_list = self.buff[:-1]  
                self.buff = self.buff[-1:]
                return buff_list

    def lower_recv(self, connection, expect_single=True):
        """
        底层接收（封装）。
        
        参数:
            connection: socket 连接对象
            expect_single: 是否期望只收到单个数据包
            
        返回:
            (数据, 连接) 或 (数据列表, 连接)
        """
        buff_list = self.lowest_recv(connection)
        if expect_single:
            assert len(buff_list) == 1, ('一次拿到了多帧数据, 但expect_single=True, 触发错误.', buff_list)
            return buff_list[0], connection
        else:
            return buff_list, connection

    def handle_flag_breakdown(self):
        """
        处理分隔符出现在缓冲区中间的情况。
        将缓冲区按分隔符分割，已完成的放入 buff 列表，未完成的留在缓冲区末尾。
        """
        split_ = self.buff[-1].split(self.myEOF)
        assert len(split_)==2
        self.buff[-1] = split_[0]
        self.buff.append(b'')
        self.buff[-1] = split_[1]
        return

# ==================== TCP 通信（Unix Domain Socket）====================

class UnixTcpServerP2P(StreamingPackageSep):
    """
    Unix Domain Socket TCP 服务器（点对点）。
    
    基于 Unix Domain Socket 的 TCP 服务器，支持一次连接多次请求-响应。
    适用于同一台机器上两个进程间的高效通信。
    """
    def __init__(self, unix_path, obj='bytes') -> None:
        super().__init__()
        try: os.makedirs(os.path.dirname(unix_path))
        except: pass
        self.unix_path = unix_path
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.unix_path)
        self.server.listen()
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        atexit.register(self.__del__)

    def accept_conn(self):
        """接受一个新的客户端连接"""
        conn, _  = self.server.accept()
        return conn

    def wait_next_dgram(self):
        if self.most_recent_client is None: self.most_recent_client, _ = self.server.accept()
        data, self.most_recent_client = self.lower_recv(self.most_recent_client)
        if DEBUG_NETWORK: print('self.most_recent_client',self.most_recent_client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data :', data)
        return data

    def reply_last_client(self, data):
        assert self.most_recent_client is not None
        if DEBUG_NETWORK: print('reply_last_client :', self.most_recent_client, ' data :', data)
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.lower_send(data, self.most_recent_client)
        return

    def __del__(self):
        self.server.close()
        try: os.unlink(self.unix_path)
        except: pass
        return

class UnixTcpServerMultiClient(StreamingPackageSep):
    """
    Unix Domain Socket TCP 服务器（多客户端）。
    
    支持多个客户端同时连接，每个客户端连接后由独立的线程提供服务。
    通过 on_receive_data 回调处理接收到的数据并返回响应。
    
    关键属性:
        on_receive_data: 数据接收回调函数
    """
    def __init__(self, unix_path, obj='bytes') -> None:
        super().__init__()
        try: os.makedirs(os.path.dirname(unix_path))
        except: pass
        self.unix_path = unix_path
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.unix_path)
        self.server.listen()
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        self.on_receive_data = lambda data: data
        atexit.register(self.__del__)

    def serve_clients(self, most_recent_client):
        """
        为单个客户端持续提供服务。
        
        参数:
            most_recent_client: 客户端连接对象
        """
        while True:
            data, most_recent_client = self.lower_recv(most_recent_client)
            if self.convert_str: data = data.decode('utf8')
            if self.use_pickle: data = pickle.loads(data)
            reply = self.on_receive_data(data)
            if self.use_pickle: reply = pickle.dumps(reply)
            if self.convert_str: reply = bytes(reply, encoding='utf8')
            self.lower_send(reply, most_recent_client)
            if data == 'offline': break

    def be_online(self):
        """开始监听并接受客户端连接，每个连接创建一个独立线程"""
        while True:
            most_recent_client, _ = self.server.accept()
            t = threading.Thread(target=self.serve_clients, args=(most_recent_client, ))
            t.daemon = True
            t.start()

    def __del__(self):
        self.server.close()
        try: os.unlink(self.unix_path)
        except: pass
        return

class UnixTcpClientP2P(StreamingPackageSep):
    """
    Unix Domain Socket TCP 客户端（点对点）。
    
    连接到 Unix Domain Socket TCP 服务器，支持发送和接收数据。
    自动绑定到唯一的客户端路径。
    """
    def __init__(self, target_unix_path, self_unix_path=None, obj='bytes') -> None:
        super().__init__()
        self.target_unix_path = target_unix_path
        if self_unix_path is not None:
            self.self_unix_path = self_unix_path  
        else:
            self.self_unix_path = target_unix_path+'_client_'+uuid.uuid1().hex[:5]
        self.client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.client.bind(self.self_unix_path)
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        self.connected = False
        atexit.register(self.__del__)

    def send_dgram_to_target(self, data):
        """向目标发送数据（自动连接）"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_unix_path); self.connected = True
        self.lower_send(data, self.client)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.client, ' data :', data)
        return

    def send_and_wait_reply(self, data):
        """向目标发送数据并等待回复"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_unix_path); self.connected = True
        self.lower_send(data, self.client)
        data, _ = self.lower_recv(self.client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.client, ' data :', data)
        return data

    def __del__(self):
        self.client.close()
        os.unlink(self.self_unix_path)
        return

# ==================== TCP 通信（IPv4）====================

class TcpServerP2P(StreamingPackageSep):
    """
    IPv4 TCP 服务器（点对点）。
    
    基于 IPv4 的 TCP 服务器，支持跨机器的进程间通信。
    支持单次和多次数据接收。
    """
    def __init__(self, ip_port, obj='bytes') -> None:
        super().__init__()
        self.ip_port = ip_port
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind(self.ip_port)
        self.server.listen()
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        atexit.register(self.__del__)

    def accept_conn(self):
        conn, _  = self.server.accept()
        return conn

    def manual_wait_connection(self):
        """手动等待客户端连接"""
        if self.most_recent_client is None: 
            self.most_recent_client, _ = self.server.accept()
        return

    def wait_next_dgram(self):
        if self.most_recent_client is None: self.most_recent_client, _ = self.server.accept()
        data, self.most_recent_client = self.lower_recv(self.most_recent_client)
        if DEBUG_NETWORK: print('self.most_recent_client',self.most_recent_client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data :', data)
        return data

    def wait_multi_dgrams(self):
        """等待接收多个数据包（一次接收）"""
        if self.most_recent_client is None: self.most_recent_client, _ = self.server.accept()
        data_list, self.most_recent_client = self.lower_recv(self.most_recent_client, expect_single=False)
        if DEBUG_NETWORK: print('self.most_recent_client',self.most_recent_client)
        if self.convert_str: data_list = [data.decode('utf8') for data in data_list]
        if self.use_pickle: data_list = [pickle.loads(data) for data in data_list]
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data_list :', data_list)
        return data_list

    def reply_last_client(self, data):
        assert self.most_recent_client is not None
        if DEBUG_NETWORK: print('reply_last_client :', self.most_recent_client, ' data :', data)
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.lower_send(data, self.most_recent_client)
        return

    def __del__(self):
        self.close()
        return

    def close(self):
        self.server.close()

class TcpClientP2P(StreamingPackageSep):
    """
    IPv4 TCP 客户端（点对点）。
    
    连接到 IPv4 TCP 服务器，支持发送和接收数据。
    """
    def __init__(self, target_ip_port, self_ip_port=None, obj='bytes') -> None:
        super().__init__()
        self.target_ip_port = target_ip_port
        self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        self.connected = False
        atexit.register(self.__del__)

    def send_dgram_to_target(self, data):
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True
        self.lower_send(data, self.client)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.client, ' data :', data)
        return

    def manual_connect(self):
        """手动连接到服务器"""
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True

    def send_and_wait_reply(self, data):
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True
        self.lower_send(data, self.client)
        data, _ = self.lower_recv(self.client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.client, ' data :', data)
        return data

    def wait_reply(self):
        """等待服务器回复"""
        data, _ = self.lower_recv(self.client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.client, ' data :', data)
        return data

    def __del__(self):
        self.close()
        return

    def close(self):
        self.client.close()

class TcpClientP2PWithCompress(StreamingPackageSep):
    """
    带 LZ4 压缩的 IPv4 TCP 客户端。
    
    在 TcpClientP2P 的基础上增加了 LZ4 压缩/解压缩功能，
    用于传输大数据量时减少网络带宽占用。
    """
    def __init__(self, target_ip_port, self_ip_port=None, obj='bytes') -> None:
        import lz4.block as lz4block
        self.lz4block = lz4block
        self.try_decom_usize = 255  # 初始解压尝试大小
        super().__init__()
        self.target_ip_port = target_ip_port
        self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.use_pickle = (obj=='pickle')
        assert not (obj=='str')
        self.connected = False
        atexit.register(self.__del__)

    def decompress(self, data):
        """
        解压数据（自动调整解压缓冲区大小）。
        
        参数:
            data: 压缩后的字节数据
            
        返回:
            解压后的字节数据
        """
        while True:
            try:
                decompressed = self.lz4block.decompress(data, uncompressed_size=self.try_decom_usize)
                return decompressed
            except:
                self.try_decom_usize *= 2
                if self.try_decom_usize > 10485760: # 10 MB 上限
                    assert False, "compression failure"
        return None

    def compress(self, data):
        """压缩数据（不存储原始大小）"""
        compressed = self.lz4block.compress(data, store_size=False)
        return compressed

    def send_dgram_to_target(self, data):
        if self.use_pickle: data = pickle.dumps(data)
        data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True
        data = self.compress(data)
        self.lower_send(data, self.client)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.client, ' data :', data)
        return

    def manual_connect(self):
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True

    def send_and_wait_reply(self, data):
        if self.use_pickle: data = pickle.dumps(data)
        data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True
        data = self.compress(data)
        self.lower_send(data, self.client)
        data, _ = self.lower_recv(self.client)
        data = self.decompress(data)
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.client, ' data :', data)
        return data

    def __del__(self):
        self.close()
        return

    def close(self):
        self.client.close()

# ==================== TCP 队列通信封装 ====================

class QueueOnTcpClient():
    """
    基于 TCP 的队列客户端。
    
    封装了 TcpClientP2P，提供简化的字符串发送和接收接口。
    """
    def __init__(self, ip):
        TCP_IP, TCP_PORT = ip.split(':')
        TCP_PORT = int(TCP_PORT)
        ip_port = (TCP_IP, TCP_PORT)
        self.tcpClientP2P = TcpClientP2P(ip_port, obj='str')
        self.tcpClientP2P.manual_connect()

    def send_str(self, b_msg):
        """发送字符串消息"""
        self.tcpClientP2P.send_dgram_to_target(b_msg)

    def wait_reply(self):
        """等待回复"""
        return self.tcpClientP2P.wait_reply()
    
    def close(self):
        self.tcpClientP2P.close()

    def __del__(self):
        self.close()

class QueueOnTcpServer():
    """
    基于 TCP 的队列服务器。
    
    封装了 TcpServerP2P，提供消息队列和回调处理机制。
    支持设置消息处理器和获取消息队列两种消费模式。
    
    关键属性:
        handler: 消息处理回调函数
        queue: 消息队列
        buff: 接收缓冲区
    """
    def __init__(self, ip_port):
        from UTIL.network import TcpServerP2P
        self.tcpServerP2P = TcpServerP2P(ip_port, obj='str')
        self.handler = None
        self.queue = None
        self.buff = ['']

    def wait_connection(self):
        """等待客户端连接并启动监听线程"""
        self.tcpServerP2P.manual_wait_connection()
        t = threading.Thread(target=self.listening_thread)
        t.daemon = True
        t.start()

    def listening_thread(self):
        """监听线程：持续接收数据并分发到 handler 或 queue"""
        while True:
            buff_list = self.tcpServerP2P.wait_multi_dgrams()
            if self.handler is not None: 
                self.handler(buff_list)
            if self.queue is not None: 
                self.queue.put(buff_list)

    def set_handler(self, handler):
        """设置消息处理回调"""
        self.handler = handler

    def get_queue(self):
        """获取消息队列（用于轮询消费模式）"""
        import queue
        self.queue = queue.Queue()
        return self.queue

    def recv(self):
        return

    def close(self):
        self.tcpServerP2P.close()

    def __del__(self):
        self.close()
