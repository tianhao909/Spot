import numpy as np  # 导入NumPy库，用于数值计算
import pandas as pd  # 导入Pandas库，用于数据处理


def read_cluster_trace(cluster_trace):
    cluster_df = pd.read_csv(cluster_trace)  # 从CSV文件读取集群节点信息到DataFrame
    cluster_df["vc_name"] = cluster_df["gpu_model"]  # 将"gpu_model"列复制为"vc_name"列，用GPU型号作为虚拟集群名称
    return cluster_df  # 返回处理后的DataFrame


class Cluster:
    def __init__(self, cluster_trace, cluster_name="cluster"):
        self.cluster_name = cluster_name  # 设置集群名称，默认为"cluster"
        self.cluster_df = read_cluster_trace(cluster_trace)  # 读取并处理集群节点数据
        self.vc_num = self.cluster_df['vc_name'].nunique()  # 统计虚拟集群（VC）的数量（去重后的vc_name个数）
        self.node_num = self.cluster_df.shape[0]  # 获取节点总数（DataFrame行数）
        self.vc_list = []  # 存储所有VC名称的列表
        self.vc_dict = {}  # 存储VC名称到VC对象的映射字典
        self.total_gpus = 0  # 集群中GPU总数
        self.total_cpus = 0  # 集群中CPU总数
        self.init_cluster_vc()  # 初始化虚拟集群

    def init_cluster_vc(self):
        for vc_name in self.cluster_df["vc_name"].unique():  # 遍历每个唯一的vc_name（即GPU型号）
            vc_info_df = self.cluster_df[self.cluster_df["vc_name"] == vc_name]  # 筛选出属于当前VC的所有节点
            vc = VC(vc_name, vc_info_df)  # 创建VC对象
            self.vc_list.append(vc_name)  # 将VC名称加入列表
            self.vc_dict[vc_name] = vc  # 将VC对象存入字典
            self.total_cpus += vc.total_cpus  # 累加该VC的CPU总数到集群总CPU
            self.total_gpus += vc.total_gpus  # 累加该VC的GPU总数到集群总GPU


# Virtual Cluster（虚拟集群类）
class VC:
    def __init__(self, vc_name, vc_info_df):
        self.vc_name = vc_name  # VC名称（通常为GPU型号）
        self.node_num = vc_info_df.shape[0]  # 该VC包含的节点数量

        self._num_gpus_per_node = vc_info_df.gpu_capacity_num.max()  # 每个节点的最大GPU数量（取最大值）
        self._num_cpus_per_node = vc_info_df.cpu_num.max()  # 每个节点的最大CPU数量（取最大值）
        self.total_gpus = 0  # 该VC的GPU总数（后续初始化时累加）
        self.total_cpus = 0  # 该VC的CPU总数（后续初始化时累加）

        self.node_list = []  # 存储该VC中所有Node对象的列表
        self.node_dict = {}  # 存储节点名称到Node对象的映射字典
        self.init_vc_node(vc_info_df)  # 初始化节点

        self.colocate_enable = 0  # 是否启用作业共置（0表示禁用）
        # 临时节点编号的起始基数（用于动态扩缩容时生成临时节点名）
        self.temp_node_num_base = 9999
        self.has_temp_node = False  # 标记是否已有临时节点，避免首次缩容出错

        self.spot_log = []  # 记录Spot实例使用日志（用于计算驱逐率）
        self.spot_log_df = pd.DataFrame(columns=['time', 'succeed', 'node', 'count'])  # Spot日志的DataFrame结构
        self.eviction_score = self.init_eviction_score()  # 初始化每个节点的驱逐分数（初始为10000）
        self.hour_weight, self.penalty_power = 0.8, 2  # 驱逐分数计算中的小时权重和惩罚指数

    def init_vc_node(self, vc_info: pd.DataFrame):
        for idx, row in vc_info.iterrows():  # 遍历该VC的每个节点信息行
            new_node = Node(node_name=row['node_name'], num_gpus=int(row['gpu_capacity_num']),
                            num_cpus=int(row['cpu_num']))  # 创建Node对象
            self.node_list.append(new_node)  # 加入节点列表
            self.node_dict[row['node_name']] = new_node  # 加入节点字典
            self.total_gpus = self.total_gpus + int(row['gpu_capacity_num'])  # 累加GPU总数
            self.total_cpus = self.total_cpus + int(row['cpu_num'])  # 累加CPU总数

    def check_node_inside_vc(self, node_id):
        return node_id in self.node_dict  # 检查节点是否在当前VC中

    def check_node_inside_idle_vc(self, node_id):
        idle_list = self.idle_node_list()  # 获取当前VC中所有空闲节点
        for i in idle_list:
            if i.node_name == node_id:  # 检查指定节点是否在空闲列表中
                return True
        return False

    def add_new_node(self, change_node_num, force_same_node):
        for i in range(change_node_num):  # 循环添加指定数量的新节点
            temp_node_num = i + self.temp_node_num_base  # 生成临时节点名
            if self.check_node_inside_vc(temp_node_num) and force_same_node:
                # 如果临时节点已存在且强制要求节点名唯一，则返回False（不添加）
                return False
            # 创建新节点：GPU和CPU数量使用该VC的每节点最大值（注意：此处GPU和CPU参数写反了？应为num_cpus=self._num_cpus_per_node）
            node = Node(temp_node_num, self._num_gpus_per_node, self._num_gpus_per_node)
            self.node_list.append(node)  # 添加到节点列表
        self.node_num = self.node_num + change_node_num  # 更新节点总数
        self.total_gpus = self._num_gpus_per_node * self.node_num  # 重新计算总GPU数（假设所有节点规格一致）
        self.total_cpus = self._num_cpus_per_node * self.node_num  # 重新计算总CPU数（假设所有节点规格一致）

    def exchange_node_status(self, idle_node, i):
        # 交换空闲节点与临时节点的状态（用于缩容时保留临时节点）
        assert idle_node.check_free_gpus() == self._num_gpus_per_node  # 确保空闲节点完全空闲
        temp_node = self.get_node(self.temp_node_num_base + i)  # 获取对应的临时节点
        temp_node.update_node_name(idle_node.node_name)  # 临时节点改名为原空闲节点名
        idle_node.update_node_name(self.temp_node_num_base + i)  # 原空闲节点改名为临时节点名
        temp_node.exchange_job_status()  # 更新临时节点上作业的节点引用

    def remove_idle_node(self, change_node_num, force_same_node):
        idle_node_list = self.idle_node_list()  # 获取所有空闲节点
        if len(idle_node_list) < abs(change_node_num):  # 如果空闲节点不足，无法缩容
            return False
        # 按节点名降序排序（优先移除编号大的节点）
        idle_node_list.sort(key=lambda x: x.node_name, reverse=True)
        idle_node_list = idle_node_list[: abs(change_node_num)]  # 取前N个待移除节点
        for i in range(abs(change_node_num)):
            # 如果待移除的是非临时节点，且要求强制相同节点名，且已有临时节点，则交换状态
            if idle_node_list[i].node_name < self.temp_node_num_base and force_same_node and self.has_temp_node:
                self.exchange_node_status(idle_node_list[i], i)  # 交换状态
                idle_node_list = self.idle_node_list()  # 重新获取空闲节点列表
                idle_node_list.sort(key=lambda x: x.node_name, reverse=True)
                assert idle_node_list[0].node_name >= self.temp_node_num_base  # 确保交换后第一个是临时节点
            to_remove_node = idle_node_list[i]  # 获取要移除的节点
            self.node_list.remove(to_remove_node)  # 从节点列表中移除
        self.has_temp_node = True  # 标记已有临时节点
        assert len(self.node_list) == self.node_num + change_node_num  # 检查节点数量是否正确
        self.node_num = self.node_num + change_node_num  # 更新节点总数
        self.total_gpus = self._num_gpus_per_node * self.node_num  # 重新计算总GPU数
        self.total_cpus = self._num_cpus_per_node * self.node_num  # 重新计算总CPU数
        return True  # 缩容成功

    def update_vc_node(self, change_node_num, force_same_node=True):
        if change_node_num > 0:  # 扩容
            self.add_new_node(change_node_num, force_same_node)
        elif change_node_num < 0:  # 缩容
            self.remove_idle_node(change_node_num, force_same_node)
        else:
            raise ValueError("`change_node_num` should not be 0")  # 变更数量不能为0

    def get_node(self, node_id):
        if node_id not in self.node_dict:  # 如果节点不存在
            return None
        return self.node_dict[node_id]  # 返回节点对象

    def vc_free_gpus(self):
        return sum(node.free_gpus for node in self.node_list)  # 返回VC中所有节点的空闲GPU总数

    def vc_free_cpus(self):
        return sum(node.free_cpus for node in self.node_list)  # 返回VC中所有节点的空闲CPU总数

    def vc_gpu_request(self):
        vc_gpu_request = {}  # 存储各类作业的GPU请求总量
        for node in self.node_list:
            gpu_request_dict = node.check_gpu_request()  # 获取该节点上各类作业的GPU请求
            for type, value in gpu_request_dict.items():
                if type in vc_gpu_request:
                    vc_gpu_request[type] += value  # 累加同类请求
                else:
                    vc_gpu_request[type] = value
        return vc_gpu_request  # 返回VC级别的GPU请求字典

    def idle_node_list(self):
        idle_node_list = []
        for node in self.node_list:
            if node.free_gpus == self._num_gpus_per_node:  # 节点完全空闲（所有GPU空闲）
                idle_node_list.append(node)
        return idle_node_list  # 返回空闲节点列表

    def avail_node_list(self, job_gpu_num=1):
        avail_node_list = []
        for node in self.node_list:
            if node.free_gpus >= job_gpu_num:  # 节点空闲GPU数满足作业需求
                avail_node_list.append(node)
        return avail_node_list  # 返回可用节点列表

    def scheduler_score_dict(self, job_gpu_num, job_type):
        scheduler_score_dict = {}
        for node in self.node_list:
            score = node.get_scheduler_score(job_gpu_num, job_type)  # 计算调度分数
            if score >= 0:  # 有效分数（>=0表示可调度）
                scheduler_score_dict[node.node_name] = score
        return scheduler_score_dict  # 返回节点调度分数字典

    def frag_gpu_dict(self, job_gpu_num=0):
        frag_gpu_dict = {}
        for node in self.node_list:
            for i in range(node.num_gpus):
                # 如果GPU有碎片（已分配但未满，且剩余空间不足以满足job_gpu_num）
                if 0.0 < node.node_galloc[i] <= 1.0 - job_gpu_num:
                    frag_gpu_dict[(node, i)] = 1.0 - node.node_galloc[i]  # 记录碎片大小
        return dict(sorted(frag_gpu_dict.items(), key=lambda x: x[1]))  # 按碎片大小升序排序

    def avail_node_list_with_preemption(self, job_gpu_num=1):
        avail_node_list = []
        for node in self.node_list:
            # 检查节点在允许抢占（驱逐Spot作业）的情况下是否能满足GPU需求
            if node.check_free_gpus_with_preemption() >= job_gpu_num:
                avail_node_list.append(node)
        return avail_node_list  # 返回可抢占的可用节点列表

    def release_resource(self, job):
        nodes_list = job["nodes"]  # 获取作业分配的节点信息
        for d in nodes_list:
            for i, gpu_list in d.items():  # i为节点名，gpu_list为分配的GPU列表
                node = self.get_node(i)  # 获取节点对象
                assert node.node_name == i  # 确保节点名匹配
                assert node.release_gpu(gpu_list, job)  # 释放作业占用的GPU资源
        return True

    def record_spot(self, time, job, succeed=1):
        nodes_list = job["nodes"]
        for dict in nodes_list:
            for i, gpu_list in dict.items():
                # 记录Spot实例使用日志：时间、是否成功、节点名、计数（1）
                self.spot_log.append({"time": time, "succeed": succeed, "node": i, "count": 1})

    def check_vc_colocate_jobs(self, job):
        # 检查作业是否与其他作业共置（当前仅支持单节点作业）
        nodes_list = job["nodes"]
        dict = nodes_list[0]  # 取第一个节点分配信息
        for i, gpu_list in dict.items():
            node = self.get_node(i)  # 获取节点
            colo_job_id = node.check_colocate_jobs(gpu_list, job)  # 检查共置作业
            if colo_job_id:
                return colo_job_id
            else:
                raise NotImplementedError  # 当前未实现多节点共置检查

    # Only one job running in a node（统计仅运行一个作业的节点数）
    def consolidate_node_num(self):
        list = []
        for node in self.node_list:
            if node.job_num == 1:  # 节点上只有一个作业
                list.append(node)
        return len(list)  # 返回此类节点数量

    def shared_node_num(self):
        list = []
        for node in self.node_list:
            if node.job_num > 1:  # 节点上有多个作业（共享节点）
                list.append(node)
        return len(list)  # 返回共享节点数量

    def init_eviction_score(self):
        spot_score_dict = {}
        for node in self.node_list:
            spot_score_dict[node.node_name] = 10000  # 初始驱逐分数设为10000（高分表示低驱逐风险）
        return spot_score_dict

    def get_eviction_rate(self, time, hours):
        # 计算最近hours小时内的Spot实例驱逐率
        spot_eviction = pd.DataFrame(self.spot_log, columns=['time', 'node', 'count'])  # 转换日志为DataFrame
        self.spot_log_df = pd.concat([self.spot_log_df, spot_eviction])  # 合并到总日志
        # 保留最近24小时的日志
        self.spot_log_df = self.spot_log_df[self.spot_log_df.time >= time - 3600 * 24]
        self.spot_log = []  # 清空临时日志

        recent_log_df = self.spot_log_df[self.spot_log_df.time >= time - 3600 * hours]  # 取最近hours小时日志
        succeed, failed = 0, 0
        if recent_log_df[recent_log_df.succeed == 0].shape[0] > 0:
            failed = recent_log_df[recent_log_df.succeed == 0]["count"].sum()  # 统计失败（被驱逐）次数
        if recent_log_df[recent_log_df.succeed == 1].shape[0] > 0:
            succeed = recent_log_df[recent_log_df.succeed == 1]["count"].sum()  # 统计成功次数
        return succeed, failed  # 返回成功和失败次数

    def update_eviction_score(self, time):
        # 更新每个节点的驱逐分数
        spot_score = []
        for node in self.node_list:
            spot_score.append([node.node_name, 10000])  # 初始化分数为10000
        spot_score_df = pd.DataFrame(spot_score, columns=['node', 'spot_score'])

        # 获取所有驱逐（succeed=0）的日志
        spot_eviction = self.spot_log_df[self.spot_log_df.succeed == 0].groupby(['time', 'node']).agg({"count": "sum"})

        if spot_eviction.shape[0] > 0:
            # 计算最近1小时的驱逐次数
            spot_eviction_1h = spot_eviction[spot_eviction.time >= time - 3600]
            spot_eviction_1h = spot_eviction_1h.groupby(['node']).agg({"count": "sum"})
            spot_eviction_1h = spot_eviction_1h.rename(columns={"count": "count_1h"})
            spot_score_df = pd.merge(spot_score_df, spot_eviction_1h, how='left', on=['node']).fillna(0.0)

            # 计算最近24小时的驱逐次数
            spot_eviction_1d = spot_eviction[spot_eviction.time >= time - 3600 * 24]
            spot_eviction_1d = spot_eviction_1d.groupby(['node']).agg({"count": "sum"})
            spot_eviction_1d = spot_eviction_1d.rename(columns={"count": "count_1d"})
            spot_score_df = pd.merge(spot_score_df, spot_eviction_1d, how='left', on=['node']).fillna(0.0)

            # 计算惩罚系数：结合1小时和24小时的驱逐次数
            spot_score_df['penalty_coef'] = (self.hour_weight * spot_score_df['count_1h'] +
                                             (1.0 - self.hour_weight) * spot_score_df['count_1d'])
            # 将惩罚系数转换为分数衰减因子（指数衰减）
            spot_score_df['penalty_coef'] = 1.0 - 0.01 * self.penalty_power ** spot_score_df['penalty_coef']
            spot_score_df.loc[spot_score_df.penalty_coef < 0.0, 'penalty_coef'] = 0.0  # 确保非负
            spot_score_df['spot_score'] = spot_score_df['spot_score'] * spot_score_df['penalty_coef']  # 更新分数

        # 将DataFrame转换为字典存储
        self.eviction_score = spot_score_df.set_index('node')['spot_score'].to_dict()


class Node:
    def __init__(self, node_name, num_gpus, num_cpus):
        self.node_name = node_name  # 节点名称
        self.num_gpus = num_gpus  # 节点GPU总数
        self.num_cpus = num_cpus  # 节点CPU总数
        self.previous_node_name = node_name  # 用于节点名交换的记录

        self.job_num = 0  # 当前节点上运行的作业数量
        self.free_cpus = num_cpus  # 空闲CPU数量
        # self.free_gpus = num_gpus  # （已注释）空闲GPU数量（通过属性动态计算）
        # self.colocate_gpu_num = 0  # （已注释）共置GPU数量

        # self.node_job_dict = {}  # （已注释）作业到GPU的映射
        self.node_gpu_dict = self.init_gpu_dict()  # 每个GPU上运行的作业列表（GPU索引 -> 作业列表）
        self.node_galloc = self.init_gpu_state()  # 每个GPU的已分配比例（0.0~1.0）
        self.node_type_galloc = self.init_gpu_state_type()  # 每个GPU上HP和Spot作业的分配比例

    @property
    def free_gpus(self):
        return self.check_free_gpus()  # 通过方法动态计算空闲GPU数量

    def init_gpu_dict(self):
        gdict = {}
        for i in range(self.num_gpus):
            gdict.update({i: []})  # 初始化每个GPU的作业列表为空
        return gdict

    def init_gpu_state(self):
        gdict = {}
        for i in range(self.num_gpus):
            gdict.update({i: 0})  # 初始化每个GPU的分配比例为0
        return gdict

    def init_gpu_state_type(self):
        gdict = {}
        for i in range(self.num_gpus):
            gdict.update({i: {"HP": 0, "Spot": 0}})  # 初始化每个GPU上HP和Spot作业的分配比例为0
        return gdict

    def check_free_gpus(self):
        count = 0
        for k, v in self.node_gpu_dict.items():
            if len(v) == 0:  # GPU上无作业即为空闲
                count += 1
        return count  # 返回空闲GPU数量

    def get_scheduler_score(self, job_gpu_num, job_type):
        # 计算调度分数：空闲GPU越多分越高，同类型作业越少分越高
        free = 0
        exist = {"HP": 0, "Spot": 0}
        for k, v in self.node_type_galloc.items():
            if v["HP"] + v["Spot"] == 0:  # GPU完全空闲
                free += 1
            elif v["HP"] > 0:  # GPU上有HP作业
                exist["HP"] += 1
            else:  # GPU上有Spot作业
                exist["Spot"] += 1
        if free < job_gpu_num:  # 空闲GPU不足，不可调度
            return -1
        score = (free + 1) * 100 - exist[job_type]  # 分数 = (空闲数+1)*100 - 同类型作业数
        return score

    def check_free_gpus_with_preemption(self):
        # 计算在允许抢占（驱逐Spot作业）情况下的可用GPU数
        count = 0
        for k, v in self.node_type_galloc.items():
            if v["HP"] == 0.0:  # GPU上没有HP作业（只有Spot或空闲），可抢占
                count += 1
        return count

    def check_gpu_request(self):
        # 统计该节点上各类作业的GPU请求总量
        gpu_request_dict = {}
        for k, v in self.node_gpu_dict.items():
            for job in v:
                if job["type"] not in gpu_request_dict.keys():
                    gpu_request_dict.update({job["type"]: job["gpu_request"]})
                else:
                    gpu_request_dict[job["type"]] += job["gpu_request"]
        return gpu_request_dict

    def check_free_gpu_list(self):
        # 返回空闲GPU的索引列表
        free_list = []
        for k, v in self.node_gpu_dict.items():
            if len(v) == 0:  # 无作业
                free_list.append(k)
        return free_list

    def check_colocate_gpu_list(self):
        # 返回有多个作业共置的GPU索引列表
        co_gpus = []
        for k, v in self.node_gpu_dict.items():
            if len(v) > 1:  # 作业数>1
                co_gpus.append(k)
        return co_gpus

    """allocate share gpu"""  # 共享GPU分配（单GPU多作业）

    def allocate_share_gpu(self, gpu, job):
        self.job_num += 1  # 作业数加1

        self.node_gpu_dict[gpu].append(job)  # 将作业加入该GPU的作业列表
        self.node_galloc[gpu] = self.node_galloc[gpu] + job["gpu_request"]  # 累加GPU分配比例
        assert self.node_galloc[gpu] <= 1.0  # 确保不超过100%

        job_type = job["type"]
        if job_type in self.node_type_galloc[gpu]:
            self.node_type_galloc[gpu][job_type] += job["gpu_request"]  # 累加对应类型作业的分配比例

        # self.node_job_dict.update({job["job_index"]: [gpu]})  # （已注释）更新作业到GPU的映射
        return True

    """allocate"""  # 独占GPU分配（每个作业占用整卡）

    def allocate_gpu(self, num_gpu, job):
        assert num_gpu <= self.free_gpus  # 确保空闲GPU足够
        # self.free_gpus -= num_gpu  # （已注释）空闲GPU减少（通过属性动态计算）
        self.job_num += 1  # 作业数加1

        job_type = job["type"]

        allocate_gpus = []
        toallocate = num_gpu
        for k, v in self.node_gpu_dict.items():
            if toallocate == 0:
                break
            if not v:  # GPU空闲
                allocate_gpus.append(k)
                self.node_gpu_dict[k].append(job)  # 分配作业
                self.node_galloc[k] = min(job["gpu_request"], 1.0)  # 分配比例（最多1.0）
                if job_type in self.node_type_galloc[k]:
                    self.node_type_galloc[k][job_type] += min(job["gpu_request"], 1.0)  # 更新类型分配
                toallocate -= 1
        assert num_gpu == len(allocate_gpus)  # 确保分配数量正确
        # self.node_job_dict.update({job["job_index"]: allocate_gpus})  # （已注释）更新作业到GPU的映射
        return allocate_gpus  # 返回分配的GPU列表

    def allocate_gpus_with_preemption(self, gpus, job):
        # 在允许抢占的情况下分配GPU（通常用于Spot作业）
        self.job_num += 1
        job_type = job["type"]
        job_gpu_num = int(max(job["gpu_request"], 1))  # 作业所需GPU数（至少1）

        for gpu in gpus:
            self.node_gpu_dict[gpu].append(job)  # 添加作业
            self.node_galloc[gpu] = min(job["gpu_request"], 1.0)  # 更新分配比例

            if job_type in self.node_type_galloc[gpu]:
                self.node_type_galloc[gpu][job_type] += min(job["gpu_request"], 1.0)  # 更新类型分配

        assert job_gpu_num == len(gpus)  # 确保分配数量正确
        return True

    def select_preempt_spots(self, gpu, job_gpu_num, time):
        # 选择可抢占的Spot作业（当前实现有误，应返回具体作业列表）
        jobs = self.node_gpu_dict[gpu]
        free_frag_gpu = 1.0 - self.node_galloc[gpu]  # 当前GPU剩余空间
        preempt_cost = []
        for job in jobs:
            if job["type"] == "Spot":
                preempt_cost.append((job, job.get_preempt_cost(time)))  # 计算抢占代价（但未使用）
        preempt_spots = set()
        while free_frag_gpu < job_gpu_num:  # 循环直到空间足够
            for job in jobs:
                if job["type"] == "Spot":
                    preempt_spots.add(job)  # 添加可抢占作业
                    free_frag_gpu = free_frag_gpu + job["gpu_request"]  # 释放空间
        return preempt_spots  # 返回可抢占的Spot作业集合

    """release"""  # 释放GPU资源

    def release_gpu(self, gpu_list, job):
        self.job_num -= 1  # 作业数减1
        job_type = job["type"]

        for i in gpu_list:
            assert isinstance(i, int)
            if job not in self.node_gpu_dict[i]:
                print("Job", job["job_index"], "not in node_gpu_dict")
            self.node_gpu_dict[i].remove(job)  # 从GPU作业列表中移除
            self.node_galloc[i] = self.node_galloc[i] - min(job["gpu_request"], 1.0)  # 减少分配比例
            if job_type in self.node_type_galloc[i]:
                self.node_type_galloc[i][job_type] -= min(job["gpu_request"], 1.0)  # 减少类型分配比例

        # self.node_job_dict.pop(job["job_index"])  # （已注释）从作业映射中移除

        return True

    def update_node_name(self, new_name):
        # 更新节点名称（用于节点交换）
        self.previous_node_name = self.node_name
        self.node_name = new_name

    def exchange_job_status(self):
        # 更新节点上所有作业的节点引用（用于节点交换）
        jobs = []
        for k, v in self.node_gpu_dict.items():
            if v != []:
                for job in v:
                    if job not in jobs:
                        jobs.append(job)
        for job in jobs:
            for allocate_dict in job["nodes"]:
                k, v = list(allocate_dict.items())[0]
                if k == self.previous_node_name:  # 找到旧节点名
                    new_dict = {self.node_name: v}  # 创建新节点名的映射
                    job["nodes"].remove(allocate_dict)  # 移除旧映射
                    job["nodes"].append(new_dict)  # 添加新映射

    # Future Extension（CPU资源管理，当前未使用）
    def allocate_cpu(self, num_cpu):
        if num_cpu > self.free_cpus:
            return False
        else:
            self.free_cpus -= num_cpu
            return True

    def release_cpu(self, num_cpu):
        assert self.free_cpus + num_cpu <= self.num_cpus
        self.free_cpus += num_cpu
        return True


if __name__ == "__main__":
    trace_dir = "./data/Alibaba/node_info_df.csv"  # 集群节点信息文件路径
    cluster = Cluster(trace_dir)  # 创建Cluster对象

    print(cluster.vc_list)  # 打印虚拟集群列表
