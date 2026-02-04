import numpy as np  # 导入NumPy库，用于数值计算
from scipy.stats import norm  # 导入SciPy中的正态分布函数，用于概率计算

from .placer.consolidate import ConsolidatePlacement  # 导入常规作业放置策略类
from .placer.consolidateSpot import ConsolidateSpotPlacement  # 导入Spot作业放置策略类

from .recorder.recorder import Recorder  # 导入记录器类，用于日志和指标记录

class Policy:
    def __init__(self, trace, cluster, args, log_dir, logger):
        self._name = ""  # 策略名称（未使用）
        self._vc = ""  # 虚拟集群标识（未使用）
        self.args = args  # 命令行参数对象
        self.estimator = None  # 预测器（用于预测资源需求）
        self.timespan = self.args.log_range[1] - self.args.log_range[0] + 1  # 日志时间跨度（单位：小时或秒）

        self.cluster = cluster  # 集群对象
        self.cluster_name = cluster.cluster_name  # 集群名称
        self.trace = trace.cluster_trace()  # 获取该集群的作业轨迹数据
        self.logger = logger  # 日志记录器

        self.spot_quota = self.init_spot_quota_dict()  # 初始化Spot实例配额字典
        self.total_job_num = self.trace.job_num()  # 总作业数量
        self.spot_que_list = self.init_job_list_dict()  # Spot作业等待队列（按VC划分）

        self.guar_que_list = self.init_job_list_dict()  # 保证型（Guarantee）作业等待队列（按VC划分）
        self.gpu_request_dict = self.init_gpu_request_dict()  # 当前各VC对HP/Spot类型的GPU请求数量
        self.guar_request_dict = {}  # 按组织（org_key）统计的保证型作业GPU请求总量
        self.spot_quota_record = []  # 记录Spot配额变化历史
        self.run_list = self.init_job_list_dict()  # 正在运行的作业列表（按VC划分）
        self.guar_gpu_time, self.spot_gpu_time = self.init_count_dict(), self.init_count_dict()  # GPU使用时间统计（按VC）
        self.preemption_times = 0  # 抢占次数计数器
        self.end_job_num = 0  # 已完成作业数量
        self.time = 0  # 当前模拟时间戳

        self.recorder = Recorder(self, log_dir)  # 初始化记录器，用于输出指标到文件

        self.placer = self.init_placer()  # 初始化作业放置器（按VC）
        self.colo_df = None  # 共置（colocation）分析数据帧（暂未使用）
        self.time_df = None  # 时间维度分析数据帧（暂未使用）

        self.vc_echo_scaling = False  # 是否启用VC弹性扩缩容（当前未启用）

    def init_placer(self):
        vc_placer = {}  # 初始化放置器字典
        for vc in self.cluster.vc_dict:  # 遍历所有虚拟集群（VC）
            if self.args.scheduler == "spot_scheduler":  # 若使用Spot调度器
                vc_placer[vc] = ConsolidateSpotPlacement(self.cluster.vc_dict[vc])  # 使用Spot专用放置策略
            else:
                vc_placer[vc] = ConsolidatePlacement(self.cluster.vc_dict[vc])  # 否则使用常规放置策略
        return vc_placer  # 返回按VC组织的放置器字典

    def init_gpu_request_dict(self):
        gpu_request_dict = {}  # 初始化GPU请求字典
        for vc in self.cluster.vc_dict:  # 遍历所有VC
            gpu_request_dict[vc] = {"HP": 0, "Spot": 0}  # 每个VC初始化HP（高优先级）和Spot请求为0
        return gpu_request_dict  # 返回字典

    def init_job_list_dict(self):
        job_list_dict = {}  # 初始化作业列表字典
        for vc in self.cluster.vc_dict:  # 遍历所有VC
            job_list_dict[vc] = []  # 每个VC对应一个空列表
        return job_list_dict  # 返回字典

    def init_count_dict(self):
        count_dict = {}  # 初始化计数字典
        for vc in self.cluster.vc_dict:  # 遍历所有VC
            count_dict[vc] = 0  # 每个VC初始化计数为0
        return count_dict  # 返回字典

    def update_guar_gpu_time(self):
        for vc in self.cluster.vc_dict:  # 遍历所有VC
            self.guar_gpu_time[vc] += self.gpu_request_dict[vc]["HP"]  # 累加当前时刻HP作业占用的GPU时间

    def job_placer(self, job):
        return self.placer[job["vc_name"]].place(job)  # 调用对应VC的放置器放置作业（无抢占）

    def job_placer_with_preemption(self, job):
        return self.placer[job["vc_name"]].place_with_preemption(job)  # 调用对应VC的放置器放置作业（支持抢占）

    def update_spot_quota(self, org_request_df, now_timestamp):
        pred_mu, pred_sigma = self.estimator.test(org_request_df, now_timestamp)  # 使用预测器获取未来资源需求的均值和标准差
        pred_mu_dict, pred_sigma_dict = {}, {}  # 初始化按VC聚合的预测字典
        for i in range(len(org_request_df.columns)):  # 遍历每个组织（org）列
            org_name = org_request_df.columns[i]  # 获取组织名称
            vc_name = org_name.split('&&', 1)[0]  # 从组织名中提取VC名称（格式：VC&&Org）
            org_mu, org_sigma = pred_mu[0, :, i], pred_sigma[0, :, i]  # 获取该组织的预测均值和标准差序列
            if vc_name not in pred_mu_dict:  # 若该VC首次出现
                pred_mu_dict[vc_name] = org_mu  # 初始化均值
                pred_sigma_dict[vc_name] = org_sigma * org_sigma  # 初始化方差（sigma^2）
            else:
                pred_mu_dict[vc_name] += org_mu  # 累加均值
                pred_sigma_dict[vc_name] += org_sigma * org_sigma  # 累加方差

        for vc_name in pred_mu_dict:  # 遍历每个VC的聚合预测结果
            vc = self.cluster.vc_dict[vc_name]  # 获取VC对象
            gpu_capacity = vc.total_gpus  # 获取VC总GPU容量
            vc_mu, vc_sigma = pred_mu_dict[vc_name], np.sqrt(pred_sigma_dict[vc_name])  # 计算总需求的均值和标准差
            usage = norm.ppf(self.args.guarantee_rate, loc=vc_mu, scale=vc_sigma)  # 计算满足保证率的分位数（即预留资源）
            free = gpu_capacity - np.clip(np.floor(usage), 0, gpu_capacity)  # 计算可用于Spot的GPU数量（取整并限制在[0, capacity]）

            # 调整额度安全系数eta
            succeed, faied = vc.get_eviction_rate(self.time, self.args.pred_len)  # 获取过去pred_len时间内成功/失败（被抢占）的Spot作业数
            if succeed + faied > 0:  # 若有Spot作业运行记录
                eviction_rate = float(faied) / float(succeed + faied)  # 计算实际抢占率
                if eviction_rate >= 1.5 * (1.0 - self.args.guarantee_rate):  # 若实际抢占率过高（超过容忍阈值的1.5倍）
                    self.spot_quota[vc_name]["eta"] = (self.spot_quota[vc_name]["eta"] *
                                                       (1.0 - self.args.guarantee_rate) / eviction_rate)  # 降低eta以减少配额
                if (eviction_rate <= 0.5 * (1.0 - self.args.guarantee_rate) and  # 若实际抢占率过低（低于容忍阈值的一半）
                        len(self.spot_que_list[vc_name]) > 0 and  # 且Spot队列非空
                        self.time - self.spot_que_list[vc_name][0].get_preempt_time() > 3600):  # 且队首作业被抢占已超过1小时
                    self.spot_quota[vc_name]["eta"] = (self.spot_quota[vc_name]["eta"] *
                                                       (1.5 - (1.0 - self.args.guarantee_rate) / eviction_rate))  # 适当提高eta

            # 更新spot额度
            new_spot_quota = {}  # 初始化新配额字典
            for h in self.args.guarantee_hour:  # 遍历每个保证小时窗口（如1, 2, 4, 8小时）
                new_spot_quota[h] = np.min(free[:h]) * self.spot_quota[vc_name]["eta"]  # 取窗口内最小free值乘以eta作为配额
                self.spot_quota_record.append([now_timestamp, vc_name, h, np.min(free[:h]),
                                               self.spot_quota[vc_name]["eta"]])  # 记录配额更新日志
            self.spot_quota[vc_name]["quota"] = new_spot_quota  # 更新该VC的Spot配额

    def run_guar(self, job):
        job["start_time"] = self.time  # 设置作业开始时间
        job["end_time"] = job["start_time"] + job["duration"]  # 设置作业结束时间
        job["queue"] = self.time - job["submit_time"]  # 计算排队等待时间
        job["status"] = "run"  # 设置作业状态为运行中
        self.guar_que_list[job["vc_name"]].remove(job)  # 从保证队列中移除该作业
        self.run_list[job["vc_name"]].append(job)  # 加入运行列表
        self.gpu_request_dict[job["vc_name"]][job["type"]] += job["gpu_request"]  # 累加该VC对应类型（HP/Spot）的GPU请求
        if job["org_key"] not in self.guar_request_dict:  # 若该组织首次出现
            self.guar_request_dict[job["org_key"]] = job["gpu_request"]  # 初始化请求量
        else:
            self.guar_request_dict[job["org_key"]] += job["gpu_request"]  # 否则累加

    def init_spot_quota_dict(self):
        spot_quota_dict = {}  # 初始化Spot配额字典
        for vc in self.cluster.vc_list:  # 遍历所有VC
            quota_dict = {}  # 初始化各时间窗口配额
            for i in self.args.guarantee_hour:  # 遍历保证小时列表
                quota_dict[i] = 0  # 初始配额为0
            spot_quota_dict[vc] = {"quota": quota_dict, "eta": 1}  # 每个VC包含配额字典和安全系数eta（初始为1）
        return spot_quota_dict  # 返回字典

    @staticmethod
    def preempt_overhead(job):
        gpu_num = job.__getitem__("gpu_request")  # 获取作业请求的GPU数量
        if gpu_num <= 8:  # 若GPU数≤8
            return 40  # 抢占开销为40秒
        else:
            return 60  # 否则为60秒

    def runtime_log(self):
        for vc in self.run_list:  # 遍历每个VC
            self.logger.info(
                f"VC: {vc} | Time: {int(self.time)} | Running job: {len(self.run_list[vc])} "
                f"| Pending Guarantee job: {len(self.guar_que_list[vc])} "
                f"| Pending Spot job: {len(self.spot_que_list[vc])}"
            )  # 记录各VC的运行/等待作业数
        guar_que_job_num = sum(len(self.guar_que_list[vc]) for vc in self.guar_que_list)  # 统计全局保证型等待作业数
        spot_que_job_num = sum(len(self.spot_que_list[vc]) for vc in self.spot_que_list)  # 统计全局Spot等待作业数
        run_job_num = sum
