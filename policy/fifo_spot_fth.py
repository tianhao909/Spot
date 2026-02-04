import numpy as np  # 导入NumPy库，用于数值计算

from .policy import Policy  # 从当前模块导入基类Policy
import pandas as pd  # 导入Pandas库，用于数据处理
from estimator.gpu_request_estimator import GPURequestEstimator  # 导入GPU请求估计器
from scipy.stats import norm  # 导入正态分布函数，可能用于概率计算


class FifoWithSpot(Policy):  # 定义FIFO带Spot实例的调度策略类，继承自Policy
    def __init__(self, trace, cluster, args, log_dir, logger):  # 初始化方法
        super(FifoWithSpot, self).__init__(trace, cluster, args, log_dir, logger)  # 调用父类初始化
        self._name = "fifo_spot"  # 设置策略名称
        self.timespan = self.args.log_range[1] - self.args.log_range[0] + 1  # 计算日志记录的时间跨度（秒）
        self.estimator = GPURequestEstimator(args)  # 初始化GPU请求估计器
        self.spot_failed, self.spot_succeed = self.init_count_dict(), self.init_count_dict()  # 初始化Spot保障周期成功/失败计数字典

    def simulate(self):  # 模拟主循环
        prev_index = 0  # 记录已处理到的作业索引

        while self.end_job_num != self.total_job_num:  # 当未完成所有作业时持续模拟

            """0. Update Spot Quota"""  # 步骤0：更新Spot配额
            if self.args.log_range[0] <= self.time <= self.args.log_range[1] and self.time % 300 == 0:  # 每5分钟（300秒）在日志范围内更新
                now_timestamp = pd.Timestamp(self.args.trace_range[0]) + pd.Timedelta(seconds=self.time)  # 计算当前模拟时间戳
                self.logger.info(  # 记录当前模拟时间
                    f"{self.cluster_name} | Simulation Time: {now_timestamp}"
                )
                vc_record_df = self.recorder.agg_seq_recorder()  # 聚合记录器中的VC状态数据
                if self.time % 86400 == 0:  # 每天（86400秒）训练估计器
                    self.estimator.train(vc_record_df, now_timestamp)  # 使用历史数据训练GPU请求估计模型
                self.update_spot_quota(vc_record_df, now_timestamp)  # 更新Spot配额
                for vc_name in self.guar_que_list:  # 遍历所有VC
                    vc = self.cluster.vc_dict[vc_name]  # 获取VC对象
                    vc.update_eviction_score(self.time)  # 更新该VC的驱逐评分

            """1. Check & Release End Jobs"""  # 步骤1：检查并释放已完成或达到保障周期的作业
            for vc_name in self.run_list:  # 遍历每个VC的运行作业列表
                run_ls = self.run_list[vc_name].copy()  # 复制列表避免遍历时修改引发问题
                vc = self.cluster.vc_dict[vc_name]  # 获取对应VC
                for job in run_ls:  # 遍历该VC中每个运行中的作业
                    if job["type"] == "Spot" and self.time - job.get_ckpt_time() >= job["spot_duration"]:  # Spot作业达到保障周期（默认1小时）
                        self.record_spot_succeed(job)  # 记录保障成功
                        job.set_ckpt_time(self.time)  # 更新检查点时间为当前时间

                    if job["remain"] == 0:  # 作业剩余时间归零，表示完成
                        job["status"] = "end"  # 设置作业状态为结束
                        job["end_time"] = self.time  # 记录结束时间
                        self.end_job_num += 1  # 完成作业数加一
                        assert vc.release_resource(job)  # 释放作业占用的资源，断言成功
                        self.run_list[vc_name].remove(job)  # 从运行列表中移除
                        self.gpu_request_dict[vc_name][job["type"]] -= job["gpu_request"] * job["worker_num"]  # 减少GPU请求计数
                        if job["type"] == "Spot":  # 如果是Spot作业，再次记录成功（防止重复？但逻辑上可能冗余）
                            self.record_spot_succeed(job)
                    else:
                        job["remain"] -= 1  # 作业未完成，剩余时间减1

            """2. Allocate New / Pending Jobs"""  # 步骤2：分配新提交或等待中的作业
            # New Job  # 处理新到达的作业
            for idx in range(prev_index, self.total_job_num):  # 从上次处理位置开始遍历作业列表
                job = self.trace.job_list[idx]  # 获取作业
                if job["submit_time"] <= self.time:  # 如果作业提交时间不晚于当前模拟时间
                    self.pend_job(job)  # 将其加入等待队列
                    prev_index = idx + 1  # 更新已处理索引
                elif job["submit_time"] > self.time:  # 若作业尚未提交
                    prev_index = idx  # 记录当前位置
                    break  # 跳出循环（因作业按提交时间排序）

            # Pend Job  # 处理等待队列中的作业
            # NOTE: Sort by submit time -- FIFO  # 按提交时间排序，实现FIFO

            for vc in self.guar_que_list:  # 遍历每个VC的保障型（Guaranteed）等待队列
                self.guar_que_list[vc].sort(key=lambda x: x.__getitem__("submit_time"))  # 按提交时间排序
                que_ls = self.guar_que_list[vc].copy()  # 复制避免修改问题

                for job in que_ls:  # 遍历等待作业
                    place_flag, preempt_jobs = self.place_with_preemption(job)  # 尝试放置作业，可能需要抢占
                    if place_flag:  # 如果成功放置
                        self.run_guar(job)  # 将作业转为运行状态
                        self.preempt(job, preempt_jobs)  # 执行抢占操作（释放被抢占作业资源并重新排队）
                    else:
                        break  # 无法放置则跳出（因FIFO，后续作业也无法放置）

            for key in self.spot_que_list:  # 遍历每个VC的Spot等待队列
                # self.spot_que_list[key].sort(key=lambda x: x.__getitem__("submit_time"))  # 注释掉的排序（可能不需要？）
                spot_que_ls = self.spot_que_list[key].copy()  # 复制队列

                # candidate_vcs = self.cluster.spot_vc[key]  # 注释掉的候选VC逻辑
                for job in spot_que_ls:  # 遍历Spot等待作业
                    """
                    # 选vc
                    count_dict = {}
                    for vc in candidate_vcs:
                        if self.gpu_request_dict[vc]["Spot"] + job["gpu_request"] <= self.spot_quota[vc]["quota"]:
                            max_num = ((self.spot_quota[vc]["quota"] - self.gpu_request_dict[vc]["Spot"]) //
                                       job["gpu_request"])
                            count = self.placer[vc].preview_spot(job, max_num)
                            count_dict[vc] = count
                        else:
                            continue
                    count_dict = sorted(count_dict.items(), key=lambda kv: (kv[1], kv[0]))
                    """
                    # 检查是否在日志范围外，或在范围内且GPU请求不超过Spot配额
                    if ((self.time > self.args.log_range[1]) or
                            ((self.args.log_range[0] <= self.time <= self.args.log_range[1]) and
                            (self.gpu_request_dict[key]["Spot"] + job["gpu_request"] * job["worker_num"] <=
                             self.spot_quota[key]["quota"][job["guarantee_request"]]))):
                        if self.job_placer(job):  # 尝试放置作业（调用底层放置器）
                            self.run_spot(job)  # 成功则转为运行状态
                        else:
                            break  # 放置失败则跳出（后续作业也无法放置）

            """3. Log & Result Recorder"""  # 步骤3：日志记录与结果收集
            # Sample Cluster State Every Minute  # 每分钟采样集群状态
            if self.time % 60 == 0:  # 每60秒
                self.recorder.update_seq_recorder()  # 更新序列记录器

            if self.time % 86400 == 0:  # 每天记录运行日志
                self.runtime_log()  # 记录常规运行日志

                if self.args.log_range[0] <= self.time:  # 若在日志范围内
                    self.spot_runtime_log()  # 记录Spot相关运行日志

            if self.args.log_range[0] <= self.time <= self.args.log_range[1]:  # 在日志范围内
                self.update_guar_gpu_time()  # 更新保障型GPU使用时间统计

            self.time += 1  # 模拟时间前进1秒

        self.recorder.log_recorder(self._name, self.args.log_range, spot_quota_record=self.spot_quota_record)  # 最终记录日志
        # self.spot_scheduler_log(log_range)  # 注释掉的Spot调度日志

    def pend_job(self, job):  # 将作业加入等待队列
        job["status"] = "pend"  # 设置状态为等待
        if job["type"] == "Spot":  # 如果是Spot作业
            # key = job["gpu_model"] + '&&' + job["cluster_name"]  # 注释掉的key构造
            # self.spot_que_list[key].append(job)  # 注释掉的入队方式
            job.set_preempt_time(self.time)  # 设置被抢占时间为当前时间（首次入队即视为可能被抢占起点）
            self.spot_que_list[job["vc_name"]].append(job)  # 按VC名称加入Spot等待队列
        else:  # 保障型作业
            self.guar_que_list[job["vc_name"]].append(job)  # 加入保障型等待队列

    def run_spot(self, job):  # 将Spot作业转为运行状态
        job["start_time"] = self.time  # 记录开始时间
        job.set_ckpt_time(self.time)  # 设置检查点时间为当前时间
        if job["preempt_times"] == 0:  # 如果是首次运行
            job["queue"] = self.time - job["submit_time"]  # 队列等待时间 = 开始时间 - 提交时间
        else:  # 如果已被抢占过
            job["queue"] = job["queue"] + (self.time - job.get_preempt_time())  # 累加本次等待时间
        job["status"] = "run"  # 设置状态为运行
        if job["type"] == "Spot":  # 再次确认是Spot作业
            job.update({"spot_duration": 3600})  # 设置Spot保障周期为3600秒（1小时）
            self.spot_que_list[job["vc_name"]].remove(job)  # 从等待队列移除
            # key = job["gpu_model"] + '&&' + job["cluster_name"]  # 注释掉的key
            # self.spot_que_list[key].remove(job)  # 注释掉的移除方式
        else:
            raise ValueError  # 非Spot作业调用此方法报错
        self.run_list[job["vc_name"]].append(job)  # 加入运行列表
        self.gpu_request_dict[job["vc_name"]][job["type"]] += job["gpu_request"] * job["worker_num"]  # 增加GPU请求计数

    def preempt(self, job, preempt_jobs):  # 执行抢占操作
        vc_name = job["vc_name"]  # 获取VC名称
        for preempt_job in preempt_jobs:  # 遍历被抢占的作业列表
            preempt_job.update({"nodes": []})  # 清空节点分配信息
            if preempt_job["status"] == "run":  # 如果被抢占作业正在运行
                # 重新计算剩余时间：原剩余 + 抢占开销 + 当前运行周期内已运行时间（对检查点间隔取模）
                preempt_job["remain"] = (preempt_job["remain"] + self.preempt_overhead(preempt_job) +
                                         (self.time - preempt_job["start_time"]) % self.args.ckpt_interval)

                self.run_list[vc_name].remove(preempt_job)  # 从运行列表移除
                self.gpu_request_dict[vc_name][preempt_job["type"]] -= (
                        preempt_job["gpu_request"] * preempt_job["worker_num"])  # 减少GPU请求计数

                if preempt_job["type"] == "Spot" and preempt_job["spot_duration"] > 0:  # 如果是Spot且保障周期未过
                    self.record_spot_failed(vc_name, preempt_job)  # 记录保障失败（被抢占）
                self.pend_job(preempt_job)  # 重新加入等待队列
        job["remain"] += self.preempt_overhead(job)  # 为新放置的作业增加抢占开销时间

    def spot_runtime_log(self):  # Spot运行时日志记录
        failed, succeed = 0, 0  # 初始化集群级失败和成功计数
        for vc in self.cluster.vc_dict:  # 遍历所有VC
            spot_failed_ratio = 0  # 初始化失败率
            spot_total_num = self.spot_failed[vc] + self.spot_succeed[vc]  # 计算该VC总保障周期数
            if spot_total_num > 0:  # 避免除零
                spot_failed_ratio = round(self.spot_failed[vc] / spot_total_num, 4)  # 计算失败率
            self.logger.info(f"VC: {vc} | {spot_total_num} spot's guarantee hours | "  # 记录VC级Spot保障统计
                             f"Preemption_rate {spot_failed_ratio} | "
                             f"{self.spot_succeed[vc]} succeed | {self.spot_failed[vc]} preempted")
            failed += self.spot_failed[vc]  # 累加集群失败数
            succeed += self.spot_succeed[vc]  # 累加集群成功数

        spot_failed_ratio = 0  # 初始化集群失败率
        spot_total_num = failed + succeed  # 集群总保障周期数
        if spot_total_num > 0:  # 避免除零
            spot_failed_ratio = round(failed / spot_total_num, 4)  # 计算集群失败率
        self.logger.info(f"Cluster: {self.cluster_name} | {spot_total_num} spot's guarantee hours | "  # 记录集群级统计
                         f"Preemption_rate {spot_failed_ratio} | "
                         f"{succeed} succeed | {failed} preempted")

    def place_with_preemption(self, job):  # 带抢占的作业放置逻辑
        gpu_request = job["gpu_request"]  # 获取作业GPU请求量
        vc = self.cluster.vc_dict[job["vc_name"]]  # 获取对应VC

        if gpu_request < 1.0:  # 如果是碎卡请求（小于1卡）
            flag, node, gpu, preempt_spots = self.frag_preempt(job)  # 尝试碎卡抢占
            if flag:  # 如果成功
                for spot in preempt_spots:  # 释放被抢占作业的资源
                    vc.release_resource(spot)
                assert node.allocate_share_gpu(gpu, job)  # 分配共享GPU（碎卡）
                job["nodes"].append({node.node_name: [gpu]})  # 记录分配的节点和GPU
                return True, preempt_spots  # 返回成功和被抢占作业列表

        flag, alloc_node, alloc_gpus, preempt_spots = self.select_with_preemption(job)  # 尝试整卡抢占
        if flag:  # 如果成功
            for spot in preempt_spots:  # 释放被抢占作业资源
                vc.release_resource(spot)
            assert alloc_node.allocate_gpus_with_preemption(alloc_gpus, job)  # 分配整卡GPU
            job["nodes"].append({alloc_node.node_name: alloc_gpus})  # 记录分配信息
            return True, preempt_spots  # 返回成功和被抢占作业列表
        return False, None  # 放置失败

    # 碎卡抢占  # 碎卡抢占方法
    def frag_preempt(self, job):  # 碎卡抢占实现
        job_gpu_num = job["gpu_request"]  # 作业所需GPU量（<1.0）
        vc = self.cluster.vc_dict[job["vc_name"]]  # 获取VC

        # 筛选可行节点，模拟调度器Filter阶段  # 筛选有足够碎片空间的节点
        frag_gpus = []  # 存储候选碎片GPU
        min_gpu = 1.0  # 初始化最小碎片大小（实际记录的是1 - 已分配量）
        for node in vc.node_list:  # 遍历VC中所有节点
            for i in range(node.num_gpus):  # 遍历每个GPU
                galloc = node.node_type_galloc[i]["HP"]  # 获取该GPU上高优先级（保障型）已分配量
                if 0 < galloc < 1.0 - job_gpu_num:  # 如果有碎片且碎片足够大（1 - galloc >= job_gpu_num）
                    if 1.0 - galloc < min_gpu:  # 选择碎片最小的（最紧凑）
                        frag_gpus = [[node, i, 1.0 - galloc]]  # 更新候选
                        min_gpu = 1.0 - galloc

        # 寻找最优节点，模拟调度器Score阶段  # 选择最优碎片
        if len(frag_gpus) == 0:  # 无合适碎片
            return False, None, None, None  # 返回失败
        node, gpu = frag_gpus[0][0], frag_gpus[0][1]  # 取第一个（也是唯一一个，因只保留最小）
        spots = self.frag_preempt_cost(job_gpu_num, node, gpu)  # 计算需要抢占的Spot作业
        return True, node, gpu, spots  # 返回成功及信息

    # 整卡抢占  # 整卡抢占方法
    def select_with_preemption(self, job):  # 整卡抢占实现
        job_gpu_num = int(max(job["gpu_request"], 1))  # 作业所需整卡数（至少1）
        vc = self.cluster.vc_dict[job["vc_name"]]  # 获取VC

        # 筛选可行节点，模拟调度器Filter阶段  # 筛选有足够空闲卡（含可抢占）的节点
        avail_node_list = []  # 候选节点列表
        min_gpu = 16  # 初始化最小空闲卡数（假设最大16卡）
        for node in vc.node_list:  # 遍历节点
            free_gpus = node.check_free_gpus_with_preemption()  # 获取可释放的GPU数（含抢占Spot）
            if job_gpu_num <= free_gpus:  # 如果足够
                if free_gpus < min_gpu:  # 选择空闲卡最少的（最紧凑）
                    avail_node_list = [node]  # 更新候选列表
                    min_gpu = free_gpus

        # 寻找最优节点，模拟调度器Score阶段  # 选择最优节点
        if len(avail_node_list) == 0:  # 无候选节点
            return False, None, None, None  # 返回失败
        node = avail_node_list[0]  # 取第一个（唯一一个）
        gpus, spots = self.preempt_cost(job_gpu_num, node)  # 计算需分配的GPU和抢占的Spot作业
        return True, node, gpus, spots  # 返回成功及信息

    # 碎卡抢占Score函数  # 碎卡抢占成本计算（实际是确定抢占哪些作业）
    @staticmethod
    def frag_preempt_cost(job_gpu_num, node, gpu):  # 计算碎卡抢占所需移除的Spot作业
        free_frag_gpu = 1.0 - node.node_galloc[gpu]  # 当前GPU上可用碎片大小
        preempt_spots = []  # 被抢占作业列表
        preempt_spots_index = set()  # 用于去重的作业索引集合
        if free_frag_gpu < job_gpu_num:  # 如果当前碎片不足
            jobs = node.node_gpu_dict[gpu]  # 获取该GPU上运行的所有作业实例
            for job in jobs:  # 遍历
                if job["type"] == "Spot":  # 只抢占Spot作业
                    if job["job_index"] not in preempt_spots_index:  # 避免重复添加同一作业
                        preempt_spots_index.add(job["job_index"])
                        preempt_spots.append(job)
                    free_frag_gpu = free_frag_gpu + job["gpu_request"]  # 累加释放的碎片
                    if free_frag_gpu >= job_gpu_num:  # 如果已足够
                        break  # 停止
        return preempt_spots  # 返回需抢占的Spot作业列表

    # 整卡抢占Score函数  # 整卡抢占成本计算
    @staticmethod
    def preempt_cost(job_gpu_num, node):  # 计算整卡抢占所需GPU和作业
        gpus = []  # 分配的GPU列表
        preempt_spots = []  # 被抢占作业列表
        preempt_spot_indexes = set()  # 去重集合
        for k, v in node.node_gpu_dict.items():  # 遍历每个GPU及其上的作业
            priority_galloc = node.node_type_galloc[k]["HP"]  # 获取高优先级（保障型）分配量
            if priority_galloc == 0.0:  # 如果该GPU完全空闲（无保障型作业）
                gpus.append(k)  # 加入分配列表
                for inst in v:  # 遍历该GPU上所有作业实例
                    if inst["job_index"] not in preempt_spot_indexes:  # 去重
                        preempt_spot_indexes.add(inst["job_index"])
                        preempt_spots.append(inst)
                if len(gpus) == job_gpu_num:  # 如果已分配足够GPU
                    break  # 停止
        return gpus, preempt_spots  # 返回GPU列表和被抢占作业列表

    def record_spot_failed(self, vc_name, preempt_job):  # 记录Spot保障失败
        preempt_job["preempt_times"] += 1  # 被抢占次数加一
        self.preemption_times += 1  # 全局抢占次数加一
        self.spot_failed[vc_name] += 1  # 对应VC的失败计数加一
        vc = self.cluster.vc_dict[vc_name]  # 获取VC
        vc.record_spot(self.time, preempt_job, succeed=0)  # VC级记录失败事件

    def record_spot_succeed(self, job):  # 记录Spot保障成功
        vc_name = job["vc_name"]  # 获取VC名称
        self.spot_succeed[vc_name] += 1  # 对应VC成功计数加一
        vc = self.cluster.vc_dict[vc_name]  # 获取VC
        vc.record_spot(self.time, job, succeed=1)  # VC级记录成功事件
        if self.args.log_range[0] <= self.time <= self.args.log_range[1]:  # 在日志范围内
            if job["remain"] > 0:  # 如果作业未完成（因达到保障周期被记录）
                # 累加GPU时间：GPU数 * 工作进程数 * 检查点间隔（即本次保障周期长度）
                self.spot_gpu_time[vc_name] += job["gpu_request"] * job["worker_num"] * self.args.ckpt_interval
            else:  # 如果作业刚好完成
                # 累加GPU时间：GPU数 * 工作进程数 * 实际运行的最后周期长度
                self.spot_gpu_time[vc_name] += job["gpu_request"] * job["worker_num"] * (job["duration"] % self.args.ckpt_interval)

    """
    def spot_scheduler_log(self, log_range):  # 注释掉的Spot调度日志方法
        self.log_recorder(self._name, log_range)
        spot_failed_ratio = 0
        spot_total_num = self.spot_failed + self.spot_succeed + self.spot_expired
        if spot_total_num > 0:
            spot_failed_ratio = round(self.spot_failed / spot_total_num, 4)
        self.logger.info(f"{self._cluster_name} | {spot_total_num} spot's guarantee hours | "
                         f"{self.spot_expired} expired | {self.spot_succeed} succeed | "
                         f"{self.spot_failed} preempted | Preemption_rate {spot_failed_ratio}")
    """
