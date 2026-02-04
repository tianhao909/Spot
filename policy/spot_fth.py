import pandas as pd  # 导入pandas用于时间处理

from .policy import Policy  # 导入基类调度策略
from estimator.gpu_request_estimator import GPURequestEstimator  # 导入GPU请求量估计器


class SpotScheduler(Policy):
    def __init__(self, trace, cluster, args, log_dir, logger):
        super(SpotScheduler, self).__init__(trace, cluster, args, log_dir, logger)  # 调用父类初始化
        self._name = "spot_scheduler"  # 调度器名称
        self.estimator = GPURequestEstimator(args)  # 初始化GPU请求估计器
        self.spot_failed, self.spot_succeed = self.init_count_dict(), self.init_count_dict()  # 初始化Spot作业成功/失败计数字典

    def simulate(self):
        prev_index = 0  # 上次处理到的作业索引

        while self.end_job_num != self.total_job_num:  # 模拟直到所有作业结束

            """0. Update Spot Quota"""  # 每5分钟更新一次Spot配额
            if self.time % 300 == 0:
                if self.args.log_range[0] <= self.time <= self.args.log_range[1]:  # 在日志记录时间段内
                    # 语法解析
                    # 1. pd.Timestamp(self.args.trace_range[0])：
                    #   ○ 创建一个 Pandas Timestamp 对象，表示模拟开始时间
                    #   ○ self.args.trace_range[0] 是模拟的起始时间点，通常是一个日期时间字符串
                    # 2. pd.Timedelta(seconds=self.time)：
                    #   ○ 创建一个 Pandas Timedelta 对象，表示经过的时间差
                    #   ○ self.time 是模拟器中经过的秒数
                    # 3. 两者相加得到当前模拟时间对应的实际时间戳
                    # 实际例子说明
                    # 假设我们有以下设置：
                    # ● self.args.trace_range[0] = "2023-01-01 00:00:00" （模拟开始时间）
                    # ● self.time = 3600 （模拟已经运行了3600秒，即1小时）
                    # 那么执行过程如下：
                    # 1. pd.Timestamp("2023-01-01 00:00:00") 创建一个时间戳对象表示 2023年1月1日 00:00:00
                    # 2. pd.Timedelta(seconds=3600) 创建一个时间差对象表示 1小时
                    # 3. 两者相加得到 pd.Timestamp("2023-01-01 01:00:00")
                    now_timestamp = pd.Timestamp(self.args.trace_range[0]) + pd.Timedelta(seconds=self.time)  # 计算当前模拟时间戳
                    self.logger.info(
                        f"{self.cluster_name} | Simulation Time: {now_timestamp}"  # 记录当前模拟时间
                    )
                    org_request_df = self.recorder.agg_seq_recorder()  # 获取当前GPU请求聚合数据
                    
                    if self.time % 86400 == 0:  # 每24小时训练一次估计器
                        self.estimator.train(org_request_df, now_timestamp)
                    self.update_spot_quota(org_request_df, now_timestamp)  # 更新Spot配额
                for vc_name in self.guar_que_list:  # 更新所有VC的驱逐分数
                    vc = self.cluster.vc_dict[vc_name]
                    vc.update_eviction_score(self.time)

            """1. Check & Release End Jobs"""  # 检查并释放已完成或达到保障周期的作业
            for vc_name in self.run_list:
                run_ls = self.run_list[vc_name].copy()  # 复制运行列表避免遍历时修改
                vc = self.cluster.vc_dict[vc_name]
                for job in run_ls:
                    if job["type"] == "Spot" and self.time - job.get_ckpt_time() >= job["spot_duration"]:  # Spot作业达到保障周期（1小时）
                        self.record_spot_succeed(job)  # 记录成功完成一个保障周期
                        job.set_ckpt_time(self.time)  # 更新检查点时间

                    if job["remain"] == 0:  # 作业剩余时间归零，完全结束
                        job["status"] = "end"
                        job["end_time"] = self.time
                        self.end_job_num += 1
                        assert vc.release_resource(job)  # 释放资源
                        self.run_list[vc_name].remove(job)  # 从运行列表移除
                        self.gpu_request_dict[vc_name][job["type"]] -= job["gpu_request"]  # 减少GPU请求统计
                        if job["type"] == "Spot":
                            self.record_spot_succeed(job)  # 记录Spot作业成功结束
                        else:
                            self.guar_request_dict[job["org_key"]] -= job["gpu_request"]  # 减少保障型作业请求
                    else:
                        job["remain"] -= 1  # 作业剩余时间减1

            """2. Allocate New / Pending Jobs"""  # 分配新提交和等待中的作业
            # New Job: 处理新提交的作业
            for idx in range(prev_index, self.total_job_num):
                job = self.trace.job_list[idx]
                if job["submit_time"] <= self.time:  # 作业已到达
                    self.pend_job(job)  # 加入等待队列
                    prev_index = idx + 1
                elif job["submit_time"] > self.time:  # 作业未到达，更新索引并跳出
                    prev_index = idx
                    break

            # Pend Job: 处理保障型（Guaranteed）等待队列中的作业
            # NOTE: Sort by submit time -- FIFO（但实际按GPU请求降序、提交时间升序排序）
            for vc in self.guar_que_list:
                # 排序：GPU请求量大的优先，相同则提交早的优先
                self.guar_que_list[vc].sort(key=lambda x: (-x.__getitem__("gpu_request"),
                                                           x.__getitem__("submit_time")))
                que_ls = self.guar_que_list[vc].copy()  # 复制队列避免修改问题
                failed_gpu_num = 16  # 记录上次分配失败的GPU数量（用于跳过更大的请求）

                for job in que_ls:
                    if job["gpu_request"] >= failed_gpu_num:  # 跳过比上次失败更大的请求
                        continue
                    if self.job_placer(job):  # 尝试正常分配（不抢占）
                        self.run_guar(job)  # 运行保障型作业
                    elif self.time >= self.args.log_range[0]:  # 在日志时间段内尝试抢占
                        place_flag, preempt_jobs = self.place_with_preemption(job)  # 尝试抢占分配
                        if place_flag:
                            self.run_guar(job)  # 运行作业
                            self.preempt(job, preempt_jobs)  # 执行抢占
                        else:
                            failed_gpu_num = job["gpu_request"]  # 更新失败GPU数
                    else:
                        failed_gpu_num = job["gpu_request"]  # 更新失败GPU数

            # 处理Spot等待队列中的作业
            for key in self.spot_que_list:
                vc = self.cluster.vc_dict[key]
                # 排序：GPU请求量大的优先，worker数少的优先，提交早的优先
                self.spot_que_list[key].sort(key=lambda x: (-x.__getitem__("gpu_request"),
                                                  x.__getitem__("worker_num"),
                                                  x.__getitem__("submit_time")))
                spot_que_ls = self.spot_que_list[key].copy()
                failed_gpu_num = 16

                for job in spot_que_ls:
                    if job["gpu_request"] >= failed_gpu_num:  # 跳过更大的请求
                        continue
                    # 检查是否在日志时间段外，或在时间段内且不超过Spot配额
                    if ((self.time > self.args.log_range[1]) or
                            ((self.args.log_range[0] <= self.time <= self.args.log_range[1]) and
                            (self.gpu_request_dict[key]["Spot"] + job["gpu_request"] * job["worker_num"] <=
                             self.spot_quota[key]["quota"][job["guarantee_request"]]))):
                        if self.job_placer(job):  # 尝试分配
                            self.run_spot(job)  # 运行Spot作业
                        else:
                            vc.release_resource(job)  # 释放可能已分配的资源
                            job.update({"nodes": []})  # 清空节点分配信息
                            failed_gpu_num = job["gpu_request"]  # 更新失败GPU数

            """3. Log & Result Recorder"""  # 日志和结果记录
            # 每分钟采样一次集群状态
            if self.time % 60 == 0:
                self.recorder.update_seq_recorder()

            if self.time % 86400 == 0:  # 每24小时记录运行日志
                self.runtime_log()

                if self.args.log_range[0] <= self.time:  # 在日志时间段内记录Spot日志
                    self.spot_runtime_log()

            if self.args.log_range[0] <= self.time <= self.args.log_range[1]:  # 更新Spot GPU时间统计
                self.update_guar_gpu_time()

            self.time += 1  # 模拟时间前进1秒

        # 模拟结束后记录最终结果
        self.recorder.log_recorder(self._name, self.args.log_range, spot_quota_record=self.spot_quota_record)
        # self.spot_scheduler_log(log_range)

    def pend_job(self, job):
        job["status"] = "pend"  # 设置作业状态为等待
        if job["type"] == "Spot":
            # key = job["gpu_model"] + '&&' + job["cluster_name"]  # （已注释）旧的key方式
            job.set_preempt_time(self.time)  # 记录被抢占时间（用于计算排队时间）
            self.spot_que_list[job["vc_name"]].append(job)  # 加入Spot等待队列
        else:
            self.guar_que_list[job["vc_name"]].append(job)  # 加入保障型等待队列

    def run_spot(self, job):
        job["start_time"] = self.time  # 记录开始时间
        job.set_ckpt_time(self.time)  # 设置检查点时间
        if job["preempt_times"] == 0:  # 首次运行
            job["queue"] = self.time - job["submit_time"]  # 计算排队时间
        else:  # 被抢占后重新运行
            job["queue"] = job["queue"] + (self.time - job.get_preempt_time())  # 累加排队时间
        job["status"] = "run"  # 设置状态为运行
        if job["type"] == "Spot":
            job.update({"spot_duration": 3600})  # 设置Spot保障周期为1小时
            self.spot_que_list[job["vc_name"]].remove(job)  # 从等待队列移除
        else:
            raise ValueError  # 非Spot作业不应调用此方法
        self.run_list[job["vc_name"]].append(job)  # 加入运行列表
        self.gpu_request_dict[job["vc_name"]][job["type"]] += job["gpu_request"]  # 增加GPU请求统计

    def preempt(self, job, preempt_jobs):
        vc_name = job["vc_name"]
        for preempt_job in preempt_jobs:  # 遍历要抢占的作业
            preempt_job.update({"nodes": []})  # 清空节点分配
            if preempt_job["status"] == "run":  # 如果正在运行
                # 计算剩余时间：原剩余时间 + 抢占开销 + 未完成的检查点周期
                preempt_job["remain"] = (preempt_job["remain"] + self.preempt_overhead(preempt_job) +
                                         (self.time - preempt_job["start_time"]) % self.args.ckpt_interval)

                self.run_list[vc_name].remove(preempt_job)  # 从运行列表移除
                self.gpu_request_dict[vc_name][preempt_job["type"]] -= preempt_job["gpu_request"]  # 减少GPU请求

                if preempt_job["type"] == "Spot" and preempt_job["spot_duration"] > 0:  # 如果是Spot且有保障周期
                    self.record_spot_failed(vc_name, preempt_job)  # 记录抢占失败
                self.pend_job(preempt_job)  # 重新加入等待队列
        job["remain"] += self.preempt_overhead(job)  # 为新作业增加抢占开销

    def spot_runtime_log(self):
        failed, succeed = 0, 0  # 初始化集群总计数
        for vc in self.cluster.vc_dict:  # 遍历每个VC
            spot_failed_ratio = 0
            spot_total_num = self.spot_failed[vc] + self.spot_succeed[vc]  # 该VC的Spot保障周期总数
            if spot_total_num > 0:
                spot_failed_ratio = round(self.spot_failed[vc] / spot_total_num, 4)  # 计算驱逐率
            self.logger.info(f"VC: {vc} | {spot_total_num} spot's guarantee hours | "
                             f"Preemption_rate {spot_failed_ratio} | "
                             f"{self.spot_succeed[vc]} succeed | {self.spot_failed[vc]} preempted")
            failed += self.spot_failed[vc]  # 累加失败数
            succeed += self.spot_succeed[vc]  # 累加成功数

        spot_failed_ratio = 0
        spot_total_num = failed + succeed  # 集群总计数
        if spot_total_num > 0:
            spot_failed_ratio = round(failed / spot_total_num, 4)
        self.logger.info(f"Cluster: {self.cluster_name} | {spot_total_num} spot's guarantee hours | "
                         f"Preemption_rate {spot_failed_ratio} | "
                         f"{succeed} succeed | {failed} preempted")

    def place_with_preemption(self, job):
        gpu_request = job["gpu_request"]
        vc = self.cluster.vc_dict[job["vc_name"]]

        if gpu_request < 1.0:  # 小于1卡的作业尝试碎卡抢占
            flag, node, gpu, preempt_spots = self.frag_preempt(job)
            if flag:
                for spot in preempt_spots:  # 释放被抢占作业的资源
                    vc.release_resource(spot)
                assert node.allocate_share_gpu(gpu, job)  # 分配共享GPU
                job["nodes"].append({node.node_name: [gpu]})  # 记录分配
                return True, preempt_spots

        # 整卡抢占
        flag, alloc_node, alloc_gpus, preempt_spots = self.select_with_preemption(job)
        if flag:
            for spot in preempt_spots:  # 释放被抢占作业的资源
                vc.release_resource(spot)
            assert alloc_node.allocate_gpus_with_preemption(alloc_gpus, job)  # 分配整卡（允许抢占）
            job["nodes"].append({alloc_node.node_name: alloc_gpus})  # 记录分配
            return True, preempt_spots
        return False, None  # 无法分配

    # 碎卡抢占（用于小于1卡的作业）
    def frag_preempt(self, job):
        job_gpu_num = job["gpu_request"]
        vc = self.cluster.vc_dict[job["vc_name"]]

        # 筛选可行节点，模拟调度器Filter阶段：找有足够碎片空间的GPU
        frag_gpus = []
        min_gpu = 1.0  # 记录最小碎片大小
        for node in vc.node_list:
            for i in range(node.num_gpus):
                galloc = node.node_type_galloc[i]["HP"]  # HP作业占用比例
                if 0.0 < galloc < 1.0 - job_gpu_num:  # 有HP作业但剩余空间足够
                    if 1.0 - galloc < min_gpu:
                        frag_gpus = [[node, i, 1.0 - galloc]]  # 更新最小碎片
                        min_gpu = 1.0 - galloc
                    elif 1.0 - galloc == min_gpu:
                        frag_gpus.append([node, i, 1.0 - galloc])  # 添加相同碎片

        # 寻找最优节点，模拟调度器Score阶段
        best_node, best_gpu, best_spots = None, None, None
        if len(frag_gpus) == 0:  # 无可用碎片
            return False, best_node, best_gpu, best_spots
        min_cost = 20.0
        for card in frag_gpus:
            node, gpu = card[0], card[1]
            cost, spots = self.frag_preempt_cost(job, node, gpu)  # 计算抢占代价
            if cost < min_cost:
                best_node, best_gpu, best_spots = node, gpu, spots
                min_cost = cost
        return True, best_node, best_gpu, best_spots

    # 碎卡抢占Score函数：计算抢占代价
    def frag_preempt_cost(self, guar_job, node, gpu):
        jobs = node.node_gpu_dict[gpu]
        free_frag_gpu = 1.0 - node.node_type_galloc[gpu]["HP"]  # 当前GPU剩余空间（不含Spot）
        preempt_cost = {}
        for job in jobs:
            if job["type"] == "Spot" and job["job_index"] not in preempt_cost:
                worker_num = 0  # 本GPU上该作业的副本数
                for node_dict in job["nodes"]:
                    for k, v in node_dict.items():
                        if k == node.node_name and gpu in v:
                            worker_num += 1
                assert worker_num > 0
                cost = job.get_preempt_cost(self.time)  # 获取抢占代价
                preempt_cost[job["job_index"]] = (job, cost, worker_num * job["gpu_request"])

        # 候选Spot集合为空
        if len(preempt_cost) == 0:
            return 0, set()

        # 按抢占代价降序排序（代价高的优先保留）
        preempt_cost = sorted(preempt_cost.values(), key=lambda x: x[1], reverse=True)
        preempt_spots = []
        l, r = 0, len(preempt_cost) - 1
        # 双指针选择要抢占的作业：先尝试保留高代价作业
        while l < r:
            while l <= r and free_frag_gpu - preempt_cost[l][2] >= guar_job["gpu_request"]:
                free_frag_gpu -= preempt_cost[l][2]
                l += 1
            if l > r:
                break
            preempt_spots.append(preempt_cost[l][0])
            l += 1
            while l <= r and free_frag_gpu - preempt_cost[r][2] >= guar_job["gpu_request"]:
                free_frag_gpu -= preempt_cost[r][2]
                r -= 1
            if l > r:
                break
            preempt_spots.append(preempt_cost[r][0])
            r -= 1
        cost = self.calc_preempt_cost(guar_job["vc_name"], preempt_spots)  # 计算总代价
        return cost, preempt_spots

    # 整卡抢占
    def select_with_preemption(self, job):
        job_gpu_num = int(max(job["gpu_request"], 1))  # 作业所需GPU数（至少1）
        vc = self.cluster.vc_dict[job["vc_name"]]

        # 筛选可行节点，模拟调度器Filter阶段：找有足够可抢占GPU的节点
        avail_node_list = []
        min_gpu = 16  # 记录最小可用GPU数
        for node in vc.node_list:
            free_gpus = node.check_free_gpus_with_preemption()  # 可抢占的GPU数
            if job_gpu_num <= free_gpus:
                if free_gpus < min_gpu:
                    avail_node_list = [node]  # 更新最小可用节点列表
                    min_gpu = free_gpus
                elif free_gpus == min_gpu:
                    avail_node_list.append(node)

        # 寻找最优节点，模拟调度器Score阶段
        best_node, best_gpus, best_spots = None, None, None
        if len(avail_node_list) == 0:  # 无可用节点
            return False, best_node, best_gpus, best_spots
        min_cost = 20.0
        for node in avail_node_list:
            cost, gpus, spots = self.preempt_cost(job, node)  # 计算抢占代价
            if cost < min_cost:
                best_node, best_gpus, best_spots = node, gpus, spots
                min_cost = cost
        return True, best_node, best_gpus, best_spots

    # 整卡抢占Score函数：计算抢占代价
    def preempt_cost(self, guar_job, node):
        job_gpu_num = int(max(guar_job["gpu_request"], 1))
        candidate_gpus = set()  # 候选GPU集合（无HP作业的GPU）
        preempt_cost = {}
        for k, v in node.node_type_galloc.items():
            if v["HP"] == 0.0:  # 无HP作业，可抢占
                candidate_gpus.add(k)
                jobs = node.node_gpu_dict[k]
                for job in jobs:
                    if job["job_index"] not in preempt_cost:
                        job_gpus = set()
                        for node_dict in job["nodes"]:
                            for kk, vv in node_dict.items():
                                if kk == node.node_name:
                                    job_gpus.update(vv)  # 获取该作业在本节点占用的所有GPU
                        cost = job.get_preempt_cost(self.time)
                        preempt_cost[job["job_index"]] = (job, cost, job_gpus)

        # 候选Spot集合为空
        if len(preempt_cost) == 0:
            return 0, list(candidate_gpus)[:job_gpu_num], set()

        # 按抢占代价降序排序
        preempt_cost = sorted(preempt_cost.values(), key=lambda x: x[1], reverse=True)
        preempt_spots = []
        l, r = 0, len(preempt_cost) - 1
        # 双指针选择要抢占的作业
        while l <= r:
            while l <= r and len(candidate_gpus - preempt_cost[l][2]) >= job_gpu_num:
                candidate_gpus = candidate_gpus - preempt_cost[l][2]  # 移除高代价作业占用的GPU
                l += 1
            if l > r:
                break
            preempt_spots.append(preempt_cost[l][0])
            l += 1
            while l <= r and len(candidate_gpus - preempt_cost[r][2]) >= job_gpu_num:
                candidate_gpus = candidate_gpus - preempt_cost[r][2]  # 移除低代价作业占用的GPU
                r -= 1
            if l > r:
                break
            preempt_spots.append(preempt_cost[r][0])
            r -= 1
        cost = self.calc_preempt_cost(guar_job["vc_name"], preempt_spots)  # 计算总代价
        return cost, list(candidate_gpus)[:job_gpu_num], preempt_spots

    # 抢占对优化目标的损失计算
    def calc_preempt_cost(self, vc_name, preempt_spots):
        running_spots_num = 0
        total_cost = 0.0
        for spot in preempt_spots:
            total_cost += spot.get_preempt_cost(self.time)  # 累加抢占代价
            if spot["status"] == "run":
                running_spots_num += 1  # 统计正在运行的被抢占作业数
        vc = self.cluster.vc_dict[vc_name]
        # 计算综合代价：驱逐率 + 归一化的总抢占代价
        cost = ((self.spot_failed[vc_name] + running_spots_num) /
                (self.spot_failed[vc_name] + self.spot_succeed[vc_name] + running_spots_num)) + (
                       5.0 * total_cost / (vc.total_gpus * self.timespan))
        return cost

    def record_spot_failed(self, vc_name, preempt_job):
        preempt_job["preempt_times"] += 1  # 抢占次数加1
        self.preemption_times += 1  # 全局抢占次数加1
        self.spot_failed[vc_name] += 1  # 该VC的Spot失败计数加1
        vc = self.cluster.vc_dict[vc_name]
        vc.record_spot(self.time, preempt_job, succeed=0)  # 记录Spot失败日志

    def record_spot_succeed(self, job):
        vc_name = job["vc_name"]
        self.spot_succeed[vc_name] += 1  # 该VC的Spot成功计数加1
        vc = self.cluster.vc_dict[vc_name]
        vc.record_spot(self.time, job, succeed=1)  # 记录Spot成功日志
        if self.args.log_range[0] < self.time <= self.args.log_range[1]:  # 在日志时间段内
            if job["remain"] > 0:  # 作业未结束
                self.spot_gpu_time[vc_name] += job["gpu_request"] * job["worker_num"] * self.args.ckpt_interval  # 累加GPU时间
            else:  # 作业结束
                self.spot_gpu_time[vc_name] += (job["gpu_request"] * job["worker_num"] *
                                                (job["duration"] % self.args.ckpt_interval))  # 累加剩余GPU时间
