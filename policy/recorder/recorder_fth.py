import pandas as pd  # 导入pandas库，用于数据处理
import os  # 导入os模块，用于操作系统相关功能（如路径操作）


class Recorder:
    def __init__(self, policy, log_dir):
        self.policy = policy  # 保存传入的调度策略对象
        self._log_dir = log_dir  # 保存日志存储目录路径
        self.logger = policy.logger  # 获取策略中已配置的日志记录器

        # 单集群（VC）级别的记录字段定义
        self.vc_record_columns = ["time", "vc_name", "total_gpu_num", "idle_gpu_num", "guar_gpu_request",
                                  "spot_gpu_request", "guar_que_gpu_num", "spot_que_gpu_num",
                                  "run_job_num",  "guar_que_job_num",  "spot_que_job_num",
                                  "total_node_num", "consolidate_node_num", "shared_node_num"]

        # 全局（跨VC）聚合的记录字段定义
        self.record_columns = ["time", "total_gpu_num", "idle_gpu_num", "guar_gpu_request", "spot_gpu_request",
                               "guar_que_gpu_num", "spot_que_gpu_num", "run_job_num", "guar_que_job_num",
                               "spot_que_job_num", "total_node_num", "consolidate_node_num", "shared_node_num"]

        # 成本组织维度GPU需求数据字段（用于OrgLinear算法）
        self.org_request_columns = ["time", "org_key", "gpu_request"]

        # Spot额度记录字段
        self.spot_quota_columns = ["time", "vc_name", "guarantee_hour", "predict_free", "eta"]

        self.vc_record_df_list = []  # 存储每个时间步的VC级别记录DataFrame
        self.record_df_list = []     # 存储每个时间步的全局聚合记录DataFrame
        self.org_request_df_list = []  # 存储每个时间步的组织维度GPU请求记录

        self.train_start_timestamp = pd.Timestamp("2024-03-01 20:00:00")  # 训练数据的起始时间戳，用于时间转换

    def update_seq_recorder(self):
        vc_record_data = []  # 初始化当前时间步的VC记录数据列表
        for vc_name in self.policy.cluster.vc_dict:  # 遍历所有VC（虚拟集群）
            vc = self.policy.cluster.vc_dict[vc_name]  # 获取当前VC对象
            vc_record_data.append([self.policy.time, vc_name, vc.total_gpus, vc.vc_free_gpus(),
                                   self.policy.gpu_request_dict[vc_name]["HP"],  # 高优（Guarantee）GPU请求量
                                   self.policy.gpu_request_dict[vc_name]["Spot"],  # Spot GPU请求量
                                   sum(job.__getitem__("gpu_request") for job in self.policy.guar_que_list[vc_name]),  # 高优队列中GPU总需求数
                                   sum(job.__getitem__("gpu_request") for job in self.policy.spot_que_list[vc_name]),  # Spot队列中GPU总需求数
                                   len(self.policy.run_list[vc_name]),  # 正在运行的作业数
                                   len(self.policy.guar_que_list[vc_name]),  # 高优队列作业数
                                   len(self.policy.spot_que_list[vc_name]),  # Spot队列作业数
                                   vc.node_num,  # VC中总节点数
                                   vc.consolidate_node_num(),  # 独占节点数（仅运行一个VC的作业）
                                   vc.shared_node_num()])  # 共享节点数（多个VC作业共用）

        update_vc_record_df = pd.DataFrame(columns=self.vc_record_columns, data=vc_record_data)  # 构建当前时间步的VC记录DataFrame
        update_record_df = update_vc_record_df.groupby(["time"]).agg(
            {"total_gpu_num": "sum", "idle_gpu_num": "sum", "guar_gpu_request": "sum",
             "spot_gpu_request": "sum", "guar_que_gpu_num": "sum", "spot_que_gpu_num": "sum",
             "run_job_num": "sum", "guar_que_job_num": "sum", "spot_que_job_num": "sum",
             "total_node_num": "sum", "consolidate_node_num": "sum", "shared_node_num": "sum"}).reset_index()  # 按时间聚合所有VC数据得到全局统计

        self.vc_record_df_list.append(update_vc_record_df)  # 将当前VC记录加入列表
        self.record_df_list.append(update_record_df)  # 将当前全局记录加入列表

        org_request_data = []  # 初始化组织维度GPU请求数据
        for org_key in self.policy.guar_request_dict.keys():  # 遍历所有组织（org）
            org_request_data.append([self.policy.time, org_key, self.policy.guar_request_dict[org_key]])  # 添加当前时间步该组织的高优GPU请求量
        update_org_request_df = pd.DataFrame(columns=self.org_request_columns, data=org_request_data)  # 构建组织请求DataFrame
        self.org_request_df_list.append(update_org_request_df)  # 加入列表

    # 这两段代码是用于 聚合和处理序列记录数据的 核心函数，主要用于 整理模拟器生成的作业和资源使用数据，以便进一步分析和可视化。
    # 功能
        # 将分散存储在列表中的多个 DataFrame 合并成单一的 DataFrame，并传递给后续处理函数。
        
    # 数据结构
        # self.vc_record_df_list: 包含多个虚拟集群(Virtual Cluster)记录的 DataFrame 列表
        # self.record_df_list: 包含全局记录的 DataFrame 列表
        # self.org_request_df_list: 包含组织(Organization)请求数据的 DataFrame 列表
    # 执行过程
        # 使用 pd.concat() 将每个列表中的所有 DataFrame 合并成一个大的 DataFrame
        # 将合并后的 DataFrame 存储回相应的列表中（作为唯一元素）
        # 调用 process_seq_data 方法处理组织请求数据
        
    def agg_seq_recorder(self):
        
        vc_record_df = pd.concat(self.vc_record_df_list)  # 合并所有VC记录为一个大DataFrame
        record_df = pd.concat(self.record_df_list)        # 合并所有全局记录
        org_request_df = pd.concat(self.org_request_df_list)  # 合并所有组织请求记录
        # 1. 列表数据结构
            # self.vc_record_df_list = []    # 存储虚拟集群记录的DataFrame列表
            # self.record_df_list = []       # 存储全局记录的DataFrame列表
            # self.org_request_df_list = []  # 存储组织级别GPU请求记录的DataFrame列表
            # 这三个列表变量都是用来累积存储不同层级的记录数据：
                # vc_record_df_list: 每个虚拟集群(VC)级别的详细记录
                # record_df_list: 整个集群的汇总记录
                # org_request_df_list: 组织(Organization)级别的GPU请求记录
        
        # 2. DataFrame数据结构
            # 每个列表元素都是一个pandas DataFrame，包含不同的列：

                # vc_record_df (虚拟集群级别)
                    # self.vc_record_columns = [
                    #     "time",              # 时间戳
                    #     "vc_name",           # 虚拟集群名称
                    #     "total_gpu_num",     # 总GPU数量
                    #     "idle_gpu_num",      # 空闲GPU数量
                    #     "guar_gpu_request",  # 保证型GPU请求数量
                    #     "spot_gpu_request",  # Spot型GPU请求数量
                    #     "guar_que_gpu_num",  # 保证型队列中的GPU数量
                    #     "spot_que_gpu_num",  # Spot队列中的GPU数量
                    #     "run_job_num",       # 正在运行的作业数量
                    #     "guar_que_job_num",  # 保证型队列中的作业数量
                    #     "spot_que_job_num",  # Spot队列中的作业数量
                    #     "total_node_num",    # 总节点数
                    #     "consolidate_node_num",  # 合并节点数
                    #     "shared_node_num"    # 共享节点数
                    # ]
            # record_df (全局级别)
                # self.record_columns = [
                #     "time",              # 时间戳
                #     "total_gpu_num",     # 总GPU数量
                #     "idle_gpu_num",      # 空闲GPU数量
                #     "guar_gpu_request",  # 保证型GPU请求数量
                #     "spot_gpu_request",  # Spot型GPU请求数量
                #     "guar_que_gpu_num",  # 保证型队列中的GPU数量
                #     "spot_que_gpu_num",  # Spot队列中的GPU数量
                #     "run_job_num",       # 正在运行的作业数量
                #     "guar_que_job_num",  # 保证型队列中的作业数量
                #     "spot_que_job_num",  # Spot队列中的作业数量
                #     "total_node_num",    # 总节点数
                #     "consolidate_node_num",  # 合并节点数
                #     "shared_node_num"    # 共享节点数
                # ]
            # org_request_df (组织级别)
                # self.org_request_columns = [
                #     "time",         # 时间戳
                #     "org_key",      # 组织标识符
                #     "gpu_request"   # GPU请求数量
                # ]
                
            # 具体示例说明
            # 假设有以下模拟过程中的数据累积：
            # 1. 累积阶段示例
                # # 第1个时间点 (t=1000)
                # vc_record_df_t1 = pd.DataFrame({
                #     "time": [1000],
                #     "vc_name": ["VC_A"],
                #     "total_gpu_num": [100],
                #     "idle_gpu_num": [20],
                #     "guar_gpu_request": [50],
                #     "spot_gpu_request": [30],
                #     # ... 其他字段
                # })

                # # 第2个时间点 (t=2000)
                # vc_record_df_t2 = pd.DataFrame({
                #     "time": [2000],
                #     "vc_name": ["VC_A"],
                #     "total_gpu_num": [100],
                #     "idle_gpu_num": [10],
                #     "guar_gpu_request": [60],
                #     "spot_gpu_request": [30],
                #     # ... 其他字段
                # })

                # # 此时 vc_record_df_list = [vc_record_df_t1, vc_record_df_t2]
                
            # 2. 聚合后效果
                # # 调用 agg_seq_recorder() 后的结果
                # vc_record_df_aggregated = pd.DataFrame({
                #     "time": [1000, 2000],
                #     "vc_name": ["VC_A", "VC_A"],
                #     "total_gpu_num": [100, 100],
                #     "idle_gpu_num": [20, 10],
                #     "guar_gpu_request": [50, 60],
                #     "spot_gpu_request": [30, 30],
                #     # ... 其他字段
                # })

            # # 此时 vc_record_df_list = [vc_record_df_aggregated]
                # 3. Org Request 示例
                # # 组织级别的数据累积
                # org_request_df_t1 = pd.DataFrame({
                #     "time": [1000, 1000, 1000],
                #     "org_key": ["org1&&teamA", "org2&&teamB", "org1&&teamC"],
                #     "gpu_request": [10, 20, 15]
                # })

                # org_request_df_t2 = pd.DataFrame({
                #     "time": [2000, 2000, 2000],
                #     "org_key": ["org1&&teamA", "org2&&teamB", "org1&&teamC"],
                #     "gpu_request": [12, 18, 20]
                # })

            # # 聚合后通过 process_seq_data 转换为时间序列格式
            # processed_org_data = pd.DataFrame({
            #     "time": [1000, 2000],
            #     "org1&&teamA": [10, 12],
            #     "org2&&teamB": [20, 18],
            #     "org1&&teamC": [15, 20]
            # })
            # 这种方法使得系统能够高效地收集和处理大量的模拟数据，为后续的分析、可视化和机器学习模型训练提供完整而结构化的数据集。
        
        self.vc_record_df_list = [vc_record_df]  # 清空并保留合并后的结果（节省内存）
        self.record_df_list = [record_df]
        self.org_request_df_list = [org_request_df]
        return self.process_seq_data(org_request_df)  # 处理组织请求数据并返回

    # 功能
        # 将组织级别的 GPU 请求数据转换为更适合分析和可视化的格式。
    # 数据结构
        # 输入: org_request_df - 包含组织请求数据的 DataFrame，有以下列：
            # time: 时间戳（相对秒数）
            # org_key: 组织标识符（如"A10&&cluster&&13"）
            # gpu_request: GPU请求数量
        # 输出: org_data - 重塑后的 DataFrame，其中：
            # 行索引：绝对时间戳
            # 列：各个组织标识符
            # 值：对应时间点各组织的GPU请求数量
    def process_seq_data(self, org_request_df):
        # 执行过程详解
            # 1 数据拷贝和类型转换
            # 创建数据副本并确保数据类型正确。
        data = org_request_df.copy()  # 复制输入数据避免修改原始数据
        data['gpu_request'] = data['gpu_request'].astype(float)  # 确保GPU请求数为浮点型
        data['time'] = data['time'].astype(int)  # 确保时间为整型（秒）

        # 2 时间转换函数
            # 将相对时间（从模拟开始的秒数）转换为绝对时间戳。
            # 例如，如果 train_start_timestamp 是 "2024-03-01 20:00:00"，
            # 相对时间 3600 秒会被转换为 "2024-03-01 21:00:00"。
        def transform_time(delta_seconds):
            return self.train_start_timestamp + pd.Timedelta(seconds=delta_seconds)  # 将相对秒数转换为绝对时间戳

        data['time'] = data['time'].apply(transform_time)  # 应用时间转换
        
        # 3 数据透视重构
            # 将数据 从长格式转换为宽格式：
            # 创建一个新的 DataFrame，索引是所有唯一的时间戳
            # 对每个唯一的组织，创建一列，值为该组织在各时间点的GPU请求数量
        org_data = pd.DataFrame(index=data['time'].unique())  # 创建以时间为索引的空DataFrame
        for org in data.org_key.unique():  # 遍历所有组织
            org_data[org] = pd.Series(data=data[data.org_key == org].gpu_request.to_list(),
                                      index=data[data.org_key == org]['time'])  # 为每个组织创建时间序列列
        # 4 填充缺失值
            # 将缺失值（某组织在某时间点无请求）填充为0。
        org_data.fillna(0.0, inplace=True)  # 用0填充缺失值（未请求的时间点）
        return org_data  # 返回处理后的组织维度时间序列数据
    
        # 实际例子
            # 假设有如下输入数据 (org_request_df)：
                # time	org_key	gpu_request
                # 0	A10&&cluster&&13	2.0
                # 0	A10&&cluster&&14	1.0
                # 60	A10&&cluster&&13	3.0
                # 60	A10&&cluster&&15	2.0
            # 经过 transform_time 转换后（假设 train_start_timestamp 是 "2024-03-01 20:00:00"）：
                # time	org_key	gpu_request
                # 2024-03-01 20:00:00	A10&&cluster&&13	2.0
                # 2024-03-01 20:00:00	A10&&cluster&&14	1.0
                # 2024-03-01 20:01:00	A10&&cluster&&13	3.0
                # 2024-03-01 20:01:00	A10&&cluster&&15	2.0
            # 最后输出的 org_data：
                # time	A10&&cluster&&13	A10&&cluster&&14	A10&&cluster&&15
                # 2024-03-01 20:00:00	2.0	1.0	0.0
                # 2024-03-01 20:01:00	3.0	0.0	2.0

    def log_recorder(self, policy_name, log_range, spot_quota_record=None):
        vc_record_df = pd.concat(self.vc_record_df_list)  # 合并VC记录
        record_df = pd.concat(self.record_df_list)        # 合并全局记录
        # placement = self.policy.placement  # （注释掉的代码，可能用于后续扩展）
        cluster_name = self.policy.cluster_name  # 获取集群名称
        if not os.path.exists(os.path.join(self._log_dir, cluster_name)):  # 如果日志目录不存在
            os.mkdir(os.path.join(self._log_dir, cluster_name))  # 创建目录

        df = pd.DataFrame(self.policy.trace.job_list)  # 将作业轨迹转换为DataFrame

        if len(df) == 0:  # 如果没有作业
            print("No Job in cluster: ", cluster_name)  # 打印提示
            raise NotImplementedError  # 抛出异常（实际可改为跳过）

        df["jct"] = df["end_time"] - df["submit_time"]  # 计算每个作业的完成时间（JCT）

        df.to_csv(f"{self._log_dir}/{cluster_name}/{policy_name}_log.csv", index=False)  # 保存作业日志

        record_df["gpu_utilization"] = ((record_df["total_gpu_num"] - record_df["idle_gpu_num"]) /
                                        record_df["total_gpu_num"]).round(3)  # 计算全局GPU利用率并保留3位小数
        record_df.to_csv(f"{self._log_dir}/{cluster_name}/{policy_name}_seq.csv", index=False)  # 保存全局序列日志
        vc_record_df["gpu_utilization"] = ((vc_record_df["total_gpu_num"] - vc_record_df["idle_gpu_num"]) /
                                           vc_record_df["total_gpu_num"]).round(3)  # 计算各VC的GPU利用率
        vc_record_df.to_csv(f"{self._log_dir}/{cluster_name}/{policy_name}_vc_record.csv", index=False)  # 保存VC级别日志

        self.logger.info(f"{cluster_name}  | Log Time Start {log_range[0]} | Log Time End {log_range[1]}")  # 记录日志时间范围
        log_df = df[(df.submit_time >= log_range[0]) & (df.submit_time <= log_range[1])]  # 筛选指定时间范围内的作业
        log_seq = record_df[(record_df.time >= log_range[0]) & (record_df.time <= log_range[1])]  # 筛选对应时间范围的全局序列
        vc_seq = vc_record_df[(vc_record_df.time >= log_range[0]) & (vc_record_df.time <= log_range[1])]  # 筛选VC序列
        self.log_output(log_df, log_seq, vc_seq)  # 输出详细统计日志

        if spot_quota_record is not None and len(spot_quota_record) > 0:  # 如果提供了Spot额度记录
            spot_quota_df = pd.DataFrame(columns=self.spot_quota_columns, data=spot_quota_record)  # 构建Spot额度DataFrame
            spot_quota_df["spot_quota"] = spot_quota_df["predict_free"] + spot_quota_df["eta"]  # 计算总Spot额度（预测空闲 + 预估释放）

            spot_quota_df.to_csv(f"{self._log_dir}/{cluster_name}/{policy_name}_spot_quota.csv", index=False)  # 保存Spot额度日志

    def log_output(self, df, seq, vc_seq_record):
        cluster_name = self.policy.cluster_name  # 获取集群名
        for type in ["HP", "Spot"]:  # 分别统计高优和Spot作业
            tmp_df = df[df["type"] == type]  # 筛选对应类型的作业
            avg_jct = round(tmp_df["jct"].mean(), 2)  # 平均完成时间
            avg_que = round(tmp_df["queue"].mean(), 2)  # 平均排队时间
            avg_preemption_times = round(tmp_df["preempt_times"].mean(), 4)  # 平均抢占次数
            self.logger.info(f"{cluster_name} | {tmp_df.shape[0]} {type} jobs | Average JCT: {avg_jct} "
                             f"| Average Queue: {avg_que} | Average Preemption_rate: {avg_preemption_times}")

        # 全局整体统计
        avg_jct = round(df["jct"].mean(), 2)
        avg_que = round(df["queue"].mean(), 2)
        avg_preemption_times = round(df["preempt_times"].mean(), 4)
        avg_alloc = round(seq["gpu_utilization"].mean(), 4)  # 平均GPU分配率（利用率）
        avg_useful = ((sum(self.policy.guar_gpu_time.values()) + sum(self.policy.spot_gpu_time.values())) /
                      (self.policy.timespan * seq["total_gpu_num"].max()))  # 有用GPU时间占比（实际使用 / 最大可用资源）

        self.logger.info(f"{cluster_name} | Average JCT: {avg_jct} | Average Queue: {avg_que} | Average "
                         f"Preemption_rate: {avg_preemption_times} | Average GPU Allocation: {avg_alloc} "
                         f"| Average Useful GPU-Time Rate: {avg_useful}")

        # 按VC分别统计
        for vc_name in self.policy.cluster.vc_dict:
            for type in ["HP", "Spot"]:
                tmp_df = df[(df["vc_name"] == vc_name) & (df["type"] == type)]
                avg_jct = round(tmp_df["jct"].mean(), 2)
                avg_que = round(tmp_df["queue"].mean(), 2)
                avg_preemption_times = round(tmp_df["preempt_times"].mean(), 4)
                self.logger.info(f"VC: {vc_name} | {tmp_df.shape[0]} {type} jobs | Average JCT: {avg_jct} "
                                 f"| Average Queue: {avg_que} | Average Preemption_rate: {avg_preemption_times}")

            tmp_df = df[(df["vc_name"] == vc_name)]  # 该VC所有作业
            vc_seq = vc_seq_record[vc_seq_record["vc_name"] == vc_name]  # 该VC的序列记录
            avg_jct = round(tmp_df["jct"].mean(), 2)
            avg_que = round(tmp_df["queue"].mean(), 2)
            avg_preemption_times = round(tmp_df["preempt_times"].mean(), 4)
            avg_alloc = round(vc_seq["gpu_utilization"].mean(), 4)
            avg_useful = ((self.policy.guar_gpu_time[vc_name] + self.policy.spot_gpu_time[vc_name]) /
                          (self.policy.timespan * vc_seq["total_gpu_num"].max()))

            self.logger.info(f"VC: {vc_name} | Average JCT: {avg_jct} | Average Queue: {avg_que} | Average "
                             f"Preemption_rate: {avg_preemption_times} | Average GPU Allocation: {avg_alloc} "
                             f"| Average Useful GPU-Time Rate: {avg_useful}")

    def pend_job_num_small(self, vc):
        job_num = 0  # 初始化小作业计数
        for job in self.policy.guar_que_list[vc]:  # 遍历该VC高优队列中的作业
            if job.__getitem__("gpu_request") < 8:  # 如果作业GPU请求小于8（视为小作业）
                job_num += 1  # 计数加一
        return job_num  # 返回小作业数量
