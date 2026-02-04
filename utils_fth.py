import sys  # 导入系统模块，用于路径和标准输入输出操作
import os  # 导入操作系统接口模块，用于文件和目录操作
import logging  # 导入日志模块
import pandas as pd  # 导入Pandas用于数据处理
from job import Job, Trace  # 从job模块导入Job和Trace类
from policy import (  # 从policy模块导入各种调度策略类
    FifoWithSpot,
    SpotScheduler,
    Chronus,
    Lyra,
    FGD
)

sys.path.append("..")  # 将上级目录加入Python模块搜索路径，便于导入上级模块


def simulate_vc(trace, cluster, args, log_dir, policy):
    if not os.path.exists(f"{log_dir}/{cluster.cluster_name}"):  # 如果该集群的日志目录不存在
        os.makedirs(f"{log_dir}/{cluster.cluster_name}")  # 创建对应集群的日志目录
    logger = logger_init(file=f"{log_dir}/{cluster.cluster_name}/{policy}_out")  # 初始化日志记录器，日志文件名为策略名
    if policy == "fifo_spot":  # 如果策略是fifo_spot
        scheduler = FifoWithSpot(trace, cluster, args, log_dir, logger)  # 创建FifoWithSpot调度器实例
    elif policy == "spot_scheduler":  # 如果策略是spot_scheduler
        scheduler = SpotScheduler(trace, cluster, args, log_dir, logger)  # 创建SpotScheduler调度器实例
    elif policy == "chronus":  # 如果策略是chronus
        scheduler = Chronus(trace, cluster, args, log_dir, logger)  # 创建Chronus调度器实例
    elif policy == "lyra":  # 如果策略是lyra
        scheduler = Lyra(trace, cluster, args, log_dir, logger)  # 创建Lyra调度器实例
    elif policy == "FGD":  # 如果策略是FGD
        scheduler = FGD(trace, cluster, args, log_dir, logger)  # 创建FGD调度器实例
    scheduler.simulate()  # 执行调度模拟
    logger.info(f"Finish {cluster.cluster_name} by {policy} Policy")  # 记录模拟完成日志
    return True  # 返回True表示成功


def get_available_schedulers():
    return ["fifo_spot", "spot_scheduler"]  # 返回当前可用的调度策略列表（仅两个）


def get_sweep_schedulers():
    return ["fifo_spot", "spot_scheduler"]  # 返回用于sweep模式的调度策略列表（与可用策略相同）


# 任务trace数据
# 函数概述
    # 该函数的作用是从CSV文件中读取作业信息，进行预处理和筛选，返回一个处理后的DataFrame供模拟器使用。

# 参数解析
    # dir: 包含作业信息CSV文件的目录路径
    # date_range: 模拟的时间范围元组，例如("2024-03-01 00:00:00", "2024-08-31 23:59:59")
    # log_range: 日志记录的时间范围元组，例如("2024-08-01 00:00:00", "2024-08-31 23:59:59")
    
    # 数据结构详解
    # 输入数据结构（job_info_df.csv）
    # 原始CSV文件包含以下字段：
        # job_name: 作业名称/ID
        # organization: 组织标识符
        # gpu_model: GPU型号（如A10）
        # cpu_request: 请求的CPU数量
        # gpu_request: 请求的GPU数量
        # worker_num: 工作节点数量
        # submit_time: 作业提交时间（Unix时间戳）
        # duration: 作业持续时间（秒）
        # job_type: 作业类型（HP或SPOT）

    # 示例数据：
        # csv
        # job_name,organization,gpu_model,cpu_request,gpu_request,worker_num,submit_time,duration,job_type
        # 239251,13,A10,20.0,1.0,1,1716000340,2764.0,HP
        # 239261,13,A10,20.0,1.0,1,1716000340,2764.0,SPOT
        
    # 输出数据结构
        # 处理后的DataFrame除了包含输入的所有字段外，还增加了以下字段：

        # job_index: 作业索引
        # vc_name: 虚拟集群名称（与gpu_model相同）
        # type: 作业类型（重命名自job_type）
        # org_key: 组织键（gpu_model&&cluster&&organization）
        # remain: 剩余时间（初始等于duration）
        # start_time, end_time: 开始和结束时间（初始化为sys.maxsize）
        # ckpt_times, preempt_times, queue, jct: 初始化为0的计数器
        # guarantee_request: 保证请求标志（初始化为1）
        # status: 作业状态（初始化为None）
def trace_process(dir, date_range, log_range):
    df = pd.read_csv(  # 从job_info_df.csv读取作业信息
        dir + "/job_info_df.csv",
        parse_dates=["submit_time"],  # 将submit_time列解析为时间戳
        # 读取CSV文件，只选择指定的列，并尝试解析submit_time列为日期时间。
        usecols=["job_name", "organization", "gpu_model", "worker_num", "gpu_request",
                 "cpu_request", "submit_time", "duration", "job_type"],  # 仅读取指定列
    )
    # 将submit_time转换为浮点数类型。
    df["submit_time"] = df["submit_time"].astype(float)  # 将submit_time转换为浮点数（秒）
    # 筛选数据：保留所有HP类型的作业，或者提交时间在log_range范围内的作业。
    # 保留两类作业：1) job_type为"HP"的；2) 在log_range时间窗口内的作业。
    df = df[(df["job_type"] == "HP") | ((df["submit_time"] >= log_range[0]) & (df["submit_time"] <= log_range[1]))]

    # df = df[df["gpu_model"] == "A100-SXM4-80GB"]  # （注释掉）可选：只保留特定GPU型号的作业

    
    df["job_index"] = df.index  # 添加作业索引列
    df["vc_name"] = df["gpu_model"]  # 将vc_name设为gpu_model（虚拟集群名）
    df.rename(columns={"job_type": "type"}, inplace=True)  # 将"job_type"列重命名为"type"

    # 只考虑请求GPU的作业
    df = df[df["gpu_request"] > 0]  # 过滤掉未请求GPU的作业

    # 构建组织+集群+GPU型号的唯一键
    df["org_key"] = df["gpu_model"] + '&&cluster&&' + df["organization"].astype(str)
    df["remain"] = df["duration"]  # 初始化剩余运行时间
    # 初始化模拟相关列：start_time和end_time设为系统最大整数（表示未开始/未结束）
    df[["start_time", "end_time"]] = sys.maxsize
    # 初始化检查点次数、抢占次数、排队时间、作业完成时间（JCT）为0
    df[["ckpt_times", "preempt_times", "queue", "jct"]] = 0
    df["guarantee_request"] = 1  # 默认设置保障请求为1（开启）
    df["status"] = None  # 初始化作业状态为None

    # 截取模拟时间范围内的作业：计算date_range结束时间相对于起始的秒数
    end = (pd.Timestamp(date_range[1]) - pd.Timestamp(date_range[0])).total_seconds()
    # 保留submit_time在[0, end]范围内的作业
    df = df[(df["submit_time"] >= 0) & (df["submit_time"] <= end)]

    df.sort_values(by="submit_time", inplace=True)  # 按提交时间升序排序
    df.reset_index(inplace=True, drop=True)  # 重置索引，丢弃旧索引

    return df  # 返回处理后的DataFrame


def trace_parser(df):
    trace = Trace()  # 创建空的Trace对象
    
    # 遍历输入的DataFrame（df）中的每一行数据
    # 对于每一行数据（表示为pandas Series），创建一个Job对象
    # 将创建的Job对象添加到Trace对象中
    print(df) # fth debug
    for _, series in df.iterrows():  # 遍历每一行作业数据
        trace.append_job(Job(series))  # 将每行数据转换为Job对象并加入Trace
    trace.sort_jobs("submit_time")  # 按提交时间对Trace中的作业排序
    return trace  # 返回构建好的Trace对象


def logger_init(file):
    # 1 创建一个日志记录器对象
    logger = logging.getLogger()  # 获取根日志记录器
    # 3. 配置 两个日志处理器：
    #   ○ 文件处理器：将日志写入 指定的文件
    #   ○ 流处理器：将日志输出到控制台
    handler_file = logging.FileHandler(f"{file}.log", "w")  # 创建文件日志处理器（覆盖写入）
    handler_stream = logging.StreamHandler()  # 创建控制台日志处理器（输出到stdout）

    # 2 设置日志级别为 INFO
    logger.setLevel(logging.INFO)  # 设置日志器级别为INFO
    handler_file.setLevel(logging.INFO)  # 设置文件处理器级别
    handler_stream.setLevel(logging.INFO)  # 设置控制台处理器级别

    # 4 设置日志格式：包含时间戳、进程名 和日志消息
    # 定义日志格式：时间 | 进程名 | 消息
    formatter = logging.Formatter("%(asctime)s | %(processName)s | %(message)s", datefmt="%Y %b %d %H:%M:%S")
    handler_file.setFormatter(formatter)  # 为文件处理器设置格式
    handler_stream.setFormatter(formatter)  # 为控制台处理器设置格式

    logger.addHandler(handler_file)  # 添加文件处理器到日志器
    logger.addHandler(handler_stream)  # 添加控制台处理器到日志器

    return logger  # 返回配置好的日志器


def cluster_concatenate(policy, placer, log_dir, cluster):
    prefix = f"{policy}_{placer}"  # 构建策略+放置器前缀
    if not os.path.exists(log_dir + "/all"):  # 如果all汇总目录不存在
        os.mkdir(log_dir + "/all")  # 创建all目录

    """Log"""  # 合并日志文件
    cluster_log = pd.read_csv(f"{log_dir}/{cluster.cluster_name}/{prefix}_{cluster.cluster_name}_log.csv")  # 读取该集群的日志
    cluster_log.sort_values(by="submit_time", inplace=True)  # 按提交时间排序
    cluster_log.to_csv(f"{log_dir}/all/{prefix}_all_log.csv", index=False)  # 保存到all目录下的汇总日志

    """Seq"""  # 合并序列状态文件
    cluster_seq = pd.read_csv(f"{log_dir}/{cluster.cluster_name}/{prefix}_{cluster.cluster_name}_seq.csv")  # 读取该集群的序列状态

    cluster_seq.dropna(inplace=True)  # 删除包含NaN的行
    cluster_seq = cluster_seq.astype(int)  # 转换为整数类型
    # 计算GPU利用率：(总GPU数 - 空闲GPU数) / 总GPU数，并保留3位小数
    cluster_seq["gpu_utilization"] = (
            (cluster_seq["total_gpu_num"] - cluster_seq["idle_gpu_num"]) / cluster_seq["total_gpu_num"]
    ).round(3)
    cluster_seq.to_csv(f"{log_dir}/all/{prefix}_all_seq.csv", index=False)  # 保存到all目录下的汇总序列文件


def cluster_analysis(placer, log_dir, dir):
    """Generate Algorithm Comparsion CSV"""  # 生成算法对比CSV文件
    # ignore_warm_up = start_ts + 7*24*3600  # （注释掉）可选：忽略前7天的预热期

    vc_df = pd.read_csv(dir + "/raw_node_info_df.csv")  # 读取原始节点信息
    vcs = list(vc_df.vc_name.unique())  # 获取所有虚拟集群（VC）名称
    vcs.append("all")  # 添加"all"作为汇总项

    files = os.listdir(f"{log_dir}/all")  # 列出all目录下的所有文件
    prefix = set()  # 用于收集所有策略+放置器前缀
    for file in files:  # 遍历每个文件
        policy = file.split("_")[0]  # 从文件名提取策略名（第一个下划线前）
        placer = file.split("_")[1]  # 提取放置器名（第二个下划线前）
        prefix.add(f"{policy}_{placer}")  # 添加到前缀集合
    prefix_list = sorted(list(prefix))  # 转为排序后的列表

    jct_avg = pd.DataFrame()  # 初始化平均JCT（作业完成时间）DataFrame
    que_avg = pd.DataFrame()  # 初始化平均排队时间DataFrame
    for prefix in prefix_list:  # 遍历每个策略+放置器组合
        for vc in vcs:  # 遍历每个虚拟集群（含"all"）
            vc_log = pd.read_csv(f"{log_dir}/{vc}/{prefix}_{vc}_log.csv")  # 读取该VC的日志
            # vc_log = vc_log[vc_log['submit_time'] > ignore_warm_up]  # （注释掉）可选：过滤预热期
            jct_avg.at[vc, prefix] = vc_log["jct"].mean()  # 计算并存储平均JCT
            que_avg.at[vc, prefix] = vc_log["queue"].mean()  # 计算并存储平均排队时间

    jct_avg = jct_avg.astype(int)  # 将JCT平均值转为整数
    que_avg = que_avg.astype(int)  # 将排队时间平均值转为整数
    jct_avg.to_csv(f"{log_dir}/jct_avg_{placer}.csv")  # 保存JCT对比结果
    que_avg.to_csv(f"{log_dir}/que_avg_{placer}.csv")  # 保存排队时间对比结果
