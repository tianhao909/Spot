import time  # 导入时间模块，用于记录程序运行时间
import os  # 导入操作系统接口模块，用于文件和目录操作
import argparse  # 导入命令行参数解析模块
import torch  # 导入PyTorch深度学习框架

import pandas as pd  # 导入pandas库，用于数据处理和分析
import utils  # 导入自定义的工具模块
import cluster  # 导入自定义的集群模拟模块


def main(args):  # 主函数，接收命令行参数作为输入
    code_start = time.perf_counter()  # 记录程序开始执行的时间（高精度）

    """Logger Setting"""  # 日志器设置
    log_dir = f"{args.log_dir}/{args.experiment_name}"  # 构造日志存储路径
    if not os.path.exists(log_dir):  # 如果日志目录不存在
        os.makedirs(log_dir + "/logfile")  # 创建日志目录及其子目录"/logfile"
    logger = utils.logger_init(file=f"{log_dir}/logfile/main")  # 初始化日志器，指定日志文件路径

    """Infrastructure & Trace Initialization"""  # 基础设施与轨迹数据初始化
    cluster_trace = args.trace_dir + "/node_info_df.csv"  # 拼接节点信息文件路径

    CLUSTER = cluster.Cluster(cluster_trace)  # 初始化集群对象，传入节点信息CSV路径

    trace_range = ("2024-03-01 00:00:00", "2024-08-31 23:59:59")  # 定义整个跟踪数据的时间范围
    log_range = ("2024-08-01 00:00:00", "2024-08-31 23:59:59")  # 定义实际模拟的日志时间范围

    # 将log_range转换为相对于trace_range起始时间的秒数
    log_range = ((pd.Timestamp(log_range[0]) - pd.Timestamp(trace_range[0])).total_seconds(),
                 (pd.Timestamp(log_range[1]) - pd.Timestamp(trace_range[0])).total_seconds())
    
    # fth 修改log_range的开头和结尾（当前被注释掉）
    # log_range = (0,
    #              (pd.Timestamp(log_range[1]) - pd.Timestamp(trace_range[0])).total_seconds())
    

    trace_df = utils.trace_process(args.trace_dir, trace_range, log_range)  # 处理轨迹数据，筛选指定时间范围内的任务

    logger.info(f"Total Job Number in Cluster Training: {len(trace_df)}")  # 记录训练期间集群中的总任务数量

    trace = utils.trace_parser(trace_df)  # 解析处理后的轨迹数据为任务列表
    for job in trace.job_list:  # 遍历每个任务
        # print(f"fth debug job['type]={job['type']}")  # 调试打印：输出任务类型（已注释）
        if job['type'] == 'SPOT':  # 如果任务类型是'SPOT'
            job['type'] = 'Spot'  # 统一改为首字母大写的'Spot'
        print(f"fth debug job['type]={job['type']}")  # 调试打印：输出修改后的任务类型

    args.trace_range = trace_range  # 将完整轨迹时间范围保存到参数中
    args.log_range = log_range  # 将模拟日志时间范围保存到参数中

    """
    Sweep ON: Run All Scheduler Policies in One Experiment
    Sweep OFF: Run Dedicated Scheduler Policy (Default)
    """
    if args.sweep:  # 如果启用了sweep模式（遍历所有调度策略）
        for policy in utils.get_sweep_schedulers():  # 获取所有可测试的调度器策略
            utils.simulate_vc(trace, CLUSTER, args, log_dir, policy)  # 对每种策略运行一次模拟
    else:  # 否则只运行指定的一种调度策略
        utils.simulate_vc(trace, CLUSTER, args, log_dir, args.scheduler)  # 运行默认或指定的调度器模拟

    logger.info(f"Execution Time: {round(time.perf_counter() - code_start, 2)}s")  # 记录并输出程序总执行时间


if __name__ == "__main__":  # 当脚本作为主程序运行时
    parser = argparse.ArgumentParser(description="Simulator")  # 创建参数解析器，描述为"Simulator"
    parser.add_argument("-e", "--experiment-name", default="experiment", type=str, help="实验名称")  # 实验名称参数
    parser.add_argument("-t", "--trace-dir", default="./data/experiment", type=str, help="轨迹文件目录")  # 轨迹数据目录
    parser.add_argument("-l", "--log-dir", default="./log", type=str, help="日志目录")  # 日志输出目录

    parser.add_argument(
        "-s", "--scheduler", default="spot_scheduler", choices=utils.get_available_schedulers(), type=str, help="调度算法"
    )  # 调度器选择，从可用列表中选取

    parser.add_argument("--colocate", default=1, type=int, help="是否启用GPU共享（1表示启用）")  # 是否允许任务共用GPU资源
    parser.add_argument("--sweep", action="store_true", default=False, help="是否一次性运行所有调度策略")  # sweep模式开关

    # spot guarantee request  # Spot任务保障请求相关参数
    parser.add_argument('--guarantee_hour', type=int, default=[1], help='Spot保障小时数列表')  # 保障时长（单位：小时）
    parser.add_argument('--guarantee_rate', type=float, default=0.9, help='Spot保障率目标')  # 期望的Spot任务成功率
    parser.add_argument('--ckpt_interval', type=int, default=3600, help='Spot检查点间隔(秒)')  # 检查点保存间隔时间

    # data loader  # 数据加载器相关参数
    parser.add_argument('--freq', type=str, default='h',
                        help='时间特征编码频率，选项：[s:每秒, t:每分钟, h:每小时, d:每天, b:工作日, w:每周, m:每月]，也可使用更细粒度如15min或3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='模型检查点存储位置')

    # fth add  # 新增参数：时间特征嵌入方式
    # 根据代码上下文，embed 参数用于控制时间特征编码的方式，有以下选项：
    # timeF: 时间特征编码（默认）
    # fixed: 固定编码
    # learned: 学习编码
    # 这个参数在时间序列预测模型中很常见，用于指定如何处理时间相关的特征。
    parser.add_argument('--embed', type=str, default='timeF', 
                        help='时间特征编码方式，选项：[timeF, fixed, learned]')

    # forecasting task  # 预测任务相关参数
    parser.add_argument('--seq_len', type=int, default=672, help='输入序列长度')  # 输入的历史时间步长度（例如672小时 ≈ 28天）
    parser.add_argument('--label_len', type=int, default=24, help='起始标记长度')  # 解码器输入的起始部分长度
    parser.add_argument('--pred_len', type=int, default=4, help='预测序列长度')  # 模型要预测的未来时间步长度
    parser.add_argument('--inverse', action='store_true', help='是否对输出数据进行逆变换', default=True)  # 是否还原标准化后的预测结果
    parser.add_argument('--scaling', default=False, action="store_true", help="是否对数据进行缩放（归一化）")  # 是否进行数据标准化

    # model define  # 模型结构相关参数
    parser.add_argument('--enc_in', type=int, default=7, help='编码器输入维度')  # 编码器输入特征数量
    parser.add_argument('--moving_avg', type=int, default=25, help='移动平均窗口大小')  # 用于平稳化时间序列的滑动窗口大小
    parser.add_argument('--num_covariates', type=int, default=3, help='时间协变量数量')  # 额外的时间相关特征数量
    parser.add_argument('--num_class', type=int, default=3, help='输入组织类别的数量')  # 分类类别数（如不同用户组）
    parser.add_argument('--class_input_dim', type=int, default=[6, 1, 84], help='各类别输入维度列表')  # 每个类别的嵌入输入维度
    parser.add_argument('--class_output_dim', type=int, default=8, help='每个类别的输出维度')  # 每个类别嵌入后的输出维度
    parser.add_argument('--attn_hidden_dim', type=int, default=16, help='注意力机制中的隐藏层维度')  # 注意力网络内部隐藏层大小

    # optimization  # 优化器相关参数
    parser.add_argument('--num_workers', type=int, default=10, help='数据加载器使用的线程数')  # DataLoader多进程数量
    parser.add_argument('--train_epochs', type=int, default=10, help='训练轮数')  # 总共训练多少个epoch
    parser.add_argument('--batch_size', type=int, default=32, help='训练批次大小')  # 每次训练输入的样本数
    parser.add_argument('--patience', type=int, default=3, help='早停耐心值')  # 验证损失不再下降时等待的epoch数
    parser.add_argument('--learning_rate', type=float, default=0.00004, help='优化器学习率')  # Adam等优化器的学习率
    parser.add_argument('--des', type=str, default='test', help='实验描述')  # 实验说明，便于区分不同实验
    parser.add_argument('--loss', type=str, default='MSE', help='损失函数类型')  # 使用的损失函数，如MSE、MAE等
    parser.add_argument('--lradj', type=str, default='type1', help='调整学习率的方式')  # 学习率衰减策略

    # GPU  # GPU相关配置
    parser.add_argument('--use_gpu', type=bool, default=True, help='是否使用GPU')  # 是否启用GPU加速
    parser.add_argument('--gpu', type=int, default=0, help='使用的GPU设备编号')  # 指定使用的单个GPU ID
    parser.add_argument('--use_multi_gpu', action='store_true', help='是否使用多个GPU', default=False)  # 是否启用多GPU训练
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='多个GPU的设备ID')  # 多GPU时指定使用哪些设备

    args = parser.parse_args()  # 解析命令行参数
    args.use_gpu = True if torch.cuda.is_available() else False  # 自动检测是否有可用的CUDA设备来决定是否使用GPU

    if args.use_gpu and args.use_multi_gpu:  # 如果使用GPU且启用了多GPU模式
        args.devices = args.devices.replace(' ', '')  # 去除设备字符串中的空格
        device_ids = args.devices.split(',')  # 按逗号分割得到设备ID列表
        args.device_ids = [int(id_) for id_ in device_ids]  # 转换为整数列表
        args.gpu = args.device_ids[0]  # 设置主GPU为第一个设备

    main(args)  # 调用主函数开始执行模拟
