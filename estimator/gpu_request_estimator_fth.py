import os  # 导入操作系统接口模块
import time  # 导入时间处理模块
import torch  # 导入PyTorch深度学习框架
import numpy as np  # 导入NumPy数值计算库
import pandas as pd  # 导入Pandas数据处理库
from torch import nn  # 导入PyTorch神经网络模块
import torch.optim as optim  # 导入PyTorch优化器模块
from torch.utils.data import DataLoader  # 导入PyTorch数据加载器

from estimator.utils.losses import likelihood_loss  # 导入自定义的似然损失函数
from estimator.utils.metrics import metric_with_recall  # 导入自定义的带召回率的评估指标
from estimator.utils.tools import adjust_learning_rate, EarlyStopping  # 导入学习率调整和早停工具
from estimator.model import OrgLinear  # 导入自定义模型OrgLinear
from estimator.data_loader import Dataset_GPU_Org  # 导入自定义GPU数据集类
from chinese_calendar import is_workday  # 导入判断是否为工作日的函数


# 这部分代码设置了数据加载的基本参数：

# timeenc: 时间编码方式，如果embed不是"timeF"则为0，否则为1
# shuffle_flag: 控制是否打乱数据顺序，测试时不打乱，训练时打乱
# drop_last: 是否丢弃最后一个不完整的批次
# batch_size: 每个批次的样本数
# freq: 时间频率参数

def data_provider(args, flag, data, timestamp):  # 定义数据提供函数
    
    # fth add
    # 根据代码上下文，embed 参数用于控制时间特征编码的方式，有以下选项：
    # timeF: 时间特征编码（默认）
    # fixed: 固定编码
    # learned: 学习编码
    # 这个参数在时间序列预测模型中很常见，用于指定如何处理时间相关的特征。
    # parser.add_argument('--embed', type=str, default='timeF', 
    #                     help='time features encoding, options:[timeF, fixed, learned]')
    # /disk2/futianhao/software2/Spot/simulator.py
    timeenc = 0 if args.embed != 'timeF' else 1  # 根据嵌入类型设置时间编码方式：0为无时间特征，1为频率编码

    shuffle_flag = False if (flag == 'test' or flag == 'TEST') else True  # 测试集不打乱，训练/验证集打乱
    drop_last = False  # 不丢弃最后不足一个batch的数据
    # parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')  # 批次大小
    batch_size = args.batch_size  # 获取批大小
    freq = args.freq  # 获取时间序列频率

    data_set = Dataset_GPU_Org(  # 创建自定义数据集实例
        args=args,  # 配置参数
        flag=flag,  # 数据集类型（train/val/test）
        data=data,  # 输入数据
        timestamp=timestamp,  # 时间戳
        size=[args.seq_len, args.label_len, args.pred_len],  # 输入、标签、预测长度
        timeenc=timeenc,  # 时间编码方式
        freq=freq,  # 时间频率
        scale=args.scaling  # 是否进行标准化
    )
    data_loader = DataLoader(  # 创建数据加载器
        data_set,  # 数据集对象
        batch_size=batch_size,  # 批大小
        shuffle=shuffle_flag,  # 是否打乱
        num_workers=args.num_workers,  # 加载数据的子进程数
        drop_last=drop_last)  # 是否丢弃最后不完整批次
    return data_set, data_loader  # 返回数据集和数据加载器


class GPURequestEstimator:  # 定义GPU请求预测器类
    def __init__(self, args):  # 初始化方法
        self.args = args  # 保存配置参数
        self.device = self._acquire_device()  # 获取计算设备（CPU/GPU）
        self.model = self._build_model().to(self.device)  # 构建模型并移至设备

        self.cov_dicts = []  # 初始化协变量字典列表
        self.class_data = np.array([])  # 初始化类别数据数组

    def _acquire_device(self):  # 获取计算设备的方法
        if self.args.use_gpu:  # 如果使用GPU
            os.environ["CUDA_VISIBLE_DEVICES"] = str(  # 设置可见GPU设备
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices  # 单卡或多卡设置
            device = torch.device('cuda:{}'.format(self.args.gpu))  # 指定GPU设备
            print('Use GPU: cuda:{}'.format(self.args.gpu))  # 打印使用的GPU
        else:  # 否则使用CPU
            device = torch.device('cpu')  # 设置为CPU设备
            print('Use CPU')  # 打印使用CPU
        return device  # 返回设备对象

    def _build_model(self):  # 构建模型的方法
        model = OrgLinear.Model(self.args).float()  # 实例化OrgLinear模型并转为float类型

        if self.args.use_multi_gpu and self.args.use_gpu:  # 如果使用多GPU且启用GPU
            model = nn.DataParallel(model, device_ids=self.args.device_ids)  # 使用DataParallel包装模型
        return model  # 返回模型

    # a1. 数据结构分析
        # 输入参数：
            # flag: 字符串类型，标识数据用途（"train"、"val" 或 "test"）
            # data: 实际的时间序列数据，通常是 pandas DataFrame 格式
            # timestamp: 当前时间戳，用于确定数据分割边界
        # 输出结果：
            # data_set: Dataset_GPU_Org 类的实例，封装了特定用途的数据集
            # data_loader: PyTorch DataLoader 实例，用于批量加载数据
            
    # a2. 语法解释
        # 这是 Python 中的一个类方法，使用了以下关键语法元素：
            # data_provider(...): 调用外部函数 获取数据集 和数据加载器
            # if flag == "train": 条件判断语句，仅在训练模式下 执行特定操作
            # data_set.class_data.T: 访问数据集属性 并进行矩阵转置
            # self.class_data 和 self.cov_dicts: 将数据集中某些属性 赋值给类实例变量
    def _get_data(self, flag, data, timestamp):  # 获取数据的方法
        # a3. 工作原理
            # b1 调用数据提供函数： 通过 data_provider 函数根据 flag 创建 相应的数据集和数据加载器。
        data_set, data_loader = data_provider(self.args, flag, data, timestamp)  # 调用data_provider获取数据集和加载器
        # b2 特殊处理训练数据：
            # 当是 训练数据时，保存 分类数据（转置后）和 协变量字典到 类实例变量中，供后续使用。
        # b3 返回数据组件： 返回创建的数据集 和 数据加载器 供训练/测试使用。
        if flag == "train":  # 如果是训练阶段
            self.class_data = data_set.class_data.T  # 保存转置后的类别数据
            self.cov_dicts = data_set.cov_dicts  # 保存协变量字典
        return data_set, data_loader  # 返回数据集和加载器

    def _select_optimizer(self):  # 选择优化器的方法
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)  # 使用Adam优化器
        return model_optim  # 返回优化器

    def _select_criterion(self):  # 选择损失函数的方法
        criterion = likelihood_loss()  # 使用自定义的似然损失函数
        return criterion  # 返回损失函数

    def vali(self, vali_data, vali_loader, criterion):  # 验证方法
        total_loss = []  # 初始化总损失列表
        self.model.eval()  # 设置模型为评估模式
        with torch.no_grad():  # 禁用梯度计算
            for i, (batch_x, batch_x_mark, idx, batch_y) in enumerate(vali_loader):  # 遍历验证数据
                batch_x = batch_x.float().to(self.device)  # 输入序列转为float并移至设备
                batch_x_mark = batch_x_mark.float().to(self.device)  # 时间特征转为float并移至设备
                idx = idx.to(torch.long).to(self.device)  # 索引转为long并移至设备
                batch_y = batch_y.float().to(self.device)  # 标签转为float并移至设备

                # encoder - decoder  # 模型前向传播
                output_mu, output_sigma, _ = self.model(batch_x, batch_x_mark, idx)  # 获取均值、标准差和额外输出

                output_mu = output_mu[:, -self.args.pred_len:, :]  # 取预测部分的均值
                output_sigma = output_sigma[:, -self.args.pred_len:, :]  # 取预测部分的标准差
                batch_y = batch_y[:, -self.args.pred_len:, :]  # 取预测部分的标签

                output_mu = output_mu.detach().cpu()  # 从计算图分离并移至CPU
                output_sigma = output_sigma.detach().cpu()  # 从计算图分离并移至CPU
                batch_y = batch_y.detach().cpu()  # 从计算图分离并移至CPU

                if vali_data.scale and self.args.inverse:  # 如果数据被缩放且需要逆变换
                    shape = batch_y.shape  # 获取标签形状
                    output_mu = vali_data.inverse_transform(output_mu.reshape(shape[0] * shape[1], -1)).reshape(  # 对均值进行逆变换
                        shape)
                    batch_y = vali_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)  # 对标签进行逆变换

                loss = criterion(output_mu, output_sigma, batch_y)  # 计算损失

                total_loss.append(loss)  # 累积损失
        total_loss = np.average(total_loss)  # 计算平均损失
        self.model.train()  # 恢复训练模式
        return total_loss  # 返回验证损失

    # 方法概述
        # train 方法是 GPURequestEstimator 类的核心训练方法，负责使用提供的数据训练模型，
        # 并在训练过程中 使用验证集 进行模型评估和早停策略。
    # 数据结构分析
        # 输入参数
            # data: 时间序列数据，通常是 pandas DataFrame 格式，包含 多个时间序列（如各种 GPU 类型的需求数据）
            # now_timestamp: 当前时间戳，用于 数据划分和模型保存
        # 关键内部变量
            # train_data, train_loader: 训练数据集和数据加载器
            # vali_data, vali_loader: 验证数据集和数据加载器
            # model_optim: 优化器（Adam）
            # criterion: 损失函数（似然损失）
            # early_stopping: 早停机制对象
        # 批次数据结构
            # 在训练循环中，每个批次包含以下元素：
                # batch_x: 输入序列数据，形状为 [batch_size, seq_len*60, num_features]
                # batch_x_mark: 时间特征标记，形状为 [batch_size, seq_len, num_covariates]
                # idx: 分类索引，形状为 [batch_size, num_class, num_features]
                # batch_y: 目标序列数据，形状为 [batch_size, (label_len+pred_len)*60, num_features]
                
    # 实例说明
        # 假设我们有以下设置：
            # seq_len = 672（小时）
            # label_len = 96（小时）
            # pred_len = 4（小时）
            # batch_size = 32
        # 这意味着：
            # 模型每次接收 672 小时的历史数据作为输入
            # 模型需要预测接下来 4 小时的 GPU 需求
            # 每个批次包含 32 个这样的样本
        # 在训练过程中：
            # 对于每个样本，输入是形状为 [672*60, N] 的数据（N 为特征数）
            # 经过处理后，模型输出形状为 [4, N] 的预测结果
            # 与目标值（未来 4 小时的实际数据）比较计算损失
            
    def train(self, data, now_timestamp):  # 训练方法
        # a1. 数据准备阶段
            # 此步骤 创建训练 和验证数据集 及其对应的加载器。
            # 根据之前的分析，比如：
                # 训练数据从 2024-03-01 20:00:00 到 2024-06-05 23:59:00，
                # 验证数据从 2024-07-03 23:00:00 到 2024-07-31 23:59:00。
        train_data, train_loader = self._get_data(flag='train', data=data, timestamp=now_timestamp)  # 获取训练数据
        vali_data, vali_loader = self._get_data(flag='val', data=data, timestamp=now_timestamp)  # 获取验证数据

        path = os.path.join(self.args.checkpoints, str(now_timestamp))  # 设置模型保存路径
        if not os.path.exists(path):  # 如果路径不存在
            os.makedirs(path)  # 创建目录

        time_now = time.time()  # 记录当前时间

        train_steps = len(train_loader)  # 获取训练步数
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)  # 初始化早停机制

        # a2. 模型和优化器初始化
            # 选择 Adam 优化器和似然损失函数。
        model_optim = self._select_optimizer()  # 选择优化器
        criterion = self._select_criterion()  # 选择损失函数

        # a3. 训练循环
            # Epoch 循环
            # 每个 epoch 代表对整个训练数据集的一次完整遍历。

            # Batch 循环
            # 在每个 epoch 内部，数据被分成小批次进行训练：

            
            # 训练循环，遍历指定数量的训练周期。
            # parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
        for epoch in range(self.args.train_epochs):  # 遍历每个训练轮次
            iter_count = 0  # 初始化迭代计数器
            train_loss = []  # 初始化训练损失列表

            self.model.train()  # 设置模型为训练模式
            epoch_time = time.time()  # 记录轮次开始时间
            # 数据加载循环，逐batch批次获取训练数据。
            for i, (batch_x, batch_x_mark, idx, batch_y) in enumerate(train_loader):  # 遍历训练数据
                iter_count += 1  # 迭代计数加1
                model_optim.zero_grad()  # 清空梯度
                # b1 数据预处理：
                batch_x = batch_x.float().to(self.device)  # 输入序列转为float并移至设备
                batch_x_mark = batch_x_mark.float().to(self.device)  # 时间特征转为float并移至设备
                idx = idx.to(torch.long).to(self.device)  # 索引转为long并移至设备
                batch_y = batch_y.float().to(self.device)  # 标签转为float并移至设备

                # b2 前向传播：
                    # encoder - decoder  # 模型前向传播
                    # 模型前向传播，获得预测均值、标准差以及模型内部损失。
                output_mu, output_sigma, loss = self.model(batch_x, batch_x_mark, idx)  # 获取均值、标准差和模型内部损失

                output_mu = output_mu[:, -self.args.pred_len:, :]  # 取预测部分的均值
                output_sigma = output_sigma[:, -self.args.pred_len:, :]  # 取预测部分的标准差
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)  # 取预测部分的标签并确保在设备上

                # b3 计算loss：
                    # 模型前向传播，获得预测均值、标准差以及模型内部损失。
                loss += criterion(output_mu, output_sigma, batch_y)  # 累加外部损失函数计算的损失
                train_loss.append(loss.item())  # 保存当前损失值

                if (i + 1) % 100 == 0:  # 每100次迭代打印一次信息
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))  # 打印迭代和损失
                    speed = (time.time() - time_now) / iter_count  # 计算每次迭代平均耗时
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)  # 估算剩余时间
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))  # 打印速度和剩余时间
                    iter_count = 0  # 重置迭代计数
                    time_now = time.time()  # 更新当前时间

                # b4 反向传播和优化：
                loss.backward()  # 反向传播
                model_optim.step()  # 更新参数

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))  # 打印本轮耗时
            train_loss = np.average(train_loss)  # 计算平均训练损失
            
            # a4. 验证和早停
                # 如果 验证loss 连续若干周期没有改善，就提前停止训练。
                # 每个 epoch 结束后，在验证集上评估模型性能：
            vali_loss = self.vali(vali_data, vali_loader, criterion)  # 计算验证损失

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(  # 打印训练和验证损失
                epoch + 1, train_steps, train_loss, vali_loss))
            early_stopping(vali_loss, self.model, path)  # 执行早停判断
            if early_stopping.early_stop:  # 如果触发早停
                print("Early stopping")  # 打印早停信息
                break  # 跳出训练循环
            
            # a5. 学习率调整
                # 随着训练的进行 逐步降低学习率。
            adjust_learning_rate(model_optim, epoch + 1, self.args)  # 调整学习率

        best_model_path = path + '/' + 'checkpoint.pth'  # 最佳模型路径
        self.model.load_state_dict(torch.load(best_model_path))  # 加载最佳模型参数

        return self.model  # 返回训练好的模型

    def test(self, data, now_timestamp):  # 测试方法
        self.model.eval()  # 设置模型为评估模式
        with torch.no_grad():  # 禁用梯度计算
            batch_x, batch_x_mark, idx = self.get_test_data(data, now_timestamp)  # 获取测试数据
            batch_x = batch_x.float().to(self.device)  # 输入序列转为float并移至设备
            batch_x_mark = batch_x_mark.float().to(self.device)  # 时间特征转为float并移至设备
            idx = idx.to(torch.long).to(self.device)  # 索引转为long并移至设备

            # encoder - decoder  # 模型前向传播
            output_mu, output_sigma, _ = self.model(batch_x, batch_x_mark, idx)  # 获取均值和标准差

            output_mu = output_mu[:, -self.args.pred_len:, :]  # 取预测部分的均值
            output_sigma = output_sigma[:, -self.args.pred_len:, :]  # 取预测部分的标准差
            output_mu = output_mu.detach().cpu().numpy()  # 转为NumPy数组
            output_sigma = output_sigma.detach().cpu().numpy()  # 转为NumPy数组
            # if test_data.scale and self.args.inverse:  # （注释掉的逆变换代码）
            #     shape = batch_y.shape
            #     output_mu = test_data.inverse_transform(output_mu.reshape(shape[0] * shape[1], -1)).reshape(shape)
            #     batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

            pred_mu = output_mu[:, :, :]  # 预测均值
            pred_sigma = output_sigma[:, :, :]  # 预测标准差

        # print(pred_mu, pred_sigma)  # （注释掉的打印语句）

        return pred_mu, pred_sigma  # 返回预测结果

    # 1. 输入参数
        # self: 类实例本身，包含配置参数args和预加载的类别数据class_data
        # data: 一个pandas DataFrame对象，包含要预测的时间序列数据
        # timestamp: 一个时间戳对象，表示当前预测的时间点
    def get_test_data(self, data, timestamp):  # 获取测试数据的方法
        # 2. 数据处理流程
            # 步骤1: 获取输入序列 seq_x
                    # parser.add_argument('--seq_len', type=int, default=672, help='input sequence length') 
                # seq_x = data.values[-self.args.seq_len*60:]
                # 从输入数据中提取最后self.args.seq_len*60个数据点
                # 这里的60是时间单位的转换因子，可能表示将小时转换为分钟（假设数据是按分钟采样的）
            # 例如：如果seq_len=24，则提取最近24*60=1440分钟的数据
        seq_x = data.values[-self.args.seq_len*60:]  # 取最近seq_len*60分钟的数据
        # 步骤2: 数据聚合与降采样
            # seq_x = np.max(seq_x.reshape(int(seq_x.shape[0] / 60), 60, seq_x.shape[1]), axis=1)
            # reshape操作：将数据重塑为三维数组 [组数, 每组分钟数(60), 特征数]
            # max操作：在时间维度（axis=1）上取最大值，实现从分钟级数据到小时级数据的降采样
            # 例如：1440分钟数据 → 24小时数据，每小时取该小时内的最大值
        seq_x = np.max(seq_x.reshape(int(seq_x.shape[0] / 60), 60, seq_x.shape[1]), axis=1)  # 每60分钟取最大值聚合为1个点

        seq_x_mark = self.get_covariates(timestamp)  # 获取协变量
        seq_x_mark = np.expand_dims(seq_x_mark, 1).repeat(seq_x.shape[1], axis=1).T  # 扩展协变量维度以匹配特征数

        return (torch.from_numpy(seq_x).unsqueeze(0), torch.from_numpy(seq_x_mark).unsqueeze(0),  # 转为Tensor并增加batch维度
                torch.from_numpy(self.class_data).unsqueeze(0))

    def get_covariates(self, time):  # 获取协变量的方法
        covariates = np.zeros(self.args.num_covariates)  # 初始化协变量数组
        covariates[0] = is_workday(time)  # 第0维：是否工作日（1/0）
        covariates[1] = time.weekday()  # 第1维：星期几（0-6）
        covariates[2] = time.hour  # 第2维：小时（0-23）
        return covariates  # 返回协变量
