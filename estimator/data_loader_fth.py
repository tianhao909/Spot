import os  # 导入操作系统模块
import numpy as np  # 导入NumPy用于数值计算
import pandas as pd  # 导入Pandas用于数据处理
from sklearn.preprocessing import StandardScaler  # 导入标准化工具
from scipy import stats  # 导入SciPy统计模块
import matplotlib  # 导入Matplotlib绘图库
from torch.utils.data import DataLoader, Dataset, Sampler  # 导入PyTorch数据加载相关类
from chinese_calendar import is_workday  # 导入中国日历判断工作日的函数

matplotlib.use('Agg')  # 设置Matplotlib后端为Agg（非交互式，适用于无图形界面环境）


# 数据结构详解
    # 输入参数
    # 参数	类型	说明
    # args	argparse.Namespace	命令行参数对象，包含各种配置参数
    # data	pandas.DataFrame	原始时间序列数据
    # timestamp	pandas.Timestamp	当前时间戳，用于划分训练/验证/测试集
    # flag	str	数据集类型 ('train', 'val', 'test')
    # size	list	序列长度参数 [seq_len, label_len, pred_len]
    # scale	bool	是否对数据进行标准化
    # timeenc	int	时间编码方式
    # freq	str	时间频率
# 实例属性
    # 属性	类型	说明
    # seq_len	int	输入序列长度（小时）
    # label_len	int	标签序列长度（小时）
    # pred_len	int	预测序列长度（小时）
    # set_type	int	数据集类型 (0: train, 1: val, 2: test)
    # scaler	StandardScaler	数据标准化器
    # cov_dicts	list	时间协变量字典列表
    # vc_key_dicts	dict	虚拟集群键值映射字典
    # inverse_vc_key_dicts	dict	反向虚拟集群键值映射字典
    # data_stamp	pandas.DatetimeIndex	时间戳索引
    # class_data	numpy.ndarray	类别数据

class Dataset_GPU_Org(Dataset):  # 定义自定义数据集类，继承自PyTorch的Dataset
    def __init__(self, args, data=None, timestamp=None, flag='train',
                 size=None, scale=False, timeenc=0, freq='h'):
        self.args = args  # 保存传入的参数配置
        self.val_days = 7  # 验证集天数设为7天
        self.stride_size = 5  # 滑动窗口步长设为5（单位：分钟？）
        # info
        # 1. 参数默认值处理
        if size == None:  # 如果未指定序列长度等参数
            self.seq_len = 24 * 4 * 4  # 输入序列长度：4天（每小时4个点，共96点） # 384小时 (16天)； 模型输入的历史数据长度
            self.label_len = 24 * 4  # 标签序列长度：1天（24小时 * 4 = 96点）# 96小时 (4天)；用于帮助预测的已知标签长度
            self.pred_len = 24 * 4  # 预测序列长度：1天（96点） # 96小时 (4天)； 模型需要预测的未来数据长度
        else:  # 如果指定了size参数
            self.seq_len = size[0]  # 输入序列长度
            self.label_len = size[1]  # 标签序列长度
            self.pred_len = size[2]  # 预测序列长度
        # init
        # 2. 类型映射
        assert flag in ['train', 'test', 'val']  # 确保flag只能是'train'、'val'或'test'
        type_map = {'train': 0, 'val': 1, 'test': 2}  # 将字符串flag映射为数字
        self.set_type = type_map[flag]  # 当前数据集类型（0:训练, 1:验证, 2:测试）

        self.scale = scale  # 是否对数据进行标准化
        self.timeenc = timeenc  # 时间编码方式（此处未使用）
        self.freq = freq  # 时间频率（此处未使用）

        self.cov_dicts = []  # 用于存储协变量的标准化字典（但实际未使用）
        self.vc_key_dicts = {}  # 用于将分类特征字符串映射为整数ID
        self.inverse_vc_key_dicts = {}  # 用于将整数ID映射回原始字符串
        self.scaler = StandardScaler()  # 初始化标准化器
        self.timestamp = timestamp  # 预测截止时间戳
        # 3. 数据读取
        self.__read_data__(data)  # 读取并预处理数据
        
    # 输入参数
        # df_raw: 原始的 pandas DataFrame，包含时间序列数据
    # 实例属性
        # 属性	类型	说明
        # data_stamp	pandas.DatetimeIndex	当前数据集的时间戳索引
        # class_data	numpy.ndarray	组织类别编码数据
        # data_x	numpy.ndarray	输入数据（特征）
        # data_y	numpy.ndarray	输出数据（标签）
    # 时间边界变量
        # 变量	类型	说明
        # border1s	list	起始时间边界列表
        # border2s	list	结束时间边界列表
        # border1	pandas.Timestamp	当前数据集起始时间
        # border2	pandas.Timestamp	当前数据集结束时间
    def __read_data__(self, df_raw):  # 读取原始数据并进行划分
        # 1. 索引转换； 将原始数据的索引转换为 DatetimeIndex 类型。
        df_raw.index = pd.DatetimeIndex(df_raw.index)  # 将DataFrame索引设为DatetimeIndex

        # 2. 时间计算； 使用 pandas 的时间差计算功能 确定数据边界。
        # a1. 边界时间计算
        train_start_timestamp = pd.Timestamp("2024-03-01 20:00:00")  # 训练集开始时间
        # 验证集起始时间
            # = 2024-05-25 20:00:00 - (7天 + 16天)
            # = 2024-05-25 20:00:00 - 23天
            # = 2024-05-02 20:00:00
        val_start_time = self.timestamp - pd.Timedelta(days=self.val_days, hours=self.seq_len)  # 验证集开始时间（注意：hours=self.seq_len不合理，应为hours=0或移除）
        # 验证集结束时间
            # = 2024-05-25 20:00:00 - 1分钟
            # = 2024-05-25 19:59:00
        val_end_time = self.timestamp - pd.Timedelta(minutes=1)  # 验证集结束时间（预测时间点前1分钟）
        # 训练集结束时间
            # = 2024-05-25 19:59:00 - 7天
            # = 2024-05-18 19:59:00
        train_end_time = val_end_time - pd.Timedelta(days=self.val_days)  # 训练集结束时间（验证集开始前7天）
        # a2. 边界数组设置
            # border1s = [
            #     pd.Timestamp("2024-03-01 20:00:00"),  # 训练集起始时间
            #     pd.Timestamp("2024-05-02 20:00:00")   # 验证集起始时间
            # ]

            # border2s = [
            #     pd.Timestamp("2024-05-18 19:59:00"),  # 训练集结束时间
            #     pd.Timestamp("2024-05-25 19:59:00")   # 验证集结束时间
            # ]

        border1s = [train_start_timestamp, val_start_time]  # 各数据集的起始边界（训练、验证）
        border2s = [train_end_time, val_end_time]  # 各数据集的结束边界（训练、验证）
        
            # type_map = {'train': 0, 'val': 1, 'test': 2}  # 将字符串flag映射为数字
            # self.set_type = type_map[flag]  # 当前数据集类型（0:训练, 1:验证, 2:测试）
        
        border1 = border1s[self.set_type]  # 当前数据集的起始时间
        border2 = border2s[self.set_type]  # 当前数据集的结束时间

        # b1. 变量赋值语法
            # 这是简单的变量赋值语法，使用了pandas DataFrame的copy()方法创建原始数据的一个副本。
            
            # 原始数据 df_raw
            #                     org1&&teamA  org2&&teamB  org3&&teamC
            # 2024-01-01 00:00:00          10           20           15
            # 2024-01-01 01:00:00          12           18           17
            # 2024-01-01 02:00:00          15           22           14

            # 执行 df_data = df_raw.copy() 后
            # df_data 内容与 df_raw 相同，但是独立的副本
            
        df_data = df_raw.copy()  # 复制原始数据

        # b2. 数据切片和索引语法
            # 这里使用了pandas的切片语法：
            # df_raw[border1:border2]：使用时间戳作为索引进行数据切片
            # .index：获取切片后的DataFrame的索引（时间戳）
            
            # 假设 border1 = '2024-01-01 01:00:00', border2 = '2024-01-01 03:00:00'
            # df_raw[border1:border2] 结果：
            #                     org1&&teamA  org2&&teamB  org3&&teamC
            # 2024-01-01 01:00:00          12           18           17
            # 2024-01-01 02:00:00          15           22           14
            
            # .index 获取到的就是时间戳索引：
            # DatetimeIndex(['2024-01-01 01:00:00', '2024-01-01 02:00:00'])
        self.data_stamp = df_raw[border1:border2].index  # 保存当前数据集的时间戳索引
        
        # fit_class 方法的作用是对 DataFrame 的列名进行解析和编码，将列名中包含的类别信息提取出来 并转换为 数字编码。
            # c1. self.class_data
            # 类型: numpy.ndarray
            # 形状: (num_features, num_classes)
            # 含义: 每一行对应一个特征（列），每一列对应一个类别维度的编码
            
            # === d1. 列名处理 ===
            # 输入列名: ['eng&&backend', 'eng&&frontend', 'sales&&marketing', 'sales&&support']
            # 类别编码结果:
            # [[0 0]
            #  [0 1]
            #  [1 2]
            #  [1 3]]
            # 形状: (4, 2)
        self.class_data = self.fit_class(df_raw.columns)  # 对列名进行分类编码

        # 4. 数据标准化； 使用训练数据拟合标准化器，然后对当前数据集进行标准化。
        # b4. 条件语句和数据标准化语法
            # 语法说明：
            # if/else：条件判断语句
            # object.method()：对象方法调用
            # .values：获取DataFrame的数值部分（NumPy数组）
            
            # 假设 self.scale = True
            # train_data (用于拟合标准化器):
            #                     org1&&teamA  org2&&teamB  org3&&teamC
            # 2024-01-01 00:00:00          10           20           15
            # 2024-01-01 01:00:00          12           18           17

            # train_data.values:
            # array([[10, 20, 15],
            #        [12, 18, 17]])

            # 标准化后的 data:
            # array([[-1.0,  1.0, -0.2],
            #        [ 1.0, -1.0,  0.2]])  # 假设标准化结果        
        if self.scale:  # 如果需要标准化
            train_data = df_data[border1s[0]:border2s[0]]  # 获取训练集数据用于拟合标准��器
            self.scaler.fit(train_data.values)  # 拟合标准化参数（均值和标准差）
            data = self.scaler.transform(df_data[border1:border2].values)  # 对当前数据集进行标准化
        else:  # 如果不需要标准化
            # 3. 数据切片 使用时间戳作为索引切片获取指定时间范围内的数据。
            data = df_data[border1:border2].values  # 直接取值

        self.data_x, self.data_y = data, data  # 输入和输出数据相同（自回归任务）
        
        # === 1. 列名处理 ===
        # 输入列名: ['eng&&backend', 'eng&&frontend', 'sales&&marketing', 'sales&&support']
        # 类别编码结果:
        # [[0 0]
        #  [0 1]
        #  [1 2]
        #  [1 3]]
        # 形状: (4, 2)

        # === 2. 原始数据 ===
        #                      eng&&backend  eng&&frontend  sales&&marketing  sales&&support
        # 2024-01-01 00:00:00            10             20                15               8
        # 2024-01-01 01:00:00            12             18                17              10
        # 2024-01-01 02:00:00            15             22                14               9
        # 2024-01-01 03:00:00            11             19                16              11
        # 2024-01-01 04:00:00            13             21                18              12
        # 2024-01-01 05:00:00            14             23                15              10
        # 2024-01-01 06:00:00            16             20                17               9
        # 2024-01-01 07:00:00            12             18                16               8
        # 2024-01-01 08:00:00            10             19                15               7
        # 2024-01-01 09:00:00            11             20                14               9

        # === 3. 时间边界 ===
        # border1: 2024-01-01 03:00:00
        # border2: 2024-01-01 08:00:00

        # === 4. 数据复制 ===
        # df_data.shape: (10, 4)

        # === 5. 标准化处理 ===
        # 训练数据 (用于拟合标准化器):
        #                      eng&&backend  eng&&frontend  sales&&marketing  sales&&support
        # 2024-01-01 00:00:00            10             20                15               8
        # 2024-01-01 01:00:00            12             18                17              10
        # 2024-01-01 02:00:00            15             22                14               9
        # 2024-01-01 03:00:00            11             19                16              11
        # 2024-01-01 04:00:00            13             21                18              12
        # 2024-01-01 05:00:00            14             23                15              10
        # 标准化参数 (均值): [12.16666667 20.33333333 15.66666667 10.        ]
        # 标准化参数 (标准差): [1.72195175 1.79501375 1.63299316 1.41421356]

        # 待标准化的数据:
        #                      eng&&backend  eng&&frontend  sales&&marketing  sales&&support
        # 2024-01-01 03:00:00            11             19                16              11
        # 2024-01-01 04:00:00            13             21                18              12
        # 2024-01-01 05:00:00            14             23                15              10
        # 2024-01-01 06:00:00            16             20                17               9
        # 2024-01-01 07:00:00            12             18                16               8

        # 标准化后的数据:
        # [[-0.67945038 -0.74175491  0.20398119  0.70710678]
        #  [ 0.47961544  0.37326011  1.42786833  1.41421356]
        #  [ 1.06058285  1.48828314 -0.40796238  0.        ]
        #  [ 2.22251767  0.        0.81592476 -0.70710678]
        #  [-0.09848297 -1.11476915  0.20398119 -1.41421356]]

        # fth debug len(data)=5

        # === 6. 最终结果 ===
        # data_x.shape: (5, 4)
        # data_y.shape: (5, 4)
        # data_x 前两行:
        # [[-0.67945038 -0.74175491  0.20398119  0.70710678]
        #  [ 0.47961544  0.37326011  1.42786833  1.41421356]]

    # getitem 是 PyTorch Dataset 类的一个核心方法，用于获取 单个训练样本。
        # 在这个特定的实现中，它负责构建用于时间序列预测的输入序列和目标序列。
    def __getitem__(self, index):  # 根据索引获取一个样本
        # 1. 输入序列构建
            # 数据结构说明：
                # s_begin: 序列起始索引
                # s_end: 序列结束索引
                # seq_x: 原始输入序列，形状为 [seq_len*60, num_features]
                # seq_x (重塑后): 每小时聚合后的输入序列，形状为 [seq_len, num_features]
            # 工作原理：
                # 这个过程将高频率（分钟级）数据聚合为低频率（小时级）数据。
            # 示例：
            # 假设：
                # index = 0
                # stride_size = 5 (滑动步长为5分钟)
                # seq_len = 672 (672小时的数据)
                # num_features = 3 (3种类型的GPU需求)
            # 执行过程：
                # 1 s_begin = 0*5 = 0
                # 2 s_end = 0 + 672*60 = 40320 (672小时 = 40320分钟)
                # 3 seq_x = self.data_x[0:40320] (获取前40320分钟的数据)
                # 4 seq_x.shape = (40320, 3)
                # 5 重塑为 (672, 60, 3) 并在第2轴取最大值
                # 6 最终 seq_x.shape = (672, 3) (每小时聚合后的数据)
        s_begin = index * self.stride_size  # 起始索引（按stride_size滑动）
        s_end = s_begin + self.seq_len * 60  # 结束索引（seq_len单位为小时？但乘以60，说明原始数据是分钟级）
        seq_x = self.data_x[s_begin:s_end]  # 取输入序列（分钟级）
        seq_x = np.max(seq_x.reshape(int(seq_x.shape[0] / 60), 60, seq_x.shape[1]), axis=1)  # 每60分钟取最大值，聚合为小时级
        # 2. 时间特征构建
            # 数据结构说明：
                # seq_x_mark: 时间协变量，形状为 [num_covariates, num_features]
                # num_covariates = 3 (工作日标志、星期几、小时)
            # 工作原理：
                # 获取序列结束时刻的时间特征，并复制以匹配特征维度。
            # 示例：
            # 假设：
                # s_end 对应时间戳为 "2024-06-01 14:00:00"
                # seq_x.shape[1] = 3
            # 执行过程：
                # get_covariates() 返回 [1, 5, 14] (工作日、周六、14点)
                # expand_dims 后变为 [[1], [5], [14]]
                # repeat 后变为 [[1,1,1], [5,5,5], [14,14,14]]
                # 转置后为 [[1,5,14], [1,5,14], [1,5,14]]
        seq_x_mark = self.get_covariates(self.data_stamp[s_end])  # 获取s_end时刻的协变量（时间特征）
        seq_x_mark = np.expand_dims(seq_x_mark, 1).repeat(seq_x.shape[1], axis=1).T  # 扩展协变量维度，使其与特征数对齐

        # 3. 目标序列构建
            # 数据结构说明：
                # r_begin, r_end: 目标序列的起始和结束索引
                # seq_y: 目标序列，形状为 [label_len + pred_len, num_features]
            # 工作原理：
                # 构建包含过去标签和未来预测的目标序列。
            # 示例：
                # 继续上面的例子，假设：
                # label_len = 96 (96小时)
                # pred_len = 4 (4小时)
            # 执行过程：
                # 1 r_begin = 40320 - 96*60 = 34560
                # 2 r_end = 34560 + (96+4)*60 = 34560 + 6000 = 40560
                # 3 seq_y = self.data_y[34560:40560] (获取6000分钟的数据)
                # 4 seq_y.shape = (6000, 3)
                # 5 重塑为 (100, 60, 3) 并在第2轴取最大值
                # 6 最终 seq_y.shape = (100, 3) (对应96+4=100小时的数据)
        r_begin = s_end - self.label_len * 60  # decoder输入起始位置（包含label_len长度的历史）
        r_end = r_begin + (self.label_len + self.pred_len) * 60  # decoder输入结束位置（历史+预测）
        seq_y = self.data_y[r_begin:r_end]  # 取目标序列（分钟级）
        seq_y = np.max(seq_y.reshape(int(seq_y.shape[0] / 60), 60, seq_y.shape[1]), axis=1)  # 聚合为小时级

        # 返回值说明
            # 方法最终返回一个四元组：
            # 各部分含义：
                # seq_x: 输入序列 (形状: [seq_len, num_features])
                # seq_x_mark: 时间特征标记 (形状: [num_features, num_covariates])
                # self.class_data.T: 分类数据 (形状: [num_class, num_features])
                # seq_y: 目标序列 (形状: [label_len + pred_len, num_features])
        return seq_x, seq_x_mark, self.class_data.T, seq_y  # 返回一个四元组：输入序列、协变量、分类特征、目标序列
        # 整体流程示意图
            # 时间轴: ----|------------------|--------------------|-------------->
            #      s_begin          s_end(输入结束)         r_begin      r_end(目标结束)
            #                     (也是预测起点)          (标签开始)
                                
            # 输入序列(seq_x):  [     672小时的数据      ]
            # 时间特征:                           [当天时间信息]
            # 目标序列(seq_y):                      [   100小时数据(96+4)  ]

    def __len__(self):  # 返回数据集长度
        return (len(self.data_x) - self.seq_len * 60 - self.pred_len * 60) // self.stride_size + 1  # 总长度减去所需窗口长度，按stride滑动

    def inverse_transform(self, data):  # 对标准化后的数据进行逆变换
        return self.scaler.inverse_transform(data)  # 使用训练时拟合的参数还原原始尺度

    def fit_covariates(self, times):  # （该方法定义但未被调用，可能为冗余代码）
        num_covariates = self.args.num_covariates  # 协变量数量
        covariates = np.zeros((times.shape[0], num_covariates))  # 初始化协变量矩阵
        for i, input_time in enumerate(times):  # 遍历每个时间点
            covariates[i, 0] = is_workday(input_time)  # 第0维：是否工作日（True/False）
            covariates[i, 1] = input_time.weekday()  # 第1维：星期几（0-6）
            covariates[i, 2] = input_time.hour  # 第2维：小时（0-23）
        for i in range(num_covariates):  # 对每个协变量维度
            self.cov_dicts.append(dict(zip(covariates[:, i], stats.zscore(covariates[:, i]))))  # 创建标准化映射字典（但未使用）

    def get_covariates(self, time):  # 获取单个时间点的协变量
        covariates = np.zeros(self.args.num_covariates)  # 初始化协变量数组
        covariates[0] = is_workday(time)  # 是否工作日
        covariates[1] = time.weekday()  # 星期几
        covariates[2] = time.hour  # 小时
        return covariates  # 返回协变量向量

    # 原理详解
        # 1. 多级类别编码原理
        # 该方法将复合列名（如 "department&&team&&location"）分解为多个类别维度，然后为每个维度 建立独立的编码体系。

        # 2. 映射字典构建原理
        # 为每个类别维度 创建两个映射字典：
        # 正向映射：类别名称 → 数字编码
        # 反向映射：数字编码 → 类别名称
        # 保证同一类别名称 始终对应相同的数字编码
        
        # 3. 编码一致性原理
        # 通过先建立映射关系，再进行编码转换，确保整个数据集中相同类别的一致性。
        
    # 作用和意义
        # 1. 类别特征提取
        # 将文本形式的类别信息转换为数值形式，便于机器学习模型处理。

        # 2. 多维度信息保留
        # 保留列名中包含的多层次类别信息，不丢失任何有用特征。

        # 3. 模型可解释性增强
        # 通过类别编码，模型可以学习不同类别维度上的特征重要性。

        # 4. 内存效率提升
        # 使用数字编码替代字符串，减少内存占用。



    # 输入参数
        # columns: pandas Index 对象，包含所有列名（通常是组织标识符）
        
        # 实例属性
        # 属性	类型	说明
        # vc_key_dicts	dict	正向映射字典，将类别名称映射到数字编码
        # inverse_vc_key_dicts	dict	反向映射字典，将数字编码映射回类别名称
        # 返回值 values	numpy.ndarray	每个列对应的类别编码数组
        
    def fit_class(self, columns):  # 对DataFrame列名进行分类编码
        for i in range(self.args.num_class):  # 遍历每个分类特征维度
            # 1. 字符串分割与展开 columns.str.split('&&', expand=True)
                # 使用pandas的向量化字符串操作
                # str.split() 对每个字符串进行分割
                # expand=True 将结果展开为DataFrame
                
            # 2. 列表推导式
                # [vc_name[i] for vc_name in columns.str.split('&&', expand=True)]
                # 从分割后的DataFrame中提取第i列
                # 生成一个包含所有第i个类别组件的列表
            keys = pd.Series([vc_name[i] for vc_name in columns.str.split('&&', expand=True)])  # 按'&&'分割列名，取第i部分
            # 3. Series创建与去重
                # keys = pd.Series([...])
                # keys.unique()
                # keys.nunique()
                # 创建Series对象
                    # unique() 获取唯一值
                    # nunique() 获取唯一值的数量
                    
            # 4. 字典创建与zip函数
                # dict(zip(keys.unique(), range(keys.nunique())))
                # zip() 将两个序列配对
                # dict(...) 从配对序列创建字典
            self.vc_key_dicts[i] = dict(zip(keys.unique(), range(keys.nunique())))  # 构建字符串到整数ID的映射
            self.inverse_vc_key_dicts[i] = dict(zip(range(keys.nunique()), keys.unique()))  # 构建整数ID到字符串的反向映射
        values = []  # 存储每个列对应的分类ID
        # 5. 循环与字典访问
            # 嵌套循环处理多级类别
            # 通过字典映射获取编码值
        for col in columns:  # 遍历每一列
            col_values = []  # 当前列的分类ID列表
            key = col.split('&&')  # 按'&&'分割��名
            for i in range(self.args.num_class):  # 遍历每个分类维度
                col_values.append(self.vc_key_dicts[i][key[i]])  # 获取对应ID
            values.append(col_values)  # 添加到总列表
        return np.array(values)  # 返回形状为(特征数, num_class)的数组
    
        # 示例1：基础用法
            # 原始列名:
            #   0: eng&&backend
            #   1: eng&&frontend
            #   2: sales&&marketing
            #   3: sales&&support
            #   4: hr&&recruitment

            # === fit_class 处理过程 ===
            # 输入列名: ['eng&&backend', 'eng&&frontend', 'sales&&marketing', 'sales&&support', 'hr&&recruitment']
            # 类别维度数: 2

            # --- 处理第0个类别维度 ---
            # 分割结果:
            #         0         1
            # 0     eng   backend
            # 1     eng  frontend
            # 2   sales  marketing
            # 3   sales   support
            # 4      hr recruitment
            # 第0个维度的所有值: ['eng', 'eng', 'sales', 'sales', 'hr']
            # 正向映射 vc_key_dicts[0]: {'eng': 0, 'sales': 1, 'hr': 2}
            # 反向映射 inverse_vc_key_dicts[0]: {0: 'eng', 1: 'sales', 2: 'hr'}

            # --- 处理第1个类别维度 ---
            # 分割结果:
            #         0         1
            # 0     eng   backend
            # 1     eng  frontend
            # 2   sales  marketing
            # 3   sales   support
            # 4      hr recruitment
            # 第1个维度的所有值: ['backend', 'frontend', 'marketing', 'support', 'recruitment']
            # 正向映射 vc_key_dicts[1]: {'backend': 0, 'frontend': 1, 'marketing': 2, 'support': 3, 'recruitment': 4}
            # 反向映射 inverse_vc_key_dicts[1]: {0: 'backend', 1: 'frontend', 2: 'marketing', 3: 'support', 4: 'recruitment'}

            # --- 生成类别编码 ---
            # 处理列 'eng&&backend'，分割为: ['eng', 'backend']
            #   第0维 'eng' -> 编码 0
            #   第1维 'backend' -> 编码 0
            # 处理列 'eng&&frontend'，分割为: ['eng', 'frontend']
            #   第0维 'eng' -> 编码 0
            #   第1维 'frontend' -> 编码 1
            # 处理列 'sales&&marketing'，分割为: ['sales', 'marketing']
            #   第0维 'sales' -> 编码 1
            #   第1维 'marketing' -> 编码 2
            # 处理列 'sales&&support'，分割为: ['sales', 'support']
            #   第0维 'sales' -> 编码 1
            #   第1维 'support' -> 编码 3
            # 处理列 'hr&&recruitment'，分割为: ['hr', 'recruitment']
            #   第0维 'hr' -> 编码 2
            #   第1维 'recruitment' -> 编码 4

            # 最终编码结果:
            # [[0 0]
            #  [0 1]
            #  [1 2]
            #  [1 3]
            #  [2 4]]
            # 形状: (5, 2)`
            
        # 示例2：三维类别
            # 三维类别示例:
            # === fit_class 处理过程 ===
            # 输入列名: ['engineering&&frontend&&beijing', 'engineering&&backend&&shanghai', 'marketing&&analytics&&beijing', 'marketing&&campaigns&&shanghai']
            # 类别维度数: 3

            # --- 处理第0个类别维度 ---
            # 分割结果:
            #            0         1         2
            # 0  engineering  frontend   beijing
            # 1  engineering   backend  shanghai
            # 2    marketing  analytics   beijing
            # 3    marketing  campaigns  shanghai
            # 第0个维度的所有值: ['engineering', 'engineering', 'marketing', 'marketing']
            # 正向映射 vc_key_dicts[0]: {'engineering': 0, 'marketing': 1}
            # 反向映射 inverse_vc_key_dicts[0]: {0: 'engineering', 1: 'marketing'}

            # --- 处理第1个类别维度 ---
            # 分割结果:
            #            0         1         2
            # 0  engineering  frontend   beijing
            # 1  engineering   backend  shanghai
            # 2    marketing  analytics   beijing
            # 3    marketing  campaigns  shanghai
            # 第1个维度的所有值: ['frontend', 'backend', 'analytics', 'campaigns']
            # 正向映射 vc_key_dicts[1]: {'frontend': 0, 'backend': 1, 'analytics': 2, 'campaigns': 3}
            # 反向映射 inverse_vc_key_dicts[1]: {0: 'frontend', 1: 'backend', 2: 'analytics', 3: 'campaigns'}

            # --- 处理第2个类别维度 ---
            # 分割结果:
            #            0         1         2
            # 0  engineering  frontend   beijing
            # 1  engineering   backend  shanghai
            # 2    marketing  analytics   beijing
            # 3    marketing  campaigns  shanghai
            # 第2个维度的所有值: ['beijing', 'shanghai', 'beijing', 'shanghai']
            # 正向映射 vc_key_dicts[2]: {'beijing': 0, 'shanghai': 1}
            # 反向映射 inverse_vc_key_dicts[2]: {0: 'beijing', 1: 'shanghai'}

            # --- 生成类别编码 ---
            # 处理列 'engineering&&frontend&&beijing'，分割为: ['engineering', 'frontend', 'beijing']
            #   第0维 'engineering' -> 编码 0
            #   第1维 'frontend' -> 编码 0
            #   第2维 'beijing' -> 编码 0
            # 处理列 'engineering&&backend&&shanghai'，分割为: ['engineering', 'backend', 'shanghai']
            #   第0维 'engineering' -> 编码 0
            #   第1维 'backend' -> 编码 1
            #   第2维 'shanghai' -> 编码 1
            # 处理列 'marketing&&analytics&&beijing'，分割为: ['marketing', 'analytics', 'beijing']
            #   第0维 'marketing' -> 编码 1
            #   第1维 'analytics' -> 编码 2
            #   第2维 'beijing' -> 编码 0
            # 处理列 'marketing&&campaigns&&shanghai'，分割为: ['marketing', 'campaigns', 'shanghai']
            #   第0维 'marketing' -> 编码 1
            #   第1维 'campaigns' -> 编码 3
            #   第2维 'shanghai' -> 编码 1

            # 最终编码结果:
            # [[0 0 0]
            #  [0 1 1]
            #  [1 2 0]
            #  [1 3 1]]
            # 形状: (4, 3)