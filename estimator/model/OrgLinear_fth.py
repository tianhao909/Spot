import math  # 导入数学模块，用于数学运算
import torch  # 导入PyTorch深度学习框架
import torch.nn as nn  # 导入PyTorch神经网络模块
import torch.nn.functional as F  # 导入PyTorch函数式接口


class moving_avg(nn.Module):  # 定义移动平均模块，用于提取时间序列的趋势成分
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):  # 初始化函数，设置卷积核大小和步长
        super(moving_avg, self).__init__()  # 调用父类初始化方法
        self.kernel_size = kernel_size  # 保存卷积核大小
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)  # 创建一维平均池化层

    def forward(self, x):  # 前向传播函数
        # padding on the both ends of time series  # 在时间序列两端进行填充
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)  # 用序列开头值向前填充
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)  # 用序列结尾值向后填充
        x = torch.cat([front, x, end], dim=1)  # 拼接填充后的序列
        x = self.avg(x.permute(0, 2, 1))  # 转置后进行平均池化（通道在前）
        x = x.permute(0, 2, 1)  # 再次转置回原始维度顺序
        return x  # 返回移动平均结果


class series_decomp(nn.Module):  # 定义序列分解模块，将输入分解为季节项和趋势项
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):  # 初始化函数，设置移动平均窗口大小
        super(series_decomp, self).__init__()  # 调用父类初始化方法
        self.moving_avg = moving_avg(kernel_size, stride=1)  # 创建移动平均模块

    def forward(self, x):  # 前向传播函数
        moving_mean = self.moving_avg(x)  # 计算移动平均（趋势项）
        res = x - moving_mean  # 计算残差（季节项）
        return res, moving_mean  # 返回季节项和趋势项


class Model(nn.Module):  # 定义主模型类
    def __init__(self, configs, individual=False):  # 初始化函数
        """
        individual: Bool, whether shared model among different variates.  # 是否为每个变量单独建模
        """
        super(Model, self).__init__()  # 调用父类初始化方法
        self.configs = configs  # 保存配置参数
        self.seq_len = configs.seq_len  # 输入序列长度
        self.num_covariates = configs.num_covariates  # 协变量数量（如时间特征）
        self.num_class = configs.num_class  # 分类变量数量（如类别ID）
        self.class_output_dim = configs.class_output_dim  # 每个分类变量的嵌入维度
        self.linear_input = self.seq_len + (self.num_covariates + self.num_class) * self.class_output_dim  # 线性层输入维度
        self.pred_len = configs.pred_len  # 预测序列长度

        # Embedding and Attention  # 嵌入层和注意力机制
        self.embedding = nn.ModuleList()  # 创建嵌入层列表
        for i in range(self.num_class):  # 为每个分类变量创建嵌入层
            self.embedding.append(nn.Embedding(configs.class_input_dim[i], self.class_output_dim))  # 嵌入层：输入维度->输出维度

        self.time_embedding = nn.ModuleList()  # 创建时间特征嵌入层列表
        self.time_embedding.append(nn.Embedding(2, self.class_output_dim))  # 工作日（0/1）嵌入
        self.time_embedding.append(nn.Embedding(7, self.class_output_dim))  # 周几（0-6）嵌入
        self.time_embedding.append(nn.Embedding(24, self.class_output_dim))  # 小时（0-23）嵌入

        self.q = nn.Linear(self.class_output_dim, configs.attn_hidden_dim)  # 查询（Q）投影层
        self.k = nn.Linear(self.class_output_dim, configs.attn_hidden_dim)  # 键（K）投影层
        self.v = nn.Linear(self.class_output_dim, self.class_output_dim)  # 值（V）投影层
        self._norm_fact = 1 / math.sqrt(configs.attn_hidden_dim)  # 缩放因子，用于缩放点积注意力

        # Series decomposition block from Autoformer  # 使用Autoformer中的序列分解模块
        self.decompsition = series_decomp(configs.moving_avg)  # 初始化分解模块
        self.individual = individual  # 是否为每个通道单独建模
        self.channels = configs.enc_in  # 输入通道数（变量数）

        if self.individual:  # 如果为每个变量单独建模
            self.Linear_Seasonal = nn.ModuleList()  # 季节项线性层列表
            self.Linear_Trend = nn.ModuleList()  # 趋势项线性层列表

            for i in range(self.channels):  # 为每个通道创建线性层
                self.Linear_Seasonal.append(
                    nn.Linear(self.seq_len, self.pred_len))  # 季节项：seq_len -> pred_len
                self.Linear_Trend.append(
                    nn.Linear(self.seq_len, self.pred_len))  # 趋势项：seq_len -> pred_len

                self.Linear_Seasonal[i].weight = nn.Parameter(
                    (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len]))  # 初始化权重为均匀分布
                self.Linear_Trend[i].weight = nn.Parameter(
                    (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len]))  # 初始化权重为均匀分布
        else:  # 共享模型（所有变量使用同一个线性层）
            self.Linear_Seasonal = nn.Linear(self.linear_input, self.pred_len)  # 季节项线性层
            self.Linear_Trend = nn.Linear(self.linear_input, self.pred_len)  # 趋势项线性层
            self.Linear_Sigma = nn.Linear(self.linear_input, self.pred_len)  # 方差项线性层（用于概率预测）

            self.Linear_Seasonal.weight = nn.Parameter(
                (1 / self.seq_len) * torch.ones([self.pred_len, self.linear_input]))  # 初始化权重
            self.Linear_Trend.weight = nn.Parameter(
                (1 / self.seq_len) * torch.ones([self.pred_len, self.linear_input]))  # 初始化权重
            self.Linear_Sigma.weight = nn.Parameter(
                (1 / self.seq_len) * torch.ones([self.pred_len, self.linear_input]))  # 初始化权重

        self.distribution_sigma = nn.Softplus()  # Softplus激活函数，确保方差为正

    def encoder(self, x, x_dec, idx):  # 编码器函数
        seasonal_init, trend_init = self.decompsition(x)  # 分解输入序列为季节项和趋势项
        seasonal_init, trend_init = seasonal_init.permute(
            0, 2, 1), trend_init.permute(0, 2, 1)  # 转置：[B, L, D] -> [B, D, L]

        attention_input = torch.zeros((x.shape[0], x.shape[2], self.num_class, self.class_output_dim),
                                      device=x.device)  # 初始化注意力输入张量
        for i in range(self.num_class):  # 遍历每个分类变量
            attention_input[:, :, i, :] = self.embedding[i](idx[:, i, :])  # 对每个分类变量进行嵌入

        Q = self.q(attention_input)  # 计算查询向量 Q
        K = self.k(attention_input)  # 计算键向量 K
        V = self.v(attention_input)  # 计算值向量 V

        attention_output = torch.zeros((x.shape[0], x.shape[2], self.num_class*self.class_output_dim),
                                       device=x.device)  # 初始化注意力输出张量
        for i in range(x.shape[0]):  # 遍历每个样本
            atten = nn.Softmax(dim=-1)(
                torch.bmm(Q[i], K[i].permute(0, 2, 1))) * self._norm_fact  # 计算缩放点积注意力权重
            attention_output[i] = torch.bmm(atten, V[i]).view(x.shape[2], -1)  # 加权求和得到注意力输出

        time_features = torch.zeros((x.shape[0], x.shape[2], self.num_covariates, self.class_output_dim),
                                   device=x.device)  # 初始化时间特征张量
        for i in range(self.num_covariates):  # 遍历每个时间协变量
            time_features[:, :, i, :] = self.time_embedding[i](x_dec[:, :, i].to(torch.long))  # 对时间特征进行嵌入
        time_features = time_features.view(x.shape[0], x.shape[2], -1)  # 展平时间特征

        seasonal_input = torch.cat((seasonal_init, time_features, attention_output), dim=2)  # 拼接季节项输入
        trend_input = torch.cat((trend_init, time_features, attention_output), dim=2)  # 拼接趋势项输入
        sigma_input = torch.cat((x.permute(0, 2, 1), time_features, attention_output), dim=2)  # 拼接方差项输入（使用原始输入）

        if self.individual:  # 如果为每个变量单独建模
            seasonal_output = torch.zeros([seasonal_init.size(0), seasonal_init.size(1), self.pred_len],
                                          dtype=seasonal_init.dtype).to(seasonal_init.device)  # 初始化季节项输出
            trend_output = torch.zeros([trend_init.size(0), trend_init.size(1), self.pred_len],
                                       dtype=trend_init.dtype).to(trend_init.device)  # 初始化趋势项输出
            for i in range(self.channels):  # 遍历每个通道
                seasonal_output[:, i, :] = self.Linear_Seasonal[i](
                    seasonal_init[:, i, :])  # 对每个通道的季节项进行线性变换
                trend_output[:, i, :] = self.Linear_Trend[i](
                    trend_init[:, i, :])  # 对每个通道的趋势项进行线性变换
        else:  # 共享模型
            seasonal_output = self.Linear_Seasonal(seasonal_input)  # 季节项线性变换
            trend_output = self.Linear_Trend(trend_input)  # 趋势项线性变换
            presigma = self.Linear_Sigma(sigma_input)  # 方差项线性变换
        x = seasonal_output + trend_output  # 合并季节项和趋势项
        sigma_output = self.distribution_sigma(presigma)  # 通过Softplus激活得到标准差
        return x.permute(0, 2, 1), sigma_output.permute(0, 2, 1)  # 转置回 [B, L, D] 格式并返回

    def forward(self, x_enc, x_dec, idx, mask=None):  # 前向传播主函数
        mu_out, sigma_out = self.encoder(x_enc, x_dec, idx)  # 调用编码器得到均值和标准差
        return mu_out, sigma_out, torch.zeros(1, device=x_enc.device)  # 返回均值、标准差和一个占位张量（兼容接口）
