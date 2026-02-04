"""
Loss functions for PyTorch.
"""  # PyTorch的损失函数集合

import torch as t  # 导入PyTorch并简写为t
import torch.nn as nn  # 导入PyTorch的神经网络模块
import numpy as np  # 导入NumPy并简写为np
import pdb  # 导入Python调试器pdb


def divide_no_nan(a, b):
    """
    a/b where the resulted NaN or Inf are replaced by 0.
    """  # 计算 a/b，并将结果中的NaN或Inf替换为0
    result = a / b  # 正常计算除法
    result[result != result] = .0  # 将NaN（NaN与自身不相等）替换为0
    result[result == np.inf] = .0  # 将正无穷替换为0
    return result  # 返回结果


class mape_loss(nn.Module):  # 定义MAPE损失类（继承nn.Module）
    def __init__(self):
        super(mape_loss, self).__init__()  # 调用父类构造函数

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MAPE loss as defined in: https://en.wikipedia.org/wiki/Mean_absolute_percentage_error
        """  # MAPE损失，定义参考：https://en.wikipedia.org/wiki/Mean_absolute_percentage_error

        # :param forecast: 预测值，形状：(batch, time)
        # :param target: 真实值，形状：(batch, time)
        # :param mask: 0/1掩码，形状：(batch, time)
        # :return: 损失值

        weights = divide_no_nan(mask, target)  # 计算 mask/target，避免除零或NaN
        return t.mean(t.abs((forecast - target) * weights))  # 按MAPE公式计算并取均值


class smape_loss(nn.Module):  # 定义SMAPE损失类
    def __init__(self):
        super(smape_loss, self).__init__()  # 调用父类构造函数

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        sMAPE loss as defined in https://robjhyndman.com/hyndsight/smape/ (Makridakis 1993)
        """  # sMAPE损失，参考Makridakis 1993

        # :param forecast: 预测值，形状：(batch, time)
        # :param target: 真实值，形状：(batch, time)
        # :param mask: 0/1掩码，形状：(batch, time)
        # :return: 损失值

        return 200 * t.mean(  # 按公式计算SMAPE并乘以200
            divide_no_nan(t.abs(forecast - target),  # 分子：预测值与真实值的绝对差
                          t.abs(forecast.data) + t.abs(target.data)) * mask  # 分母：预测值与真实值绝对值的和，并乘掩码
        )


class mase_loss(nn.Module):  # 定义MASE损失类
    def __init__(self):
        super(mase_loss, self).__init__()  # 调用父类构造函数

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MASE loss as defined in "Scaled Errors" https://robjhyndman.com/papers/mase.pdf
        """  # MASE损失，定义参考论文"Scaled Errors"

        # :param insample: 样本内的值，形状：(batch, time_i)
        # :param freq: 周期频率值
        # :param forecast: 预测值，形状：(batch, time_o)
        # :param target: 真实值，形状：(batch, time_o)
        # :param mask: 0/1掩码，形状：(batch, time_o)
        # :return: 损失值

        masep = t.mean(t.abs(insample[:, freq:] - insample[:, :-freq]), dim=1)  # 计算样本内的绝对差均值（季节性差异）
        masked_masep_inv = divide_no_nan(mask, masep[:, None])  # 用mask除以masep，避免NaN
        return t.mean(t.abs(target - forecast) * masked_masep_inv)  # 根据MASE公式计算最终损失


class likelihood_loss(nn.Module):  # 定义似然损失类
    def __init__(self):
        super(likelihood_loss, self).__init__()  # 调用父类构造函数

    def forward(self, mu: t.Tensor, sigma: t.Tensor, labels: t.Tensor) -> t.float:
        '''
        Compute using gaussian the log-likehood which needs to be maximized. Ignore time steps where labels are missing.
        '''  # 使用高斯分布计算需要最大化的对数似然，忽略缺失标签的数据

        # Args:
        #     mu: (Variable) 形状 [batch_size] - 在某时间步预测的均值
        #     sigma: (Variable) 形状 [batch_size] - 在某时间步预测的标准差
        #     labels: (Variable) 形状 [batch_size] - 真实标签 z_t
        # Returns:
        #     loss: (Variable) 平均log-likelihood损失（需要最小化）

        zero_index = (labels != 0)  # 找出标签不为0的位置（忽略缺失值）
        # print(mu.shape, sigma.shape)  # 调试信息：打印均值和标准差的形状
        # print(mu[zero_index], sigma[zero_index])  # 调试信息：打印非零标签位置的均值和标准差
        distribution = t.distributions.normal.Normal(mu[zero_index], sigma[zero_index])  # 创建正态分布对象
        likelihood = distribution.log_prob(labels[zero_index])  # 计算这些样本的对数似然
        return -t.mean(likelihood)  # 取负的平均值作为损失（最大化似然等价于最小化其负值）
