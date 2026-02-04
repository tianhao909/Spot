import numpy as np  # 导入NumPy库，用于数值计算
from scipy.stats import norm  # 从SciPy导入正态分布函数，用于分位数计算


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))  # 计算相对平方误差（Relative Squared Error）


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)  # 计算协方差分子部分（去均值后逐元素相乘再求和）
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))  # 计算相关系数分母部分（标准差乘积）
    return (u / d).mean(-1)  # 计算皮尔逊相关系数并沿最后一个维度取平均


def MAE(pred, true):
    return np.mean(np.abs(true - pred))  # 计算平均绝对误差（Mean Absolute Error）


def MSE(pred, true):
    return np.mean((true - pred) ** 2)  # 计算均方误差（Mean Squared Error）


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))  # 计算均方根误差（Root Mean Squared Error）


def MAPE(pred, true):
    return np.mean(np.abs(np.divide((true - pred), true, where=true!=0)))  # 计算平均绝对百分比误差（Mean Absolute Percentage Error），避免除零


def MSPE(pred, true):
    return np.mean(np.square(np.divide((true - pred), true, where=true!=0)))  # 计算均方百分比误差（Mean Squared Percentage Error），避免除零


def quan_recall(mu, sigma, true, p):
    pred_num = norm.ppf(p, loc=mu, scale=sigma)  # 根据正态分布的分位点p，计算预测上界（分位数）
    return np.sum(pred_num > true) / (true.shape[0]*true.shape[1]*true.shape[2])  # 计算真实值被包含在分位数预测区间内的比例（即“召回率”）


def metric(pred, true):
    mae = MAE(pred, true)  # 计算MAE
    mse = MSE(pred, true)  # 计算MSE
    rmse = RMSE(pred, true)  # 计算RMSE
    mape = MAPE(pred, true)  # 计算MAPE
    mspe = MSPE(pred, true)  # 计算MSPE

    return {
        "MAE": mae,  # 返回MAE指标
        "MSE": mse,  # 返回MSE指标
        "RMSE": rmse,  # 返回RMSE指标
        "MAPE": mape,  # 返回MAPE指标
        "MSPE": mspe  # 返回MSPE指标
    }


def metric_with_recall(pred_mu, pred_sigma, true):
    mae = MAE(pred_mu, true)  # 使用预测均值计算MAE
    mse = MSE(pred_mu, true)  # 使用预测均值计算MSE
    rmse = RMSE(pred_mu, true)  # 使用预测均值计算RMSE
    mape = MAPE(pred_mu, true)  # 使用预测均值计算MAPE
    mspe = MSPE(pred_mu, true)  # 使用预测均值计算MSPE
    recall_90 = quan_recall(pred_mu, pred_sigma, true, 0.9)  # 计算90%分位数的召回率
    recall_95 = quan_recall(pred_mu, pred_sigma, true, 0.95)  # 计算95%分位数的召回率

    return {
        "MAE": mae,  # 返回MAE
        "MSE": mse,  # 返回MSE
        "RMSE": rmse,  # 返回RMSE
        "MAPE": mape,  # 返回MAPE
        "MSPE": mspe,  # 返回MSPE
        "RECALL_0.9": recall_90,  # 返回90%分位召回率
        "RECALL_0.95": recall_95  # 返回95%分位召回率
    }
