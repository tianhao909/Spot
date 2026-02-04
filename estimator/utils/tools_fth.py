import numpy as np  # 导入NumPy用于数值计算
import torch  # 导入PyTorch用于深度学习
import matplotlib.pyplot as plt  # 导入Matplotlib用于绘图
import math  # 导入math库进行数学计算

plt.switch_backend('agg')  # 切换Matplotlib后端为非交互模式，方便在服务器等无界面环境下保存图片


def adjust_learning_rate(optimizer, epoch, args):  # 定义调整学习率的函数，传入优化器、当前epoch和参数args
    # lr = args.learning_rate * (0.2 ** (epoch // 2))  # 原本注释掉的学习率调整公式
    if args.lradj == 'type1':  # 如果选择type1模式
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 3))}  # 每3个epoch学习率减半
    elif args.lradj == 'type2':  # 如果选择type2模式
        lr_adjust = {  # 预设特定epoch对应的学习率
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == "cosine":  # 如果选择余弦衰减模式
        lr_adjust = {epoch: args.learning_rate / 2 * (1 + math.cos(epoch / args.train_epochs * math.pi))}  # 计算余弦退火学习率
    if epoch in lr_adjust.keys():  # 如果当前epoch在调整计划中
        lr = lr_adjust[epoch]  # 获取新学习率
        for param_group in optimizer.param_groups:  # 遍历优化器的参数组
            param_group['lr'] = lr  # 更新该参数组的学习率
        print('Updating learning rate to {}'.format(lr))  # 打印更新信息


class EarlyStopping:  # 提前停止类，用于防止过拟合
    def __init__(self, patience=7, verbose=False, delta=0):  # 初始化
        self.patience = patience  # 容忍多少次没有提升
        self.verbose = verbose  # 是否打印日志
        self.counter = 0  # 记录连续没有提升的次数
        self.best_score = None  # 记录最佳分数
        self.early_stop = False  # 是否提前停止的标志
        self.val_loss_min = np.inf  # 最小验证损失，初始化为正无穷
        self.delta = delta  # 提升的最小变化量

    def __call__(self, val_loss, model, path):  # 当类实例被当作函数调用时执行
        score = -val_loss  # 损失越小分数越高
        if self.best_score is None:  # 如果是第一次运行
            self.best_score = score  # 更新最佳分数
            self.save_checkpoint(val_loss, model, path)  # 保存模型
        elif score < self.best_score + self.delta:  # 如果没有明显提升
            self.counter += 1  # 增加计数器
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')  # 打印停止计数信息
            if self.counter >= self.patience:  # 如果达到容忍次数
                self.early_stop = True  # 标记提前停止
        else:  # 如果模型提升了
            self.best_score = score  # 更新最佳分数
            self.save_checkpoint(val_loss, model, path)  # 保存模型
            self.counter = 0  # 计数器清零

    def save_checkpoint(self, val_loss, model, path):  # 保存模型到文件
        if self.verbose:  # 如果启用日志
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')  # 打印信息
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')  # 保存模型参数
        self.val_loss_min = val_loss  # 更新最小验证损失


class dotdict(dict):  # 继承字典，支持点号访问属性
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get  # 使用点号获取属性
    __setattr__ = dict.__setitem__  # 使用点号设置属性
    __delattr__ = dict.__delitem__  # 使用点号删除属性


class StandardScaler():  # 数据标准化类
    def __init__(self, mean, std):  # 初始化均值和标准差
        self.mean = mean  # 存储均值
        self.std = std  # 存储标准差

    def transform(self, data):  # 标准化方法
        return (data - self.mean) / self.std  # 返回标准化后的数据

    def inverse_transform(self, data):  # 反标准化方法
        return (data * self.std) + self.mean  # 返回原始数据


def visual(true, preds=None, name='./pic/test.pdf'):  # 绘图函数
    """
    Results visualization
    """
    plt.figure()  # 创建新图表
    plt.plot(true, label='GroundTruth', linewidth=2)  # 绘制真实值
    if preds is not None:  # 如果有预测值
        plt.plot(preds, label='Prediction', linewidth=2)  # 绘制预测值
    plt.legend()  # 添加图例
    plt.savefig(name, bbox_inches='tight')  # 保存图像到文件


def adjustment(gt, pred):  # 调整异常检测预测结果，使预测区域连续
    anomaly_state = False  # 是否处于异常区
    for i in range(len(gt)):  # 遍历每个时间点
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:  # 遇到异常起点
            anomaly_state = True  # 标记进入异常区
            for j in range(i, 0, -1):  # 从当前位置向前回溯
                if gt[j] == 0:  # 遇到正常点退出
                    break
                else:
                    if pred[j] == 0:  # 如果之前漏标
                        pred[j] = 1  # 修正为异常
            for j in range(i, len(gt)):  # 从当前位置向后检查
                if gt[j] == 0:  # 遇到正常点退出
                    break
                else:
                    if pred[j] == 0:  # 如果后面有漏标
                        pred[j] = 1  # 修正为异常
        elif gt[i] == 0:  # 如果是正常状态
            anomaly_state = False  # 标记退出异常状态
        if anomaly_state:  # 如果当前在异常区
            pred[i] = 1  # 标记为异常
    return gt, pred  # 返回调整后的结果


def cal_accuracy(y_pred, y_true):  # 计算预测准确率
    return np.mean(y_pred == y_true)  # 返回预测和标签相等的比例
