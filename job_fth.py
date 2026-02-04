import sys  # 导入sys模块，用于与解释器交互（这里目前未使用）

class Job(dict):  # 定义Job类，继承字典类型，用于存储任务信息
    def __init__(self, series):  # 初始化方法，series为任务数据（Pandas Series对象）
        super(Job, self).__init__()  # 调用父类dict的初始化方法
        self.update(series.to_dict())  # 将Series转换为字典并更新到当前对象
        # 优先级由估算器确定，如果是随机则代表没有历史数据
        self.update({"nodes": [], "priority": -1, "random": 0})  # 增加默认字段：节点列表、优先级、随机标志

    def get_preempt_cost(self, time):  # 获取抢占成本的方法
        if self["status"] == "run":  # 如果任务正在运行
            return self["worker_num"] * self["gpu_request"] * (time - self["start_time"])  # 成本公式：工作数*GPU需求*(当前时间-开始时间)
        return 0  # 否则返回0

    def set_ckpt_time(self, time):  # 设置任务最后一次检查点时间
        self.last_ckpt_time = time  # 保存为对象属性

    def get_ckpt_time(self):  # 获取任务最后一次检查点时间
        return self.last_ckpt_time  # 返回检查点时间

    def set_preempt_time(self, time):  # 设置任务最后一次被抢占时间
        self.last_preempt_time = time  # 保存为对象属性

    def get_preempt_time(self):  # 获取任务最后一次被抢占时间
        return self.last_preempt_time  # 返回抢占时间


class Trace:  # 定义Trace类，用于存储任务列表
    def __init__(self):  # 初始化方法
        self.job_list = []  # 存储任务对象的列表

    def append_job(self, job):  # 添加任务到列表
        self.job_list.append(job)  # 将job对象添加到任务列表

    def job_num(self):  # 获取任务数量
        return len(self.job_list)  # 返回任务列表长度

    def sort_jobs(self, key):  # 按指定字段排序任务
        self.job_list.sort(key=lambda x: x.__getitem__(key))  # 使用字典取值方式排序

    def cluster_trace(self):  # 返回按提交时间排序的新Trace对象
        cluster_trace = Trace()  # 新建Trace对象
        for job in self.job_list:  # 遍历当前任务列表
            cluster_trace.append_job(job)  # 将任务添加到新Trace对象
        cluster_trace.sort_jobs("submit_time")  # 按提交时间排序
        return cluster_trace  # 返回新的Trace对象
