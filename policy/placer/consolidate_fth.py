class ConsolidatePlacement:
    def __init__(self, vc):
        self.name = "consolidate"  # 策略名称为"consolidate"
        self.vc = vc  # 保存虚拟集群（Virtual Cluster）引用

    # 整卡正向调度
    def place(self, job):
        gpu_request = job["gpu_request"]  # 获取作业请求的GPU资源量（可能为小数）

        while len(job["nodes"]) < job["worker_num"]:  # 循环直到分配的节点数达到作业所需worker数量
            if gpu_request < 1.0:  # 如果请求的是部分GPU（碎卡）
                share_flag, alloc_node, alloc_gpu = self.gpu_share_select(job)  # 尝试在已有碎片GPU上分配
                if share_flag:  # 如果成功找到可共享的GPU
                    assert alloc_node.allocate_share_gpu(alloc_gpu, job)  # 在该GPU上分配给当前作业（断言分配成功）
                    job["nodes"].append({alloc_node.node_name: [alloc_gpu]})  # 将分配的节点和GPU记录到作业中
                    continue  # 继续分配下一个worker

            gpu_request = int(max(job["gpu_request"], 1))  # 若非碎卡或碎卡分配失败，则按整卡处理（至少1卡）
            select_flag, alloc_node = self.gpu_select(job)  # 尝试选择一个有足够整卡的节点

            """ Placement """
            if select_flag:  # 如果找到合适的整卡节点
                allocate_gpus = alloc_node.allocate_gpu(gpu_request, job)  # 分配指定数量的整卡GPU
                job["nodes"].append({alloc_node.node_name: allocate_gpus})  # 记录分配结果
                continue  # 继续分配下一个worker
            else:
                return False  # 无法分配，返回失败
        return True  # 所有worker都成功分配，返回成功

    # 碎卡抢占
    def gpu_share_select(self, job):
        job_gpu_num = job["gpu_request"]  # 获取作业请求的GPU份额（小于1.0）

        # 筛选可行节点，模拟调度器Filter阶段
        frag_gpus = []  # 用于存储可分配的碎片GPU信息
        min_gpu = 1.0  # 初始化最小剩余碎片大小为1.0（即整卡）
        for node in self.vc.node_list:  # 遍历所有节点
            for i in range(node.num_gpus):  # 遍历该节点的每个GPU
                galloc = node.node_galloc[i]  # 获取该GPU当前已分配的份额（0~1.0之间）
                if 0 < galloc < 1.0 - job_gpu_num:  # 如果该GPU已被部分占用，且剩余空间足够容纳当前作业
                    if 1.0 - galloc < min_gpu:  # 如果当前GPU的剩余碎片更小（更紧凑）
                        frag_gpus = [[node, i, 1.0 - galloc]]  # 更新候选列表（只保留最小碎片）
                        min_gpu = 1.0 - galloc  # 更新最小碎片大小

        # 寻找最优节点，模拟调度器Score阶段
        if len(frag_gpus) == 0:  # 如果没有找到合适的碎片GPU
            return False, None, None  # 返回失败
        node, gpu = frag_gpus[0][0], frag_gpus[0][1]  # 取第一个（即碎片最小的）作为分配目标
        return True, node, gpu  # 返回成功及分配的节点和GPU索引

    # 整卡抢占
    def gpu_select(self, job):
        job_gpu_num = int(max(job["gpu_request"], 1))  # 确保至少请求1张整卡

        # 筛选可行节点，模拟调度器Filter阶段
        avail_node_list = []  # 存储满足GPU数量要求的节点
        min_gpu = 16  # 初始化最小空闲GPU数（假设单节点最多16卡）
        for node in self.vc.node_list:  # 遍历所有节点
            free_gpus = node.free_gpus  # 获取该节点当前空闲的整卡数量
            if job_gpu_num <= free_gpus:  # 如果空闲GPU数满足作业需求
                if free_gpus < min_gpu:  # 如果该节点空闲GPU更少（更紧凑）
                    avail_node_list = [node]  # 重置候选列表，只保留当前更优节点
                    min_gpu = free_gpus  # 更新最小空闲GPU数

        # 寻找最优节点，模拟调度器Score阶段
        if len(avail_node_list) == 0:  # 如果没有节点满足整卡需求
            return False, None  # 返回失败
        node = avail_node_list[0]  # 取第一个（即空闲GPU最少的）节点
        return True, node  # 返回成功及选中的节点
