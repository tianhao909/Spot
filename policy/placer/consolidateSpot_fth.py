class ConsolidateSpotPlacement:
    def __init__(self, vc):
        self.name = "consolidate_spot"  # 策略名称
        self.vc = vc  # 关联的虚拟集群（Virtual Cluster）对象

    # 整卡正向调度
    def consolidate_select(self, job_gpu_num, job_type):
        scheduler_score_dict = self.vc.scheduler_score_dict(job_gpu_num, job_type)  # 获取各节点的调度评分字典
        if len(scheduler_score_dict) == 0:  # 若无可调度节点
            return False, None  # 返回失败
        if self.vc.eviction_score is None:  # 若无驱逐评分（即不考虑抢占风险）
            nodes = sorted(scheduler_score_dict.keys(), key=lambda x: scheduler_score_dict[x], reverse=False)  # 按调度分升序排序（分数越低越优先）
        elif job_type == "Spot":  # 若是Spot任务
            nodes = sorted(scheduler_score_dict.keys(), key=lambda x: (scheduler_score_dict[x], -self.vc.eviction_score[x]), reverse=False)  # 先按调度分升序，再按驱逐分降序（驱逐风险越低越优先）
        else:  # 非Spot任务（如Guaranteed）
            nodes = sorted(scheduler_score_dict.keys(), key=lambda x: (scheduler_score_dict[x], self.vc.eviction_score[x]), reverse=False)  # 先按调度分升序，再按驱逐分升序（驱逐风险越高越优先？此处逻辑可能需确认）
        return True, self.vc.get_node(nodes[0])  # 返回成功及最优节点

    # 碎卡正向调度
    def gpu_share_select(self, job_gpu_num):
        frag_gpus = self.vc.frag_gpu_dict(job_gpu_num=job_gpu_num)  # 获取满足碎卡需求的可用GPU碎片字典，键为(节点, GPU ID)，值为可用份额
        for k, v in frag_gpus.items():  # 遍历碎片
            if v >= job_gpu_num:  # 若该碎片份额足够
                return True, k[0], k[1]  # 返回成功、节点对象、GPU ID
        return False, None, None  # 无足够碎片，返回失败

    def place(self, job):
        gpu_request = job["gpu_request"]  # 获取任务请求的GPU数量（可能为小数）
        job_type = job["type"]  # 获取任务类型（如"Spot"或"Guaranteed"）

        while len(job["nodes"]) < job["worker_num"]:  # 循环直到分配完所有worker所需节点
            if gpu_request < 1.0:  # 若请求的是碎卡（小于1整卡）
                share_flag, alloc_node, alloc_gpu = self.gpu_share_select(gpu_request)  # 尝试碎卡调度
                if share_flag:  # 若成功
                    assert alloc_node.allocate_share_gpu(alloc_gpu, job)  # 在节点上分配共享GPU资源
                    job["nodes"].append({alloc_node.node_name: [alloc_gpu]})  # 记录分配结果
                    continue  # 继续分配下一个worker

            gpu_request = int(max(job["gpu_request"], 1))  # 碎卡或整卡均按至少1整卡处理（向上取整）
            select_flag, alloc_node = self.consolidate_select(gpu_request, job_type)  # 尝试整卡调度

            """ Placement """
            if select_flag:  # 若整卡调度成功
                allocate_gpus = alloc_node.allocate_gpu(gpu_request, job)  # 在节点上分配整卡GPU
                job["nodes"].append({alloc_node.node_name: allocate_gpus})  # 记录分配结果
                continue  # 继续分配下一个worker
            else:  # 无可用整卡资源
                return False  # 调度失败
        return True  # 所有worker分配成功

    # 整卡抢占
    def select_with_preemption(self, job_gpu_num):
        guar_avail_nodes = self.vc.avail_node_list_with_preemption(job_gpu_num=job_gpu_num)  # 获取通过抢占可满足需求的节点列表
        if len(guar_avail_nodes) == 0:  # 若无可抢占节点
            return False, None  # 返回失败
        if self.vc.eviction_score == None:  # 若无驱逐评分
            nodes = sorted(guar_avail_nodes, key=lambda x: x.free_gpus, reverse=False)  # 按空闲GPU数升序（碎片更少的优先？）
        else:  # 有驱逐评分
            nodes = sorted(guar_avail_nodes, key=lambda x: [x.free_gpus, self.vc.eviction_score[x.node_name]], reverse=False)  # 先按空闲GPU数升序，再按驱逐分升序
        return True, nodes[0]  # 返回成功及最优节点

    # 碎卡抢占
    def gpu_share_select_with_preemption(self, job_gpu_num):
        guar_frag_gpus = self.vc.frag_gpu_dict_with_preemption(job_gpu_num=job_gpu_num)  # 获取通过抢占可获得的碎卡资源字典
        for k, v in guar_frag_gpus.items():  # 遍历
            if v >= job_gpu_num:  # 若份额足够
                return True, k[0], k[1]  # 返回成功、节点、GPU ID
        return False, None, None  # 无足够资源

    def place_with_preemption(self, job):
        gpu_request = job["gpu_request"]  # 获取GPU请求量

        if gpu_request < 1.0:  # 碎卡请求
            share_flag, alloc_node, alloc_gpu = self.gpu_share_select_with_preemption(gpu_request)  # 尝试碎卡抢占
            if share_flag:  # 若成功
                preempt_spots = alloc_node.select_preempt_spots(alloc_gpu, job["gpu_request"])  # 获取需抢占的已有任务位置
                for spot in preempt_spots:  # 释放被抢占资源
                    self.vc.release_resource(spot)
                assert alloc_node.allocate_share_gpu(alloc_gpu, job)  # 分配碎卡
                job["nodes"].append({alloc_node.node_name: [alloc_gpu]})  # 记录分配
                return True, preempt_spots  # 返回成功及被抢占任务列表

        gpu_request = int(max(job["gpu_request"], 1))  # 整卡请求（至少1）
        select_flag, alloc_nodes = self.select_with_preemption(gpu_request)  # 注意：此处变量名应为alloc_node（单数），但后续当作列表处理，可能存在bug

        if select_flag:
            preempt_spots = []
            for alloc_node in alloc_nodes:  # 若alloc_nodes是单个节点，此处会报错；应为单个节点
                alloc_gpus, node_preempt_spots = alloc_node.select_gpus_with_preemption(gpu_request)  # 选择GPU及需抢占的任务
                for spot in node_preempt_spots:  # 修正：应释放node_preempt_spots，而非preempt_spots（原代码此处有误）
                    self.vc.release_resource(spot)
                assert alloc_node.allocate_gpus_with_preemption(alloc_gpus, job)  # 分配GPU
                job["nodes"].append({alloc_node.node_name: alloc_gpus})  # 记录
                preempt_spots.extend(node_preempt_spots)  # 修正：应扩展node_preempt_spots
            return True, preempt_spots

        return False, None  # 无法抢占，返回失败

    # spot 调度预览，回答该vc最多还可以提供多少有保障的Spot容器
    def preview_spot(self, job, max_num=1):
        gpu_request = job["gpu_request"]  # 获取单个worker的GPU请求量
        limit = min(max_num, job["worker_num"])  # 最多预览的worker数量

        count = 0  # 可分配的worker计数
        if gpu_request < 1.0:  # 碎卡情况
            frag_gpus = self.vc.frag_gpu_dict(job_gpu_num=gpu_request)  # 获取当前可用碎卡
            for k, v in frag_gpus.items():
                if v >= gpu_request:
                    count += v // gpu_request  # 累加可分配数量（向下取整）
                    if count >= limit:
                        break

        for node in self.vc.node_list:  # 遍历所有节点，考虑整卡资源
            free = node.free_gpus  # 节点空闲整卡数
            if free >= gpu_request:  # 若空闲卡数满足单个请求
                if gpu_request >= 1.0:  # 整卡请求
                    count += free // gpu_request  # 每卡支持1个worker
                else:  # 碎卡请求：每整卡可切分为 1/gpu_request 个份额
                    count += (1 // gpu_request) * free  # 注意：1//gpu_request在gpu_request<1时为0，此处应为 int(1 / gpu_request) 或使用 math.floor
                if count >= limit:
                    break

        return min(count, limit)  # 返回不超过limit的可分配数量
