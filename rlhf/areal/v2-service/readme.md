# AReaL V2：微服务化与权重更新

我对AReaL的兴趣，最早来自一个很具体的困惑：训练框架里已经有`TrainController`、`RolloutController`和一套调度器，为什么还要在V2里再把训练、推理、Agent、权重更新拆成独立进程，甚至专门写一套gateway/router/data_proxy？读`areal/v2/`的时候，这个问题反复出现，因为从"能跑通一条PPO流水线"的角度看，V1并没有坏掉，默认路径也仍然是V1。可当我顺着`areal/trainer/rl_trainer.py`里的`_version`分派和`GatewayTrainController`的启动流程往下读，才慢慢意识到V2要解决的不是"训练循环写得不够好"，而是**一个引擎对象的边界与一个服务的边界不一致**：V1里引擎是进程内对象，生命周期、通信方式和故障域都绑在训练驱动进程上；一旦训练、推理、Agent和权重更新要独立部署、独立伸缩、独立演化，这层对象边界就无法直接对外提供稳定接口。

我已经写过一篇[AReaL Code Walk Through](../code-walk-through_CN.md)，那篇从示例出发把V1的rollout、训练、权重同步和Ray启动串了一遍；横向上，[16个开源RL框架的异步训练基础设施调研](../../async-rl-training-landscape/readme.md)比较过各框架的编排、准入、权重回传与旧数据一致性；[RL系统深思：深入理解权重更新机制](../../sys-design/readme-1.md)讲的是通用的权重更新设计。**这篇只做一件事**：沿V2的源码，把"一组分布式rank如何被折叠成一个逻辑引擎"以及"V2的weight_update如何把控制面和数据面拆开"讲清楚。异步准入、staleness与软暂停的算法与握手细节展开于[《AReaL的staleness、软暂停与解耦损失》](../async-admission/readme.md)。

我会按下面四条线走：

1. 先解释V1"一个进程持有一个引擎对象"的模型在什么阶段成立、到了什么阶段开始不够用，以及V2在演进上处于哪一步；
2. 拆开六种角色进程，看controller、guard、router、gateway、data_proxy、worker各自持有什么状态，为什么推理服务没有worker、权重更新只有gateway；
3. 沿一次`train_batch`和一次推理请求，看数据如何穿过gateway、router、data_proxy和worker，最后落到rank上的引擎对象；
4. 重点看权重更新：从V1的rank-0星形广播，走到V2的传输计划与awex/disk/colocate数据面，以及基线里新增、默认关闭的AdamW增量传输分支；最后回到`_version`，把V1/V2共存的边界钉死。

## 从"一个进程持有一个引擎对象"到服务边界

### 引擎对象的价值与代价

在V1里，一个训练后端（FSDP2或Megatron）对外是一个`TrainEngine`对象，一个推理后端（SGLang或vLLM）对外是一个`InferenceEngine`对象。这两个抽象定义在[`areal/api/engine_api.py`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/engine_api.py#L32)和[同文件L551](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/engine_api.py#L551)，它们的实现类是`FSDPEngine`、`MegatronEngine`、`RemoteSGLangEngine`和`RemotevLLMEngine`。**引擎对象的契约是"像我本地的一个对象那样调用"**：`train_batch`做前向、反向和优化器步进，`compute_logp`做一次前向，`update_weights`把参数推到推理侧；调用者不需要知道背后是几个进程、几维并行。

这个契约在两种部署形态下落地。SPMD模式下，每个rank进程各自构造一个引擎对象，进程内直接跑；单控制器模式下，驱动进程里的[`TrainController`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/controller/train_controller.py#L197)持有一组worker地址，把一次方法调用拆成RPC发给每个worker，再把结果聚合回来。**[`RolloutController`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/controller/rollout_controller.py#L77)做的是对称的事**：拉起推理worker，派发rollout任务，并维护权重版本。

这套对象模型已经比"所有东西塞进一个进程"前进了一大步：V1的单控制器模式已经有RPC、有独立的worker进程、有回调服务器。但它仍然把**控制逻辑、调度决策、引擎句柄和生命周期**放在同一个训练驱动进程的Python对象图里。具体来说，有三个地方会卡住：

第一，**谁持有生命周期**。在V1里，引擎和控制器活的时长由训练脚本决定，训练开始就拉起、训练结束就销毁；没有"先启动一个推理服务，稍后再注册一个模型"这种运行期增删。V2的`areal inf run`和`areal inf register/deregister`支持的是另一套时序：服务先活着，模型可以后挂上来，训练进程不必同时是推理进程的宿主。

第二，**谁持有地址与鉴权**。V1的控制器是一个Python对象，调用方必须运行在同一进程里，或者能拿到它的RPC地址；没有统一的`api_key → 后端`路由，也没有面向外部客户端的HTTP入口。V2把"找谁"和"带什么凭证"抽成了router里的注册表与gateway上的鉴权，调用方拿到的只是一个gateway地址和`api_key`。

第三，**谁承担跨服务的协议**。V1里训练侧和推理侧的接口是Python方法，权重同步靠回调和NCCL广播；V2要让训练worker、推理server（及其data_proxy）、Agent worker和独立的权重更新gateway协作，接口就必须变成跨语言、跨主机可达的HTTP/JSON和显式的数据面协议。V2直接复用V1基础设施：它的[`guard`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/guard/__main__.py#L7)直接复用V1的`areal.infra.rpc.guard`，序列化复用`areal.infra.rpc.serialization`，`StalenessManager`和`WorkflowExecutor`来自`areal.infra`，权重更新里的SGLang server仍然由V2的`launch_server`拉起。**V2的演进位置是"在V1的基础设施之上，把角色之间的边界从对象调用改成服务边界"**，而不是重写引擎。

把这几层代价放到一张表里，会更容易看出V1与V2不是"新"与"旧"的关系，而是两种不同的责任划分：

| 维度 | V1：控制器对象 + 引擎对象 | V2：HTTP微服务 |
| --- | --- | --- |
| 调用边界 | 进程内方法，或控制器RPC | gateway上的HTTP端点 + `api_key` |
| 地址与路由 | 控制器持有worker列表，轮询选worker | router维护注册表与健康状态，gateway查路由后转发 |
| 生命周期 | 训练脚本拉起/销毁引擎与worker | scheduler建guard，guard按需fork各角色；服务可独立运行 |
| 请求协议 | Python方法参数，RTensor句柄 | HTTP/JSON信封 + 序列化值 + RTensor |
| 权重同步 | rank 0向推理引擎做NCCL广播，或写盘 | 独立weight_update gateway做握手，worker内awex按计划点对点传输 |
| 状态归属 | 会话/轨迹在workflow与引擎进程内 | data_proxy持有会话与轨迹，worker可按会话配对 |
| 默认开关值 | `_version="v1"`（当前默认） | `_version="v2"`（SGLang启动器与`areal` CLI已只有V2实现） |

关于最后一行，我在读代码前也有误解，以为V2还处在"实验可选"的状态。实际核对下来，**V2的控制器是否被实例化确实由`_version`决定、默认仍是`v1`，但V2代码已经进入了与`_version`无关的默认路径**：所有SGLang server都由`areal.v2.inference_service.sglang.launch_server`启动（[`cli_args.py:2319`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L2319)）；agent guard默认命令是`python -m areal.v2.agent_service.guard`（[`cli_args.py:2414`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L2414)）；全包唯一的console script是`areal = "areal.v2.cli.main:cli"`（[`pyproject.toml:191-192`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/pyproject.toml#L191-L192)）。这三条与`_version`无关，后文会专门收束。

### V2要回答的驱动问题

把上面的边界问题收窄，就得到这篇要回答的三个问题：**一组rank需要哪些角色进程，才能对外表现得像一个逻辑引擎？一次请求从gateway到worker再回来，状态在每一层如何被切开？权重更新既然不走HTTP，控制面与数据面又在哪里分工？**

先给一个我自己的定义：**逻辑引擎**指的是，调用方拿到的不是一组进程或一组rank，而是一个地址加一个凭证（训练服务是gateway地址加`api_key`，推理服务是gateway地址加模型/session key），以及一套与V1控制器同名的方法。调用方调用`train_batch`、`prepare_batch`、`set_version`时，不需要知道背后有多少rank、怎么切DP/TP/PP/CP/EP。这个定义会贯穿全文，因为V2里所有"看起来像额外进程"的设计，最后都要回到它：要么是在维持这个逻辑引擎的可用性，要么是在把它的某部分状态放到正确的位置。

## 六种角色与四种折叠方式

### 角色×服务矩阵

V2目录下共有165个Python文件、24,595行（按基线commit `f289b989`逐文件`wc -l`统计，含`areal/v2/__init__.py`的1行）。四个服务加一个CLI的规模分布，能看出重心在哪里：

| 子目录 | `.py`文件数 | 行数 | 在V2里的位置 |
| --- | ---: | ---: | --- |
| `inference_service/` | 38 | 8,156 | 推理侧模型层：把一批SGLang/vLLM server折叠成一个推理端点 |
| `weight_update/` | 20 | 5,725 | 训练↔推理权重同步：控制面gateway + 数据面adapter |
| `cli/` | 47 | 4,074 | `areal`命令行：服务运维与训练驱动派发 |
| `training_service/` | 31 | 3,853 | 训练侧：把每个rank包成HTTP server，折叠成一个逻辑`TrainEngine` |
| `agent_service/` | 28 | 2,786 | 多轮Agent会话层：会话亲和 + Worker/DataProxy配对 |
| 顶层`__init__.py` | 1 | 1 | 只有SPDX头，不做eager re-export |
| **合计** | **165** | **24,595** | |

六种角色并不是每个服务都用满。按`git ls-tree`和`__main__.py`逐个核对后，矩阵如下：

| 角色 | 训练服务 | 推理服务 | Agent服务 | 权重更新 |
| --- | --- | --- | --- | --- |
| controller | ✅ 进程内编排 | ✅ 进程内编排 | ✅ 进程内编排 | ✅ 内嵌类，无`__main__` |
| guard | ✅ | ✅ | ✅ | ❌ |
| router | ✅ `api_key → data_proxy` | ✅ 会话/模型路由 | ✅ 会话亲和 | ❌ |
| gateway | ✅ | ✅ | ✅（含WS与OpenAI桥） | ✅ |
| data_proxy | ✅ 5D分发与聚合 | ✅ 会话、tokenizer、reward | ✅ 会话历史 | ❌ |
| worker | ✅ 每rank一个引擎 | ❌ 由SGLang/vLLM server顶替 | ✅ 持有一个`AgentRunnable` | ❌ |

这张表里的几个"❌"由服务语义决定：推理服务的计算进程是外部的SGLang/vLLM server，`inference_service/`下确实没有`worker/`目录（`git ls-tree`返回0个文件）；权重更新不服务在线请求，只在`connect`时做一次握手、之后每次更新向两侧worker扇出，因此没有router和data_proxy；它也不拥有计算进程，真正收发张量的是训练/推理服务各自的worker，所以没有worker。反过来，guard在三个需要拉起多进程的服务里都出现，因为"在哪台机器上起进程、起在哪个端口"是共同问题。V2一共16个`__main__.py`（15个服务入口 + 1个CLI入口），controller是唯一没有`__main__.py`的角色，因为它根本不是被`python -m`拉起的独立进程。

### 各角色持有什么

**controller**是编排者，不是网络服务。训练与推理controller用asyncio写，Agent controller是同步实现加一个健康监控线程，权重更新controller最薄，只是一个用`subprocess.Popen`拉起gateway的启动器。它们共同的动作是：向scheduler申请guard，再经guard的`/alloc_ports`和`/fork`把其余角色拉起来，然后在进程内持有这些角色的地址，向它们发HTTP请求。

**guard**是每节点/每rank的进程管理器。它来自V1的[`areal/infra/rpc/guard/app.py`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/rpc/guard/app.py#L270)，提供`/alloc_ports`（L270）、`/fork`（L345）、`/set_env`（L575）、`/kill_forked_worker`（L474）等端点；V2的三个`guard/`包都是对它的薄封装。训练服务一个rank一个guard，`/fork`出的worker继承guard的GPU环境；`/set_env`写进的NCCL变量也是靠这种继承传给worker的。

**router**是注册表与路由决策。三个带router的服务里，router职责各不相同：训练router维护`api_key → data_proxy`的映射并定期探活，推理router在会话、模型、worker、group四个内存注册表之间做决策，Agent router做会话亲和（新会话轮询分配，之后一直返回同一个data_proxy地址）。**router只回答地址，不转发流量**。

**gateway**是公开入口和鉴权层。它接收请求，向router查目标地址，再把请求转发到data_proxy；训练服务的转发逻辑很直白，[`_forward_post`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/gateway/app.py#L29)先`query_router`，再`forward_request`。Agent gateway额外提供WebSocket和`/v1/responses`、`/v1/chat/completions`两个OpenAI兼容桥。推理gateway还保留SSE流式透传。

**data_proxy**是状态与分发层，也是三个带data_proxy的服务里差异最大的一层：训练服务用它按5D并行拓扑分发张量并合并结果；推理服务用它管会话、tokenizer代理、reward回调和轨迹导出；Agent服务用它保存每会话历史，并与一个worker一对一配对。

**worker**是计算进程。训练worker每个rank一个，内部持有`TrainEngine`；Agent worker加载一个`AgentRunnable`，每个`POST /run`是一轮，实例可以跨会话保留状态；推理没有独立worker包，server进程直接由`inference_service/sglang/`或`vllm/`拉起。

### 三种启动时序与一个例外

同样是"把角色拉起来"，四个服务的启动顺序并不一样，因为它们对"谁先就绪"的依赖不同。下面这张表把源码里的实际顺序压缩出来：

| 服务 | 启动风格 | 关键顺序 | 源码位置 |
| --- | --- | --- | --- |
| 训练 | 严格串行 | guard→NCCL环境→worker→engine建组/初始化→router→data_proxy→gateway→注册`api_key` | [`controller.py:173-411`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/controller/controller.py#L173-L411) |
| 推理 | 部分并行 | guard→（router‖推理server）→（data_proxy‖gateway） | [`controller.py:332-520`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L332-L520) |
| Agent | 同步、成对 | guard→router→Worker+DataProxy对→gateway→健康监控线程 | [`controller.py:120-194`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/agent_service/controller/controller.py#L120-L194) |
| 权重更新 | 无scheduler | 直接`subprocess.Popen`起一个gateway并轮询`/health` | [`controller.py:41-75`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/controller/controller.py#L41-L75) |

训练服务为什么必须串行，原因不在"保守"，而在拓扑发现的时序：data_proxy启动后要调用每个worker的`/topology`来发现DP/TP/CP/EP维度，而该端点读取的是已经初始化过的引擎属性；如果data_proxy和engine并行起，拓扑发现会拿到未就绪的引擎，静默降级成单卡拓扑。推理服务没有这个依赖：router不依赖推理server，data_proxy依赖的是server地址，gateway依赖的是router地址，于是可以拆成两组并行。

再看一段训练服务启动代码，它把"一个逻辑引擎"的搭建过程写得非常直白：

```python
# areal/v2/training_service/controller/controller.py:173-195
            # ==============================================================
            # Step 0: Create world_size guards via scheduler (one per GPU rank)
            # ==============================================================
            if len(cfg.scheduling_spec) != 1:
                raise ValueError(
                    "GatewayTrainController (controller v2) requires exactly "
                    "one scheduling_spec. Legacy 2-spec worker/engine layouts "
                    "are only supported by TrainController (controller v1)."
                )

            guard_spec = SchedulingSpec(**asdict(cfg.scheduling_spec[0]))
            guard_spec.cmd = "python -m areal.v2.training_service.guard"

            guard_role = f"{role}{self._GUARD_SUFFIX}"
            guard_job = Job(
                replicas=world_size,
                tasks=[guard_spec],
                scheduling_strategy=cfg.scheduling_strategy,
                role=guard_role,
            )
            await asyncio.to_thread(self.scheduler.create_workers, job=guard_job)
```

这段代码首先拒绝了V1的"2-spec worker/engine布局"，要求V2只接受一个`scheduling_spec`，这是两代控制器在资源描述上的第一处分叉；随后它用`scheduler.create_workers`一次申请`world_size`个guard，每个guard对应一个rank。**从这里开始，并行组的物理边界（哪些GPU、哪些节点）由scheduler和guard接管，controller只记地址**。等guard就绪，controller向guard 0申请一个端口作NCCL rendezvous，把`RANK/LOCAL_RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT`写进每个guard环境，再让每个guard各fork一个训练worker（[`controller.py:244-271`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/controller/controller.py#L244-L271)）。接着是真正把引擎建起来的三步：

```python
# areal/v2/training_service/controller/controller.py:282-324（压缩省略了列表推导）
            await asyncio.gather(
                *[
                    self._create_engine_on_worker(
                        worker_addr=addr,
                        engine_class=engine_class,
                        init_args=[],
                        init_kwargs={"config": self.config},
                    )
                    for addr in self._worker_addrs
                ]
            )
            ...
            await asyncio.gather(
                *[
                    self._call_worker_engine_endpoint(
                        addr, "/create_process_group", args=[],
                        kwargs={"parallel_strategy": self._parallel_strategy},
                        timeout=self.config.setup_timeout,
                    )
                    for addr in self._worker_addrs
                ]
            )
            await asyncio.gather(
                *[
                    self._call_worker_engine_endpoint(
                        addr, "/initialize", args=[],
                        kwargs={"addr": kwargs.get("addr"), "ft_spec": ft_spec},
                        timeout=self.config.setup_timeout,
                    )
                    for addr in self._worker_addrs
                ]
            )
```

这三步分别是"在每个worker里构造一个引擎对象""让所有引擎一起建NCCL进程组""初始化引擎"。注意它们之间是`await`串行的：`create_process_group`和`initialize`都是集合操作，任何一步在某个rank上失败都会让整个组停在原地，所以`asyncio.gather`只是让HTTP请求并发发出，整段逻辑仍然必须等全部返回。**这与V1在SPMD模式下一个rank构造一个引擎没有本质区别，区别只在于：引擎的构造与初始化被放到了独立进程，由HTTP端点远程触发**。

训练服务的worker进程里，最关键的设计是"Flask可以多线程，但引擎只能单线程"：

```python
# areal/v2/training_service/worker/app.py:83-94
def _submit_to_engine_thread(
    func_name: str, func: Callable, *args: Any, **kwargs: Any
) -> Any:
    global _engine_work_queue

    _init_engine_thread()
    if _engine_work_queue is None:
        raise RuntimeError("Engine work queue not initialized")

    future: Future = Future()
    _engine_work_queue.put((func, args, kwargs, future, func_name))
    return future.result()
```

所有引擎方法都经过这个函数投递到唯一一个`EngineWorker`线程（[`worker/app.py:32-80`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/worker/app.py#L32-L80)），用`Future`同步取回结果。Flask的请求线程可以并发处理HTTP，但落到CUDA/NCCL的调用是串行排队执行的；源码注释给的理由是NCCL兼容性。这里的代价也清楚：一条长训练步会占住引擎线程，其他引擎请求只能排队；但换来的是不需要在每个引擎方法里自己加锁，也不会出现两个CUDA流在同一个rank上竞争同一个进程组的诡异问题。

## 一次`train_batch`如何落到所有rank

controller、gateway、router、data_proxy、worker都就位之后，调用方看到的`GatewayTrainController`（[`controller.py:33`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/controller/controller.py#L33)）并不是`TrainController`的子类，而是一个名字和签名对齐的duck-type门面。它把`train_batch`、`forward_batch`、`eval_batch`、`save`、`load`、`set_version`等方法翻译成对gateway的HTTP请求（[`controller.py:676-717`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/controller/controller.py#L676-L717)）。调用链因此变成四跳：

<div align="center">
  <img src="./pics/train-batch-dispatch.svg" alt="AReaL V2训练服务一次train_batch在fsdp:d4t2拓扑下的HTTP扇出与组内NCCL广播" width="100%">
</div>

第一跳从driver到gateway，gateway用`extract_bearer_token`取出调用方的`api_key`，再拿它向router查`model_addr`（[`gateway/app.py:29-62`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/gateway/app.py#L29-L62)）。gateway自己不缓存worker表，也不理解5D并行，它只做鉴权、查路由和缓冲转发。第二跳的router是一个`ModelRegistry`（[`router/state.py:22`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/router/state.py#L22)）：`api_key`映射到data_proxy地址，后台按`poll_interval`探活，连续失败才标记不健康。第三跳才进入真正懂拓扑的data_proxy。

data_proxy里最关键的文件是`dispatcher.py`。它把"一次方法调用"分成两条路：参数里含张量时走`_tensor_dispatch`，按DP组切分后只给DP head发数据；不含张量时走`_scalar_fan_out`。两条路都要给**所有worker**发HTTP请求，非DP head拿到的是一个空信封：

```python
# areal/v2/training_service/data_proxy/dispatcher.py:197-219
    async def _scalar_fan_out(self, body: bytes) -> bytes:
        """POST to all workers; DP heads get *body*, non-heads get empty."""
        d = self._dispatcher
        if not d._topology.dp_heads:
            raise RuntimeError("No DP head available for scalar compute dispatch")

        dp_head_set = set(d._topology.dp_heads)
        empty = _empty_payload()

        addrs = [w.addr for w in d._topology.workers]
        tasks = [
            d._do_post(addr, self._path, body if i in dp_head_set else empty)
            for i, addr in enumerate(addrs)
        ]
        responses = await d._gather_validated(tasks, addrs)

        first_dp_head_idx = d._topology.dp_heads[0]
        return responses[first_dp_head_idx].content
```

空信封的内容定义在[`_empty_payload`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/data_proxy/dispatcher.py#L370-L378)，只有空的`args`和`kwargs`。为什么非DP head也要收到请求？因为worker端的计算路由带着`require_broadcast=True`，DP head拿到数据后要通过`broadcast_tensor_container`把数据广播给同组的TP/PP/CP rank，而那些rank必须进入端点才能参与NCCL集合通信。**这是"HTTP扇出"与"NCCL集合"两套通信模型拼接的地方**：在HTTP层看，8个rank都收到了请求；在NCCL层看，只有DP head有数据，其余rank靠广播拿到。

给一个可验算的例子。假设`actor.backend="fsdp:d4t2"`，即DP=4、TP=2，world_size=8：scheduler起8个guard，每个guard fork一个worker；按`mesh_shape=(dp=4, sp=1, tp=2)`（[`fsdp_utils/parallel.py:130-131`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/fsdp_utils/parallel.py#L130-L131)）和`dp_head = mp_group[0]`（[`fsdp_engine.py:366`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/fsdp_engine.py#L366)），data_proxy的`WorkerTopology`把8个worker分成4个DP组（`[0, 1]`、`[2, 3]`、`[4, 5]`、`[6, 7]`），DP head是`{0, 2, 4, 6}`，非DP head是`{1, 3, 5, 7}`。一条`train_batch`的入参是8条轨迹，dispatcher按每条轨迹的token数做贪心均衡分区，切成4份；4个DP head各收一份，4个非DP head收空信封。每个DP head在训练时把收到的分片经`context_and_model_parallel_group`广播给同组的TP rank（仅`0→1`、`2→3`、`4→5`、`6→7`组内通信），然后8个rank一起做一次前向/反向，各DP head把结果回给data_proxy，`_merge_tensors`按原轨迹下标恢复顺序。**从driver的角度，它只发了一次HTTP请求，拿回一个合并好的结果；从worker的角度，8个rank都参与了集合通信**。

## 推理服务与Agent服务：两种不同的折叠

### 推理服务：把server舰队折叠成`RolloutControllerV2`

推理服务要折叠的对象和训练服务不同：训练侧是一组rank，每个rank有一个引擎对象；推理侧是一组SGLang/vLLM server实例，每个实例内部还有TP/PP rank。`RolloutControllerV2`的类文档把这个定位写得很直接：

```python
# areal/v2/inference_service/controller/controller.py:65-78
class RolloutControllerV2:
    """Inference controller that routes everything through the gateway HTTP stack.

    This is a **parallel** implementation to ``RolloutController`` (NOT a
    subclass).  It is duck-type compatible: the trainer can use either one
    without code changes.

    All servers (inference backend, Router, Data Proxy, Gateway) are launched
    as worker sub-processes via the scheduler.  The controller talks to them
    directly over HTTP — no engine creation or RPC calls on workers.

    The inference backend is determined from ``config.backend``
    (``"sglang"`` and ``"vllm"`` are supported).
    """
```

这段代码里有两个值得记住的判断。第一，`RolloutControllerV2`是**平行实现**而不是`RolloutController`的子类，trainer靠duck-type切换；代价是两套控制器的`submit`/`wait`/`pause`/`set_version`等方法会平行维护，而不是共享一份实现。第二，推理服务**不在worker上创建引擎对象**，而是把SGLang/vLLM server本身当作计算进程；`RolloutControllerV2`只在driver进程里编排，通过HTTP和server说话。

启动顺序因此可以并行：`_async_initialize`先建guard（[`controller.py:332-381`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L332-L381)），然后**同时**fork router和推理server（[`:388-443`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L388-L443)），最后**同时**fork data_proxy和gateway（[`:448-520`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L448-L520)）。每个server配一个co-located的data_proxy（1:1），所以推理侧的data_proxy数量与server数量对齐；这解释了为什么推理服务不需要独立的worker角色：**SGLang/vLLM server就是worker，data_proxy只是它前面的会话与协议适配层**。

一次`/chat/completions`请求的路径是gateway→router→data_proxy→server。gateway的[`_forward_generation_request`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/gateway/app.py#L121-L176)负责区分流式（SSE透传）与非流式；router的[`/route`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/router/app.py#L304)按模型、session、api_key顺序匹配六条分支（源码注释标为Step A至E，其中Step C出现两次）；data_proxy的[`chat_completions`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/data_proxy/app.py#L618)把请求交给`ArealOpenAI`，再经`InfBridge.agenerate`打到server的`/generate`或`/v1/completions`。这里的`ArealOpenAI`仍来自`areal.experimental.openai`（[`data_proxy/app.py:22-30`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/data_proxy/app.py#L22-L30)），这是V2迁移还没收尾的证据之一；它不影响服务边界，但读import时容易误以为`experimental`是可选的。

推理侧还有一个训练侧没有的问题：权重更新时，正在生成的请求怎么办。V2的`InfBridge.agenerate`把"暂停、被中止、续生成"写成了一个循环：每次向server发请求前记录当前版本号；`stop_reason == "abort"`时保留已生成的token和logprob，回到循环顶部等`pause_state`解除，再用新版本号把剩余token数重发；每次生成的token都打上发起该段时的版本号。下面这段是循环中等待暂停解除、重发请求并累加结果的核心部分：

```python
# areal/v2/inference_service/inf_bridge.py:200-225
        for _attempt in range(self.max_resubmit_retries):
            # Wait while paused (weight update in progress)
            while await self.pause_state.is_paused():
                await asyncio.sleep(self.resubmit_wait)

            # Adjust max_new_tokens for already-generated tokens
            remaining = ori_max_new_tokens - len(accumulated_tokens)
            if remaining <= 0:
                stop_reason = "length"
                break

            # Patch the payload for this iteration (extend input, shrink budget)
            self.backend.patch_generation_request(
                http_req, req, accumulated_tokens, remaining,
            )

            data = await self._send_request(http_req)
            result = self.backend.parse_generation_response(data)

            accumulated_tokens.extend(result.output_tokens)
            accumulated_logprobs.extend(result.output_logprobs)
            accumulated_versions.extend([self._version] * len(result.output_tokens))
            stop_reason = cast(_StopReason, result.stop_reason)
```

这段循环之所以能工作，靠的是三层配合：data_proxy的`PauseState`（[`pause.py:29-42`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/data_proxy/pause.py#L29-L42)）让客户端知道当前处于权重更新窗口；server端在暂停时中止请求并返回`abort`；客户端把已经生成的token保留下来，下一轮把prompt延长、把`max_new_tokens`预算缩小。**一条轨迹因此可以横跨多个权重版本，而每个token都带着自己生成时的版本号**。这既让推理服务在权重更新期间不必等长序列自然结束，也为后文的解耦损失提供了逐token版本信息；暂停协议的状态机、SGLang/vLLM两种后端的差异、以及训练侧两阶段pause的时序见[async-admission](../async-admission/readme.md)，这里只需要记住：**推理服务的折叠不仅是路由问题，还包括"生成过程可以被权重更新打断并在新版本上续上"**。

### Agent服务：成对的Worker与DataProxy

Agent服务在结构上镜像推理服务，但多了一个约束：一个多轮会话的历史和它的执行体必须放在一起。它用[`_WorkerPair`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/agent_service/controller/controller.py#L54-L63)把Worker和DataProxy绑成一对：

```python
# areal/v2/agent_service/controller/controller.py:54-63
@dataclass
class _WorkerPair:
    pair_index: int
    guard_addr: str
    worker_host: str
    worker_port: int
    proxy_host: str
    proxy_port: int
    proxy_addr: str
    worker_addr: str
```

[`scale_up`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/agent_service/controller/controller.py#L231-L307)每循环一次先fork worker，拿到地址后立刻把它作为`--worker-addr`传给同一guard上的data_proxy（[`:246-276`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/agent_service/controller/controller.py#L246-L276)），再把proxy注册到router。伸缩的单位因此是"一对"，不是单个进程；`scale_down`会先摘router注册、等data_proxy的`active_sessions`归零，再杀进程。Agent controller还额外起一个[健康监控线程](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/agent_service/controller/controller.py#L540)，但源码里它只打warning，不重启也不摘除不健康的对；这是一个"只观测、不干预"的监控，不要把它当成故障转移。

Agent gateway有两条入口：WebSocket `/ws`走一套自定义帧协议（`protocol.py`里的`RequestFrame`/`ResponseFrame`/`EventFrame`，[`gateway/app.py:114`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/agent_service/gateway/app.py#L114)），HTTP `/v1/responses`和`/v1/chat/completions`走两个OpenAI兼容桥。DataProxy与Worker之间用一个显式标记header区分"结构化turn"与"原样透传"：

```python
# areal/v2/agent_service/worker/app.py:111-130（节选）
        if isinstance(response, StreamResponse):
            headers = {
                k: v
                for k, v in response.headers.items()
                if k.lower() not in ("content-length", "transfer-encoding", "connection")
            }
            # Mark the turn as raw-passthrough so the DataProxy relays it
            # verbatim regardless of its Content-Type.
            headers[PASSTHROUGH_HEADER] = "1"
            return StreamingResponse(
                response.body,
                status_code=response.status_code,
                headers=headers,
                media_type=response.headers.get("content-type"),
            )

        return {**asdict(response), "events": emitter.events}
```

标记常量`PASSTHROUGH_HEADER = "x-areal-passthrough"`定义在[`protocol.py:26`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/agent_service/protocol.py#L26)。结构化通道会解析`events`并重建对话历史，原样通道则逐字节转发、不写历史，依赖router的会话亲和把下一轮送到同一个Worker。**这里能看出Agent服务的折叠方式与推理服务不同**：推理服务折叠的是模型端点，Agent服务折叠的是"一次多轮会话"；前者要解决模型副本的负载均衡，后者要解决历史与执行体的一致性。

## 权重更新：控制面握手与数据面直连

### V1的星形广播及其边界

V1的权重同步有两条路：NCCL/XCCL广播和写盘。以FSDP的XCCL路径为例，`_init_weight_update_from_distributed`先为"训练rank 0 + 全部推理worker"建一个NCCL组，组大小是`gen_world_size + 1`，rank 0是发送源（[`fsdp_engine.py:1466-1526`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/fsdp_engine.py#L1466-L1526)）。真正更新时，rank 0先暂停生成，再逐个参数做`full_tensor`聚合、按`weight_chunked_mem_mb`（默认1024，[`io_struct.py:192`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/io_struct.py#L192)）攒桶，然后向推理侧广播：

```python
# areal/engine/fsdp_engine.py:1596-1624（节选）
    def _update_weights_from_distributed(self, meta: WeightUpdateMeta):
        """Broadcast parameters with single-pending-bucket pipelining."""
        ...
        main_rank = dist.get_rank() == 0
        if main_rank:
            self.rollout_engine.pause_generation()

        dist.barrier(group=self.cpu_group)

        weight_chunked_mem_size = meta.weight_chunked_mem_mb * 1024 * 1024
        broadcast_stream = None
        ...
```

这条路径的工程细节是扎实的：`weight_chunked_mem_mb`把显存峰值控制在桶大小量级；非rank 0的rank也要调用`_get_full_tensor`参与DTensor聚合；`RolloutCallback`用非阻塞POST避免NCCL集合通信死锁；每一桶完成才进入下一桶。但它的拓扑是**星形**：所有推理worker只从训练rank 0收数据，训练侧的其他rank只帮忙拼出完整张量后丢弃。这个模型有三个隐含前提：

1. 训练侧只需要一个发送源。只要推理侧的接收方能在一个NCCL组里按同样的顺序收广播，参数名和形状不需要对齐到"谁能从谁那里收什么"的粒度；发送方全都从rank 0拿。
2. 训练与推理的并行维度是静态的，且推理侧接收端能按广播顺序把参数装回自己的布局；权重更新不涉及"训练TP=4、推理TP=2时每个推理rank只收自己需要的切片"这种细粒度映射。
3. 拓扑和数据面由引擎自己持有，训练侧与推理侧通过控制器回调协调；没有一个独立的服务负责"谁和谁配对、世界大小是多少、rank怎么排"。

当训练和推理是两个独立部署的服务、推理侧可能有多个引擎实例、训练侧可能是任意TP/PP/EP组合时，这三个前提就都不再成立：rank 0的网卡成为带宽瓶颈；发送顺序与接收布局的对应关系需要一份真正的"传输计划"；权重更新的控制面（谁连谁、什么时候开始、版本号是多少）也需要从训练引擎里独立出来。V2的`weight_update`服务就是在这三点上做的拆分。

### 控制面：gateway只做握手与元数据中转

V2的`weight_update`只有gateway和controller，没有router、data_proxy、worker。它的gateway是一个FastAPI应用，端点数不多，但每个端点都对应握手或元数据的一步：

| 端点 | 作用 | 源码 |
| --- | --- | --- |
| `POST /connect` | 校验参数、收集双方并行元数据、建NCCL组、做存活性握手、注册pair | [`app.py:195-394`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L195-L394) |
| `POST /update_weights` | 按`PairInfo`把更新分派到colocate/disk/awex三条路径 | [`app.py:704-758`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L704-L758) |
| `POST /disconnect` | 断开pair并清理资源 | [`app.py:760`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L760) |
| `GET/PUT/DELETE /weight_meta/{pair}/{key}` | 两侧worker经gateway的内存KV交换元数据和IPC句柄 | [`app.py:778-810`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L778-L810) |

`connect`做的事情准确地说是"把两边的元数据折成一份可执行的rank布局"。它先向训练侧第一个worker和推理侧第一个worker各要一次`report_parallelism`，从推理URL的数量推出`num_engines`，再算出总世界大小（[`app.py:265-286`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L265-L286)）：

```python
# areal/v2/weight_update/gateway/app.py:278-286
        train_world_size = train_par["world_size"]
        infer_world_size = infer_par["world_size"]
        # Each inference URL is a separate DP replica.  The adapter
        # reports per-instance parallelism (e.g. TP size) but does not
        # know how many replicas exist, so we derive num_engines from the
        # URL list the controller gave us.
        num_engines = len(inference_urls)
        total_infer_ranks = infer_world_size * num_engines
        total_world_size = total_infer_ranks + train_world_size
```

这段注释把"一个URL是一个DP副本"这个契约讲清楚了：推理侧适配器只知道自己这个实例的TP/PP并行度，不知道外面有几个副本，因此副本数由controller传进来的URL列表决定。随后gateway向两侧全部worker收`report_weight_meta`，把训练侧元数据按参数名合并后放进KV store，再给每个worker下发`init_weights_update_group`。rank布局在[`app.py:347-369`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L347-L369)：

```python
# areal/v2/weight_update/gateway/app.py:347-369
        init_tasks = []
        for i, url in enumerate(inference_urls):
            init_tasks.append(
                _post(
                    session,
                    f"{url}/awex/init_weights_update_group",
                    init_timeout_s,
                    json_data={**init_payload_base, "transfer_rank": i},
                )
            )
        for i, url in enumerate(train_urls):
            init_tasks.append(
                _post(
                    session,
                    f"{url}/awex/init_weights_update_group",
                    init_timeout_s,
                    json_data={
                        **init_payload_base,
                        "transfer_rank": total_infer_ranks + i,
                    },
                )
            )
        await asyncio.gather(*init_tasks)
```

**推理占rank 0到`total_infer_ranks-1`，训练接在后面**。这个顺序与V1的星形广播恰好相反：V1里训练rank 0是发送源、推理侧是接收方，所以NCCL master在训练侧；V2里rank 0落在`inference[0]`，因此训练controller在`connect_engine`里专门去推理rank 0的guard上申请NCCL master端口（[`training_service/controller/controller.py:1108-1127`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/controller/controller.py#L1108-L1127)），注释写的是"awex assigns rank 0 to inference[0]"。握手最后一步是向全部worker发`batch_isend_irecv`做一次存活性确认，然后把`PairInfo`注册进进程内的`PairRegistry`（[`app.py:371-391`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L371-L391)）。

这些步骤处理的是控制面，**张量本身完全不经过gateway**。`update_weights`在分派后只向worker发一个带`version`的POST，然后等HTTP响应；真正的传输在worker内由awex库按计划完成：

```python
# areal/v2/weight_update/gateway/app.py:721-733
        try:
            if pair_info.colocate:
                await _colocate_transfer_weights(
                    pair_info, body.version, session, timeout_s
                )
            elif pair_info.mode == "disk":
                await _disk_transfer_weights(
                    pair_info, body.version, session, timeout_s
                )
            else:
                await _awex_transfer_weights(
                    pair_info, body.version, session, timeout_s
                )
```

awex路径的`_awex_transfer_weights`只有一句`asyncio.gather`把`/awex/update_weights`发给训练和推理两侧全部worker（[`app.py:602-618`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L602-L618)）。gateway因此无法观测传输进度，只能等两侧HTTP 200；这是为了绕开"权重张量走HTTP要经过两次拷贝和序列化"的带宽代价。把V1的星形广播和V2的Rank反转以及四条数据路径并排对照，整体结构如下：

<div align="center">
  <img src="./pics/v2-rank-topology-comparison.svg" alt="AReaL V1星形广播与V2权重更新Rank布局及四条数据路径对比" width="100%">
</div>

### 数据面：worker里的传输计划

真正把权重搬过GPU的是worker进程内被实例化的adapter。以训练侧FSDP为例，`AwexFSDPAdapter.init_weight_update_group`先向gateway的KV store取回双方元数据，再用`TransferPlanBuilder.build_local_transfer_plan`算出一份**只属于本rank的发送计划**（[`fsdp_adapter.py:130-181`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/awex/fsdp_adapter.py#L130-L181)）：

```python
# areal/v2/weight_update/awex/fsdp_adapter.py:144-163
        infer_meta, train_meta = fetch_kv_metadata(kv_store_url, pair_name)

        builder = TransferPlanBuilder(
            infer_world_size=infer_world_size,
            train_world_size=train_world_size,
            num_infer_engines=num_engines,
        )
        self._transfer_plan = builder.build_local_transfer_plan(
            infer_meta, train_meta, global_transfer_rank=transfer_rank
        )

        os.environ["TORCHELASTIC_USE_AGENT_STORE"] = str(False)
        self._weights_update_group = init_weights_update_group(
            master_address=master_addr,
            master_port=master_port,
            rank=transfer_rank,
            world_size=world_size,
            group_name=f"awex_{pair_name}",
            role="training",
        )
```

计划一旦建好就缓存在worker内存里，gateway不再持有它。执行时训练侧只发不收：

```python
# areal/v2/weight_update/awex/fsdp_adapter.py:194-207
        params = self.get_local_shard_parameters()
        send_ops, _, _ = nccl_build_send_ops(
            params,
            self._transfer_plan,
            self._weights_update_group,
            copy_rank=self._transfer_rank,
        )
        batch_send_recv(
            send_ops=send_ops,
            recv_ops=[],
            blocking=True,
            use_group=awex_wu_use_group(),
        )
        torch.distributed.barrier(group=self._weights_update_group_gloo)
```

推理侧`AwexSGLangAdapter`对称地只收不发，把收到的连续缓冲写回原始参数（[`sglang_adapter.py:440-469`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/awex/sglang_adapter.py#L440-L469)）：

```python
# areal/v2/weight_update/awex/sglang_adapter.py:452-469（节选）
        params = self.get_local_shard_parameters()
        recv_ops, non_contiguous_pairs, _ = nccl_build_recv_ops(
            params,
            self._transfer_plan,
            self._weights_update_group,
        )
        batch_send_recv(
            send_ops=[],
            recv_ops=recv_ops,
            blocking=True,
            use_group=awex_wu_use_group(),
        )

        for original, contiguous in non_contiguous_pairs:
            original.copy_(contiguous)

        current_platform.synchronize()
        dist.barrier(group=self._weights_update_group_gloo)
```

把这三段放在一起，V2权重更新从控制面握手、内存KV元数据交换到数据面NCCL P2P直连的完整时序如下（其中`AwexSGLangAdapter`会在`init_weights_update_group`内把引擎下标`transfer_rank=i`展开为`global_rank = i * per_engine_world + (pp_rank * tp_size + tp_rank)`，见[`sglang_adapter.py:391-392`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/awex/sglang_adapter.py#L391-L392)）：

<div align="center">
  <img src="./pics/weight-update-handshake.svg" alt="AReaL V2权重更新控制面握手、KV元数据交换与数据面NCCL P2P直连时序" width="100%">
</div>

这里有一个容易忽略的细节：rank布局、方向、计划都依赖两侧adapter对**参数名的统一**。FSDP侧会把Qwen-VL的参数名映射到HF命名，Megatron侧用`all_gather_param`＋`convert_to_hf`，SGLang侧把融合的`qkv_proj`/`gate_up_proj`/`experts.w13_weight`等拆成HF逐张量名。只有三处都收敛到HF规范命名，`TransferPlanBuilder`按`{name: meta}`匹配时才不会错位。另外，FSDP适配器只支持发送（没有colocate/offload实现），Megatron适配器实现了colocate和显存腾挪，SGLang适配器实现了接收与colocate；各路径的启用条件见下表。

### 四条数据路径的分工

`update_weights`实际有四条路径，触发条件与约束如下：

| 路径 | 触发条件 | 数据怎么走 | 关键约束 |
| --- | --- | --- | --- |
| awex（分离部署） | `mode="awex"`，`colocate=False`，非LoRA | 训练worker与推理server按计划做NCCL P2P | 两侧参数名对齐；LoRA在connect时直接400拒绝 |
| awex + DTE delta（opt-in） | `enable_delta_weight_update=True`，且满足Megatron+SGLang+separation+v2+awex+非LoRA等一整套前置条件 | 默认发稠密张量；满足条件时训练侧用AdamW反演算出变化元素掩码，只发稀疏增量，失败回退稠密 | 外部`dte`包；需要`ppo_n_minibatches=1`；约束最多，默认不启用 |
| disk | `mode="disk"`，或LoRA | 训练worker把HF checkpoint写到共享盘，推理server从盘加载 | LoRA必须走disk；`save_path`必须是绝对路径；非LoRA会调`update_weights_from_disk`且`abort_all_requests=True` |
| colocate | `colocate=True` | 训练侧把CUDA IPC句柄hex后PUT到gateway KV，推理侧取回并应用；权重本身同卡共享 | 默认训练controller不传该标志；当前适配器里只有Megatron+SGLang这条组合完整实现 |

LoRA为什么必须走disk，代码里给了两处相互印证的说明。训练侧[`rl_trainer.py:424-447`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L424-L447)在V2分支里按`use_lora`选`WeightUpdateMeta.from_disk`或`from_awex`；gateway在awex模式下遇到`use_lora=True`直接返回400，注释解释根因是PEFT会把训练侧权重暴露成`base_model.model.*.{base_layer,lora_A,lora_B}.weight`，与推理侧HF名对不上，与其在init阶段炸出难懂的`TransferPlanBuilder` key-mismatch，不如在入口快速失败（[`gateway/app.py:246-260`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L246-L260)）。disk路径还专门实现了LoRA版本滑窗：按`lora_keep_versions`卸载过期adapter，避免SGLang每步累积一个adapter导致显存泄漏（[`gateway/app.py:643-687`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/gateway/app.py#L643-L687)）。`rl_trainer.py`里这个窗口取的是`max_head_offpolicyness + 2`（[`rl_trainer.py:439-444`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L439-L444)），于是权重保留策略与staleness预算在这里对上了。

在基线`f289b989`里，`awex/delta_config.py`与`awex/delta_detect.py`已经落地，`awex/megatron_adapter.py`和`awex/sglang_adapter.py`均包含separation delta分支。它默认关闭，且有一串很硬的前置条件：

```python
# areal/utils/dte.py:28-40（节选）
    topology = _enum_value(config.rollout.scheduling_strategy.type)
    if topology != "separation":
        raise ValueError(
            "actor.enable_delta_weight_update=true is currently supported only "
            "with rollout scheduling strategy 'separation', "
            f"got {topology!r}"
        )
    delta_method = config.actor.weight_update_delta_method
    if delta_method != "adamw":
        raise ValueError("actor.weight_update_delta_method must be 'adamw'")
```

后面还要求`actor.backend='megatron:*'`、`rollout.backend='sglang:*'`、两侧`_version='v2'`、`weight_update_mode='awex'`、`use_lora=False`（[`dte.py:42-71`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/dte.py#L42-L71)）。满足后，它给worker环境写入`DTE_SEPARATION_WEIGHT_UPDATE=1`、`DTE_DELTA_TRANSFER=1`、`DTE_DELTA_ANCHOR_INTERVAL`和`DTE_STREAMING_RECONSTRUCT=1`（[`dte.py:73-96`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/dte.py#L73-L96)），adapter在`init_weight_update_group`时校验世界大小必须是2的幂（注：[`delta_config.py:45`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/awex/delta_config.py#L45)的报错文案仍写着`awex==0.8.0`，而[`pyproject.toml:124`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/pyproject.toml#L124)实际锁定`awex==0.8.1`）、加载`dte`包，并在执行时由训练侧判断"本步能否做AdamW反演"；训练侧把`0/1`的决策经gloo做`MIN` all-reduce，推理侧据此选择稀疏增量接收或稠密回退（[`sglang_adapter.py:471-505`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/weight_update/awex/sglang_adapter.py#L471-L505)）。`delta_detect.py`的做法是从优化器仍在显存里的`exp_avg`/`exp_avg_sq`反推更新前权重，再与当前权重逐元素比对生成变化掩码；优化器状态不满足（例如bf16动量、非解耦AdamW、首步、无法重构）时返回`None`，训练侧整步回退稠密。本文仅做静态读码，未运行外部`dte`包与GPU实验，因此不对该路径的数值正确性或性能下结论；目前它是一条默认关闭、前置条件严格的opt-in增量分支。

## `_version`：V1与V2共存的边界

读V2最容易踩的坑，是把两个都叫`_version`的东西混在一起。`config._version`是字符串，决定用哪套控制器；引擎和控制器上的`self._version`是整数，是模型权重版本号，用于staleness和rollout数据的新鲜度。两者的定义和用途完全无关：

| 符号 | 类型与默认值 | 定义/使用位置 | 语义 |
| --- | --- | --- | --- |
| `config._version` | `str = "v1"` | [`cli_args.py:1450-1456`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1450-L1456)（Train）、[`:2692-2698`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L2692-L2698)（Inference） | 选V1/V2控制器 |
| `self._version` | `int = 0` | 引擎与控制器；例如[`training_service/controller/controller.py:809-825`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/controller/controller.py#L809-L825)、[`inference_service/controller/controller.py:1162-1196`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L1162-L1196) | 权重版本号；每次更新加1，用于给token打版本戳、计算staleness |

在V2的控制器里，`set_version`做的是一件跨服务广播：`RolloutControllerV2.set_version`先把本地的`self._version`改掉，再通过`_async_data_proxy_post(addr, "/set_version", ...)`发给每个data_proxy（[`controller.py:1162-1191`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L1162-L1191)）；data_proxy收到后把版本写进`app.state.version`，同时传给`InfBridge`（[`data_proxy/app.py:533-545`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/data_proxy/app.py#L533-L545)）。训练侧则在`_update_weights_and_publish_version`里按顺序做：`actor.update_weights`→`actor.set_version`→`critic`/`rollout`/`eval_rollout`的`set_version`（[`rl_trainer.py:596-607`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L596-L607)）。训练主循环里版本号取`global_step + 1`，并写进`WeightUpdateMeta.with_version`（[`rl_trainer.py:1015-1018`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L1015-L1018)）。**版本号是训练→推理的单一事实来源：它既决定这次权重更新写到哪个版本，也决定后续rollout数据带什么版本戳，以及`StalenessManager`的容量预算。**

真正决定V1/V2分派的是`as_controller`。全仓引擎层的分派点共12处，一子类一处：FSDP的五个算法子类在[`fsdp_engine.py:2333-2479`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/fsdp_engine.py#L2333-L2479)，Megatron的五个在[`megatron_engine.py:3314-3460`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/megatron_engine.py#L3314-L3460)，推理侧两个分别在[`sglang_remote.py:741-749`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/sglang_remote.py#L741-L749)和[`vllm_remote.py:546-552`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/vllm_remote.py#L546-L552)。训练侧还有一个例外：推理控制器在`_init_rollout`里绕过`as_controller`，直接判`config._version == "v2"`并实例化`RolloutControllerV2`（[`rl_trainer.py:1485-1491`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L1485-L1491)），这也是`rl_trainer.py`要在模块级导入它的原因。标准形状可以看FSDP的PPO Actor：

```python
# areal/engine/fsdp_engine.py:2332-2345
    @classmethod
    def as_controller(cls, config: PPOActorConfig, scheduler: Scheduler):
        if config._version == "v2":
            from areal.trainer.ppo.actor import PPOActorControllerV2

            return PPOActorControllerV2(
                train_engine=cls,
                config=config,
                scheduler=scheduler,
            )

        from areal.trainer.ppo.actor import PPOActorController

        return PPOActorController(train_engine=cls, config=config, scheduler=scheduler)
```

`sglang_remote.py`的推理分派完全同形，只是返回`RolloutControllerV2`或`RolloutController`。这里有两个容易写错的事实。第一，**分派发生在构造控制器时，不在`import areal.engine.fsdp_engine`时**；两个引擎文件对`areal.v2`和`areal.trainer`的引用都在函数体内，所以单独import引擎不会加载V2。第二，**V2的类加载时机并不对称**：`import areal.trainer`会经[`rl_trainer.py:67-69`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L67-L69)加载`v2.inference_service`；训练侧的五个算法模块则在模块级无条件导入`v2.training_service`（[`ppo/actor.py:55`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L55)、[`ppo/critic.py:21`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/critic.py#L21)、[`sft/lm_engine.py:14`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/sft/lm_engine.py#L14)、[`dpo/dpo_engine.py:16`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/dpo/dpo_engine.py#L16)、[`rw/rw_engine.py:14`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rw/rw_engine.py#L14)），所以首次构造任一训练控制器时，哪怕`_version="v1"`，`training_service`也会被加载。**这就是"V2是trainer层硬依赖、但不是engine层硬依赖"的准确含义**：单独导入引擎模块不会触发V2加载，而导入trainer层或构造任一训练控制器时V2会随之加载。

除了`_version`，还有三条与分派无关的默认入口：SGLang启动器（`cli_args.py:2319`）、agent guard默认命令（`cli_args.py:2414`）、`areal` CLI（`pyproject.toml:191-192`）。此外，`areal/v2/weight_update/awex/`里的适配器会在需要时反向访问V1引擎的内部结构（例如FSDP的`world_mesh`、Megatron的`_duplicated_param_names`），所以V2与V1在包级依赖上是双向的：trainer依赖V2控制器，V2的权重适配器又依赖V1引擎的内部契约。**共存不是"V1和V2各写一份互不相干"，而是两代代码沿着`as_controller`、`_version`、共享infra和权重adapter这几条接缝互相咬合。**

最后补一个运维入口的边界。`areal` CLI的console script虽然指向V2，但三个命令族的形态完全不同：`areal inf`和`areal agent`是本地守护进程管理器，直接spawn`python -m areal.v2.{inference,agent}_service.*`并写状态到`~/.areal/`；`areal train run`只是一个薄派发器，把`module.path:func`导入后在当前进程里调用：

```python
# areal/v2/cli/training/commands/run.py:34-54（节选）
def do_run(config_path: Path, driver_spec: str, overrides: list[str]) -> int:
    if ":" not in driver_spec:
        raise click.UsageError(
            f"--driver must be in 'module.path:func' form, got: {driver_spec!r}"
        )
    mod_path, func_name = driver_spec.split(":", 1)
    module = importlib.import_module(mod_path)
    fn = getattr(module, func_name)
    argv = ["--config", str(config_path.resolve()), *overrides]
    result = fn(argv)
    if isinstance(result, int):
        return result
    return 0
```

这段逻辑说明，**CLI不经过任何controller**，`areal train run`也不会改变训练控制器是`v1`还是`v2`的事实；真正决定控制器的是YAML里的`actor._version`与`rollout._version`。`areal inf`/`areal agent`则绕开controller，直接用`spawn_process`和HTTP与守护进程通信。读V2时把这三条路径分开，才不会把"CLI是V2"误读成"默认训练已经由V2微服务执行"。

## 验证范围

本文所有源码链接均固定至[inclusionAI/AReaL](https://github.com/inclusionAI/AReaL)的commit `f289b989bc5d1930d5c6d592d335e2ffaf8c2f01`，行号与目录统计均按该提交静态核对。分析范围限于源码静读，未在GPU集群上启动完整V2栈，也未运行外部`awex`（[`pyproject.toml:124`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/pyproject.toml#L124)锁定`awex==0.8.1`）或仓外可选包`dte`；因此运行期时序、权重更新吞吐以及DTE增量路径的数值精度均未实测。此外，`colocate`路径在gateway层与Megatron/SGLang适配器中均有实现，但默认的`GatewayTrainController.connect_engine`只接受`awex`或`disk`（[`training_service/controller/controller.py:1087-1091`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/training_service/controller/controller.py#L1087-L1091)）。

延伸阅读：V1全貌见[`rlhf/areal/code-walk-through_CN.md`](../code-walk-through_CN.md)；异步RL横向比较见[`rlhf/async-rl-training-landscape/readme.md`](../../async-rl-training-landscape/readme.md)；通用权重更新机制见[`rlhf/sys-design/readme-1.md`](../../sys-design/readme-1.md)；训练框架横评见[`rlhf/training-backend-landscape/readme.md`](../../training-backend-landscape/readme.md)；[《AReaL的staleness、软暂停与解耦损失》](../async-admission/readme.md)展开版本号与暂停握手，[Awex权重交换专稿](../../awex-weight-exchange/readme.md)展开零冗余传输本身。

如果读完只记一句话，我会选这句：**V2没有发明新的训练算法，它改变的是引擎对象的"所有权边界"：rank组归guard和worker，路由与鉴权归router/gateway，会话与分发归data_proxy，而权重更新的控制面与数据面被一分为二，分别落在weight_update gateway和worker内的awex plan上。**
