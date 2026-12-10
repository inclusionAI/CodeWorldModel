<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Code World Model 2.0 总览：多种 Proxy、动作驱动的分支、可调粒度、环绕视角、主体与相机控制、游戏 Proxy，均由 Invoker-Render 渲染">
</p>

<h1 align="center">Code World Model 2.0: Towards Infinite Controllable Video Generation</h1>

<p align="center">
  <b>Invoker-Render</b>：以 Proxy 为条件的视频渲染模型，同时支持离线创作与实时流式生成
</p>

<p align="center">
  Ruoyu Wang<sup>1,2,*</sup> · Hao Zhong<sup>1,3,*</sup> · Yanming Yang<sup>1,2,*</sup> · Jiahao Tian<sup>1,2,*</sup> · Lin Liu<sup>1,*,†</sup><br>
  Biao Gong<sup>1</sup> · Guoshan Lu<sup>1</sup> · Yiding Tian<sup>1</sup> · Chunhua Shen<sup>3,‡</sup> · Zhenzhong Lan<sup>1,2,‡</sup> · Chi Zhang<sup>2,‡</sup>
</p>

<p align="center">
  <sup>1</sup>Inclusion AI, Ant Group &nbsp; <sup>2</sup>西湖大学 &nbsp; <sup>3</sup>浙江大学<br>
  <sub><sup>*</sup>共同一作 &nbsp; <sup>†</sup>项目负责人 &nbsp; <sup>‡</sup>通讯作者</sub>
</p>

<p align="center">
  <a href="https://www.inclusion-ai.org/CodeWorldModel/"><img src="assets/badges/homepage.svg" height="28" alt="主页：inclusion-ai.org"></a>
  <a href="https://arxiv.org/abs/2611.22925"><img src="assets/badges/arxiv.svg" height="28" alt="arXiv：2611.22925"></a>
  <a href="https://huggingface.co/inclusionAI/invoker-render-1.0"><img src="assets/badges/hugging-face.svg" height="28" alt="Hugging Face：Invoker-Render 1.0"></a>
  <a href="docs/INFERENCE.md"><img src="assets/badges/docs.svg" height="28" alt="文档：部署指南"></a>
</p>

<p align="center">
  <a href="#亮点">亮点</a> ·
  <a href="#演示">演示</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#文档">文档</a> ·
  <a href="#引用">引用</a> ·
  <a href="README.md">English</a>
</p>

---

Code World Model 2.0 把世界状态交给上游引擎维护，把渲染交给视频模型。连接两者的是**视觉 Proxy**：一段只含结构的视频，规定相机路径、场景布局和物体运动，外观留给渲染器。

**Invoker-Render** 就是这个渲染器，输入是结构 Proxy、一张外观参考图和文本。本仓库是其中**因果四步流式模型**的推理代码，基于 **MiniMax-H3**、**SGLang** 和 **SGLang-Omni**。方法、训练数据和完整评测见技术报告。

> **论文：** [arXiv:2611.22925](https://arxiv.org/abs/2611.22925)。仓库内也保留了一份 [PDF](docs/CodeWorldModel2.pdf)。

## 亮点

- **无限时长流式生成，画面不跳变。** 每一块只读取固定的外观锚点和有界的近期历史窗口，Proxy 帧输入多久就能生成多久。下面的赛车演示是一段连续生成的 30 分钟视频。
- **粗细 Proxy 都能用，运行时再选。** 同一个模型接受语义图、稀疏 3D 框、主体掩码、带明暗的几何体，以及框加骨架，粒度不限。
- **每块四步。** 流式模型用 Progressive Forcing 训练，这套分阶段的训练方法见技术报告。
- **领先近期的流式渲染方法。** 在 140 条留出序列上，四个评测维度都排第一。整体 Elo 为 1232.0，SolarRenderer (Causal) 为 1135.3，StreamRender-H3 为 940.2，Streaming CWM 为 692.4。
- **可直接部署。** 提供跑在八张 GPU 上的 WebSocket 会话服务、文件客户端和交互式浏览器客户端。

## 演示

每段视频都把输入的 Proxy 以小窗叠在画面上：小窗决定镜头和物体怎么动，材质和光影由模型生成。

仓库内提供的场景和游戏适配器用于流式服务的测试与校验。宣传演示中使用的完整游戏工程和游戏资源不在本仓库开源。

**长时间流式生成**

<p align="center">
  <a href="https://www.bilibili.com/video/BV1A3sP6UEXm/"><img src="assets/demo/long-horizon-30min.gif" width="640" alt="30 分钟赛车生成中的六段片段，左上角是线框 Proxy 小窗，右下角是时间戳"></a>
  <br>
  <em>由粗粒度赛车 Proxy（左上角小窗）驱动、一镜到底连续生成的 30 分钟视频，中间没有切镜或重置。这里是六段各两秒的片段，时间戳标出它在整段中的位置。完整的 30 分钟视频见 <a href="https://www.bilibili.com/video/BV1A3sP6UEXm/">B 站</a>。</em>
</p>

**交互式驾驶**

<p align="center">
  <img src="assets/demo/interactive-driving.gif" width="640" alt="Invoker-Render 渲染的白色赛车，左下角是低模 Proxy 小窗，右下角是手柄实拍">
  <br>
  <em>手柄操控的一次会话：手柄（右下角小窗）控制低模 Proxy（左下角小窗）转向，渲染出的赛车同步转向。白车、前方两辆车和黄昏赛道全程保持一致。</em>
</p>

**相机控制**

同一个场景、同一张首帧、同一段事件，只换相机路线。左边是路线 A，右边是路线 B，各自带对应的 Proxy 小窗。

<p align="center">
  <img src="assets/demo/camera-coastal-tunnel.gif" width="800" alt="海岸公路穿隧道，两条相机路线并排">
  <br>
  <em>海岸隧道。A：无人机贴在车后一起穿过隧道，出洞后拉高。B：车进隧道时镜头升起越过山头，在出口上方等车钻出来再跟上。</em>
</p>

<p align="center">
  <img src="assets/demo/camera-rocket-launch.gif" width="800" alt="火箭发射，两条相机路线并排">
  <br>
  <em>火箭发射。A：地面固定机位，仰头跟拍并逐渐推近。B：无人机从低空靠近发射塔，随火箭一起爬升，最后越过塔顶看向海岸。</em>
</p>

<p align="center">
  <img src="assets/demo/camera-grand-prix.gif" width="800" alt="方程式赛车发卡弯超车，两条相机路线并排">
  <br>
  <em>发卡弯超车。A：赛控楼顶的转播机位摇镜变焦，跟拍两车并排入弯。B：FPV 穿越机从楼顶俯冲到赛道，贴在超车赛车后上方全程跟随。</em>
</p>

预览是降采样后的片段，以 6 FPS 播放，源视频信息见 [`assets/demo/metadata.json`](assets/demo/metadata.json)。播放帧率不是模型生成速度。30 分钟赛车演示使用参考引导质量策略生成，默认服务不启用该策略。

## 发布状态

- [x] 推理代码：流式推理运行时、会话服务、文件客户端和浏览器客户端
- [x] [部署指南](docs/INFERENCE.md)
- [x] [Hugging Face 模型权重](https://huggingface.co/inclusionAI/invoker-render-1.0)
- [x] [主页](https://www.inclusion-ai.org/CodeWorldModel/)
- [x] [arXiv 技术报告](https://arxiv.org/abs/2611.22925)（[仓库内 PDF](docs/CodeWorldModel2.pdf)）
- [ ] 训练方法与数据

未勾选的条目尚未发布。模型权重托管在 Hugging Face，本仓库不包含模型权重和准备好的 bundle。

## 快速开始

**环境要求：** Linux、Python 3.11 或 3.12、NVIDIA CUDA。推理使用单机八张 ≥96 GiB GPU（如 H200 / B200，实测峰值约 86–93 GiB/卡）。项目没有独立的 lockfile，请按[环境指南](docs/INFERENCE.md#environment)准备环境，然后在仓库根目录检查：

```bash
PY=/path/to/serving-env/bin/python
"$PY" invoker_render.py check-env
```

**1. 下载模型。** 推理需要三个 Hugging Face 发布，合计约 216 GB：Invoker-Render DiT、MiniMax-H3 Ref2VA 的文本编码器与 VAE、StreamRender-H3 的因果解码器（以及可选的 TAE proxy 编码器）。请先在 MiniMax-H3 和 StreamRender-H3 页面接受 MiniMax H3 Community License。各文件的用途见[下载模型](docs/INFERENCE.md#download-the-models)。

```bash
MODELS=/assets
hf download inclusionAI/invoker-render-1.0 --local-dir "$MODELS/invoker-render-1.0" \
  --include 'config.json' --include 'diffusion_pytorch_model*'
hf download MiniMaxAI/MiniMax-H3 --local-dir "$MODELS/MiniMax-H3" \
  --include 'Ref2VA/model_index.json' --include 'Ref2VA/text_encoder/*' \
  --include 'Ref2VA/processor/*' --include 'Ref2VA/video_vae/*'
hf download Efficient-Large-Model/StreamRender-H3 --local-dir "$MODELS/StreamRender-H3" \
  --include 'causal_decoder/*' --include 'configs/runtime.json' \
  --include 'tae/*' --include 'LICENSE*' --include 'NOTICE'
```

**2. 准备 bundle。** 这一步检查下载是否完整，并写出一个指向这些文件的小配置目录，不复制权重。输出目录必须尚不存在。

```bash
BUNDLE=/assets/invoker-render/bundle

"$PY" invoker_render.py prepare \
  --weights "$MODELS/invoker-render-1.0" \
  --h3 "$MODELS/MiniMax-H3/Ref2VA" \
  --streamrender "$MODELS/StreamRender-H3" \
  --output "$BUNDLE"
```

**3. 启动流式服务。** 服务监听本机回环地址，会话入口为 `/v1/session`。

```bash
"$PY" invoker_render.py serve --model-path "$BUNDLE" --port 18860
```

**4. 用文件渲染视频。** 在第二个终端运行。

```bash
"$PY" invoker_render.py infer \
  --model-path "$BUNDLE" \
  --uri ws://127.0.0.1:18860/v1/session \
  --first-image /inputs/first.png \
  --proxy-video /inputs/proxy.mkv \
  --seed 42 --output-dir /outputs/invoker-render-001
```

首图为 1344×768 的 RGB 图像（非 RGBA）。Proxy 视频为 448×256、24 FPS（编码前由运行时最近邻放大至 1344×768），帧数为 `17*N+5`，不少于 39 帧。Prompt 默认使用训练时的[固定 system prompt](src/sglang/projects/minimax_h3/configs/system_prompt.txt)。输出目录必须是新的，运行成功后写出 `video.mp4` 和 `inference.json`。

**5. 打开浏览器客户端（可选）。** 它复用已经启动的服务。先启动 `web-adapter` 并等待 `http://127.0.0.1:18861/health` 就绪，再在另一终端启动 `web`：

```bash
"$PY" invoker_render.py web-adapter \
  --model-path "$BUNDLE" \
  --native-uri ws://127.0.0.1:18860/v1/session --port 18861

"$PY" invoker_render.py web \
  --backend http://127.0.0.1:18861 --port 18862 --incremental-proxy
```

打开 `http://127.0.0.1:18862/`，选一张与场景匹配的首图。

## 文档

| 任务 | 文档 |
| --- | --- |
| 配置依赖与 CUDA | [环境要求](docs/INFERENCE.md#environment) |
| 下载与准备模型 | [下载模型](docs/INFERENCE.md#download-the-models) · [模型契约](docs/INFERENCE.md#model-contract) · [Bundle 准备](docs/INFERENCE.md#prepare-a-bundle) |
| 使用流式 API 与文件客户端 | [服务与文件推理](docs/INFERENCE.md#serve-and-run-files) |
| 使用浏览器客户端 | [浏览器部署](docs/INFERENCE.md#browser-client) · [客户端说明](src/sglang/projects/minimax_h3/web/playable/README.md) |
| 检查耗时与完成记录 | [输出检查](docs/INFERENCE.md#timing-and-output-verification) |

```text
invoker_render.py                           命令行：prepare、serve、infer、web-adapter、web、check-env
docs/                                       部署文档
src/sglang/python/sglang/multimodal_gen/    原生推理运行时
src/sglang/projects/minimax_h3/             模型适配、工具、配置、浏览器客户端和随仓库提供的框架
```

## 引用

如果这项工作对你有帮助，请引用：

```bibtex
@misc{wang2026codeworldmodel20,
  title         = {Code World Model 2.0: Towards Infinite Controllable Video Generation},
  author        = {Ruoyu Wang and Hao Zhong and Yanming Yang and Jiahao Tian and Lin Liu and Biao Gong and Guoshan Lu and Yiding Tian and Chunhua Shen and Zhenzhong Lan and Chi Zhang},
  year          = {2026},
  eprint        = {2611.22925},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.22925}
}
```

## 致谢与许可

Invoker-Render 基于以下模型和项目，感谢这些项目的作者。

- [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)：Invoker-Render 由 MiniMax-H3 微调而来。推理用其 Ref2VA 模型原有的视频 VAE 编码首图和 proxy，并使用其 Qwen 文本编码器。
- [StreamRender-H3](https://nvlabs.github.io/Sana/Sol-Engine/StreamRender-H3/)（[代码](https://github.com/NVlabs/Sana/tree/sol-engine/models/streamrender_h3)、[权重](https://huggingface.co/Efficient-Large-Model/StreamRender-H3)）：流式优化使用其因果 ViT 解码器解码，并可选用其发布的 TAE 编码 proxy。
- [TAEHV](https://github.com/madebyollin/taehv)：上述 TAE 采用的轻量自编码器结构。
- [SGLang](src/sglang/)、[SGLang-Omni](src/sglang/projects/minimax_h3/frameworks/sglang-omni/)，以及[第三方声明](THIRD_PARTY_NOTICES.md)中列出的其他随仓库提供的开源组件。

本仓库自有代码以 [Apache License 2.0](LICENSE) 发布。随仓库提供的第三方组件保留各自的许可，其中包括 Apache-2.0 和 CC BY-NC 4.0（非商业）条款，以各组件目录内的许可文件为准。模型权重单独分发并适用各自条款：MiniMax-H3 与 StreamRender-H3 适用 MiniMax H3 Community License Agreement，Invoker-Render 以其模型页说明为准。使用或再分发前请阅读[法律说明](LEGAL.md)。
