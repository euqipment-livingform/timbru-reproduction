# Timbru 课程复现

本项目复现 2025 年 Luca A. Lanzendörfer、Kyle Fearne、Florian Grötschla 和 Roger Wattenhofer 的 Timbru 音乐水印方法。使用冻结的 Stable Audio Open VAE 和 LAION-CLAP，在单段音频的 VAE 隐空间优化残差，再用固定正交探针恢复 16 位水印。论文发表于 NeurIPS 2025 AI for Music Workshop。[发表页](https://openreview.net/forum?id=LR79dNF5Qv) · [arXiv v1](https://arxiv.org/abs/2510.01968v1)

课程实现以 arXiv v1 的方法为依据，使用 Mel 感知损失和四种训练条件。MP3、AAC 和 DAC 转码纳入评估。默认每段音频长 10 秒，按四项固定监测的平均 BER 选检查点，平局时比较 Mel 损失。下文提供 10 段基础对照、5×5 探针实验和 10×10 扩展的复现步骤。

[模型下载与校验](#weights) · [100 组实验数据](results/timbru_10x10_metrics.csv) · [七项平均 BER 热力图](figures/timbru_10x10_selected_checkpoint_ber.png) · [首次监测零误码步数](figures/timbru_10x10_first_zero_ber_step.png)

## 1. 克隆及创建运行环境

准备 Git、Conda 和 Bash。首次使用 Conda 可安装 Miniforge，完成后重新打开终端。参考设备为 Linux x86-64、NVIDIA A800 80GB 与兼容 CUDA 12.1 的驱动。预留约 10 GB 磁盘空间给依赖、权重、音频和输出。[Miniforge](https://github.com/conda-forge/miniforge) · [参考运行环境](results/reference_environment.json)

在终端执行以下命令。

```bash
git clone https://github.com/euqipment-livingform/timbru-reproduction.git Timbru
cd Timbru

conda create -y -n timbru-release --override-channels -c conda-forge \
  python=3.10.12 ffmpeg=9.0.2 libsndfile=1.2.2 pip
conda activate timbru-release

python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
ffmpeg -hide_banner -encoders | awk '$2=="libmp3lame" || $2=="aac" {print}'
```

最后一条应列出 MP3 的 `libmp3lame` 与 `aac`。环境安装通常需要十几到几十分钟，取决于下载速度。[PyTorch 版本说明](https://pytorch.org/get-started/previous-versions/)

<a id="weights"></a>

## 2. 准备模型

以下两种方式任选一种。获取和使用模型须遵守各上游许可，包括 [Stable Audio Open 访问及许可条件](https://huggingface.co/stabilityai/stable-audio-open-1.0)。

### 方式 A　课程验收离线包

[百度网盘下载 Timbru_model_assets_20261229.tar.gz](https://pan.baidu.com/s/1azn0n2WRtOjlvVgUWxoNeA)（约 3.1 GiB）。提取码见提交给助教的邮件。将压缩包放在仓库根目录，在该目录运行以下 Linux 命令。解压会写入同名模型文件，已有完整模型的用户可以只运行最后一条校验命令。

```bash
(
set -e
archive=Timbru_model_assets_20261229.tar.gz
echo "05f4e1d084e12432fcdb5113f914e9664c92de6b1ff29cb643cf69ac66dd15b0  $archive" | sha256sum -c -
tar --exclude='._*' -xzf "$archive"
sha256sum -c manifests/model-files.sha256
)
```

确认 16 个文件均校验通过后，直接进入第 3 节。离线包只包含模型及配套文件，音频数据另行准备。

### 方式 B　从上游下载

先在 Hugging Face 登录，并在 Stable Audio Open 页面完成访问授权。创建一个只读 Token，在 `huggingface-cli login` 提示时输入。以下命令按确定的提交下载约 3.8 GB 文件，最后核对 16 项 SHA-256。联网电脑可完成下载，再把生成的 `models/`、`roberta-base/`、`bert-base-uncased/` 和 `facebook/` 复制到离线运行电脑的仓库根目录。[Stable Audio Open 授权页](https://huggingface.co/stabilityai/stable-audio-open-1.0)

```bash
huggingface-cli login
(
set -e
mkdir -p models
huggingface-cli download stabilityai/stable-audio-open-1.0 \
  vae/config.json vae/diffusion_pytorch_model.safetensors \
  --revision f21265c1e2710b3bd2386596943f0007f55f802e \
  --local-dir models/stable-audio-open-1.0
huggingface-cli download lukewys/laion_clap music_audioset_epoch_15_esc_90.14.pt \
  --revision b3708341862f581175dba5c356a4ebf74a9b6651 --local-dir models
wavmark_file=step59000_snr39.99_pesq4.35_BERP_none0.30_mean1.81_std1.81.model.pkl
huggingface-cli download M4869/WavMark "$wavmark_file" \
  --revision 0ad3c7b74f641bddb61f6b85cdf2de0d93a5bfef --local-dir models
mv "models/$wavmark_file" models/wavmark.pkl
curl --fail --location --retry 3 \
  https://github.com/descriptinc/descript-audio-codec/releases/download/0.0.1/weights.pth \
  --output models/dac_44khz_8kbps.pth.part
mv models/dac_44khz_8kbps.pth.part models/dac_44khz_8kbps.pth
huggingface-cli download FacebookAI/roberta-base \
  config.json model.safetensors vocab.json merges.txt tokenizer_config.json \
  --revision e2da8e2f811d1448a5b465c236feacd80ffbac7b --local-dir roberta-base
huggingface-cli download google-bert/bert-base-uncased config.json tokenizer_config.json vocab.txt \
  --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --local-dir bert-base-uncased
huggingface-cli download facebook/bart-base config.json merges.txt vocab.json \
  --revision aadd2ab0ae0c8268c7c9693540e9904811f36177 --local-dir facebook/bart-base
sha256sum -c manifests/model-files.sha256
)
```

CLAP 初始化会用到 RoBERTa 和两个 tokenizer 目录。校验通过后，可用离线方式加载。同一配置下，环境和编解码器版本的差异仍可能影响数值。所有第三方资产按其上游条款使用。

## 3. 准备固定音频片段

[课程清单](manifests/course.json)记录 5 首开发曲目和 10 首测试曲目。每行包含数据目录下的相对路径、起始帧、采样率、目标 ID 和原 WAV 的 SHA-256。运行时按这些字段取片段，克隆目录可以任意选择。

先下载单样本 smoke test 所需的一首歌。脚本从 MUSDB18-HQ 官方 ZIP 按范围读取，通常需要几十秒到几分钟。正式评估前去掉 `--phase smoke`，即可补齐全部 15 首混音 WAV，解压后约 600 MiB。[MUSDB18-HQ 官方发布](https://zenodo.org/records/3338373)

```bash
python -m scripts.download_musdb_subset --manifest manifests/course.json --phase smoke
```

如果网络代理拦截范围请求，从官方发布页下载 `musdb18hq.zip` 后使用本地提取命令。把 `/path/to/` 换成下载文件的目录。ZIP 约 22.7 GB。已有完整的解压数据可直接将 `train/` 和 `test/` 放进 `data/MUSDB18-HQ/`。运行时会校验清单指定的源文件。

```bash
python -m scripts.download_musdb_subset --manifest manifests/course.json --phase smoke \
  --archive /path/to/musdb18hq.zip
```

## 4. 跑通单样本

先运行标准库测试。随后在空闲显卡上运行真实 smoke test。示例使用物理 GPU 0，按机器情况替换 `CUDA_VISIBLE_DEVICES` 的值。配置中的 `cuda:0` 表示该进程可见的第一张卡。

```bash
python -m unittest discover -s tests -q
CUDA_VISIBLE_DEVICES=0 python -m scripts.run_experiment \
  --phase smoke --manifest manifests/course.json --run-dir outputs/smoke-01
```

测试通常在数秒内完成，真实 smoke test 在参考设备上约需 2–5 分钟。验收时检查 `status.json` 为 `SUCCEEDED`，`data_check.json` 的 `checked_files` 为 1，并确认两种方法各有 7 条评分记录、`execution_error_count` 为 0。`independent_decode.json` 保存单独解码输出。50 步 smoke test 用于确认流程与接口。

```bash
cat outputs/smoke-01/status.json outputs/smoke-01/data_check.json
cat outputs/smoke-01/summary/by_method.csv
```

## 5. 复现正式结果

### 10 段音乐与 WavMark 基础对照

使用下列命令补齐混音文件并运行。A800 上历史用时约 75 分钟。运行目录需要是新目录，完成后检查状态和两张汇总表。参考结果每种方法有 70 条评分记录且执行错误数为 0。

```bash
python -m scripts.download_musdb_subset --manifest manifests/course.json
CUDA_VISIBLE_DEVICES=0 python -m scripts.run_experiment \
  --phase eval --manifest manifests/course.json --run-dir outputs/eval-01
cat outputs/eval-01/status.json outputs/eval-01/summary/by_method.csv
```

参考平均 BER 为 Timbru **15.98%**、WavMark **15.18%**。七项包括原音频、加噪、裁剪、重采样、MP3、AAC、DAC。WavMark 无法返回消息时，按实验协议记 0.5 BER。逐项和逐样本数据见 [按处理汇总](results/baseline_by_attack.csv) 和 [逐样本记录](results/baseline_trials.csv)。

### 探针初始化实验（5×5 与 10×10）

[完整结果](results/timbru_10x10_metrics.csv)覆盖 10 段音乐和种子 42–51，每组执行 3,000 步。七项平均 BER 取自四项监测选出的检查点。首次四项监测同时零误码的步数为空，表示预算内未观测到达标。100 组中 52 组达标，达标组和未达标组的七项平均 BER 分别为 12.91% 和 17.43%。该比较限于同一条目标消息及所选片段。

五首开发曲目共用目标 ID `1010001110110001`，种子为 42–46。每组优化 3000 步。运行下面的 Bash 块会逐首执行，在 A800 上约需 5–6 小时。每首完成后产生 `comparison.csv` 与 `curves.csv`，分别包含 5 行结果与 155 行监测记录。全部成功时共 25 组。

如需补跑 10×10 扩展，把 `mode=reference` 改为 `mode=expansion`。它只补原五首的种子 47–51 和新增五首的种子 42–51，共 75 组，预计 15–18 小时。新增五首来自同一数据清单的测试曲目，按 [固定曲目表](manifests/probe-expansion.tsv) 执行。扩展结果与已验收的 25 组合并后可制成 10×10 图。

```bash
(
set -e
mode=reference
export CUDA_VISIBLE_DEVICES=0
mkdir -p outputs
batch="$(mktemp -d "$PWD/outputs/probes-${mode}.XXXXXX")"
printf '批次目录 %s\n' "$batch"
{
  read -r header
  while IFS=$'\t' read -r group song; do
    if [[ "$mode" == reference ]]; then
      [[ "$group" == original ]] || continue
      seeds=(42 43 44 45 46)
    elif [[ "$group" == original ]]; then
      seeds=(47 48 49 50 51)
    else
      seeds=(42 43 44 45 46 47 48 49 50 51)
    fi
    python -m scripts.run_experiment --phase dev --manifest manifests/course.json \
      --sample-id "$song" --key-seeds "${seeds[@]}" --target-id 1010001110110001 \
      --run-dir "$batch/$song" </dev/null
  done
} < manifests/probe-expansion.tsv
)
```

验收时，每首的 `status.json` 应为 `SUCCEEDED`，阶段为 `probe_complete`。每组 `actual_steps` 应为 3000，每个种子目录应包含七项评估。参考数据见 [检查点表现](results/probe_comparison.csv) 和 [监测曲线](results/probe_curves.csv)。

![最佳检查点的七项平均 BER](figures/timbru_selected_checkpoint_ber.png)

![首次监测到四项均零误码的步数](figures/timbru_first_zero_ber_step.png)

### 可选后台运行

同一个实验只需选择前台或后台运行方式之一。以下命令约 1–5 秒返回，10 段评估完成约需 75 分钟。先准备全部评估音频与模型。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_server.sh eval --manifest manifests/course.json
```

把启动时打印的绝对目录填入下面的 `RUN_DIR`。检查命令通常几秒内完成。`RUNNING` 可继续观察，`FAILED` 或 `INTERRUPTED` 从日志排查，`SUCCEEDED` 后核对两种方法各 70 条记录及零执行错误。

```bash
RUN_DIR='/替换为上一步打印的运行目录'
cat "$RUN_DIR/status.json"
tail -n 30 "$RUN_DIR/run.log"
if [[ -f "$RUN_DIR/summary/by_method.csv" ]]; then
  cat "$RUN_DIR/summary/by_method.csv"
fi
```

## 许可证

本课程实现按 [MIT](LICENSE) 发布。MUSDB18-HQ、Stable Audio Open、LAION-CLAP、WavMark、DAC 及 tokenizer 按各自上游条款提供和使用。
