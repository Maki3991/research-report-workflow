# 研究报告工作流

从原始作业要求出发，检索和归档资料，用 PaperQA 核对证据，再形成有脚注和参考文献的 Markdown 报告。资料需要人工下载时可保存进度并续作。有现稿时也可以直接整理格式。用户可以附上自己的课程或院系规范，默认采用通用 Markdown 格式。

## 安装

将 [Skill 目录](skills/research-report-workflow/) 完整复制到 Codex 的用户 Skill 目录，例如 `~/.codex/skills/research-report-workflow/`，然后用 `$research-report-workflow` 调用。

整理已有稿件可以直接开始。需要本地建库时，使用 Python 3.11–3.13。在本仓库根目录创建独立环境，然后安装依赖。

```text
python -m venv .venv
```

Windows PowerShell

```powershell
& ./.venv/Scripts/python.exe -m pip install -r ./skills/research-report-workflow/scripts/requirements.txt
```

macOS 和 Linux

```sh
./.venv/bin/python -m pip install -r ./skills/research-report-workflow/scripts/requirements.txt
```

如果已激活虚拟环境，两边都可以用 `python`。调用 Skill 时请沿用安装了依赖的 Python。首次本地检索可能需要联网下载分词词表，建库和查询的向量化在本机完成。

## 使用

> 用 `$research-report-workflow` 按附件要求完成研究报告。遇到需要我手动下载的资料，保存进度并列出待办。

> 用 `$research-report-workflow` 按我给的院系规范整理已有稿件，保留正文和引文，交付一份 Markdown。

## 可选的硅基流动检索

默认在本机做稀疏检索，无需 embedding API Key。需要硅基流动的语义检索时，在用户目录的 `~/.codex/.env` 中合并 [.env.example](.env.example) 的 `SILICONFLOW_API_KEY=` 这一行并填入自己的 Key。也可以在启动 Codex 的环境中设置同名变量。配置一次后，在任务里说「这次用硅基流动检索」，或给脚本在子命令前加 `--embedding siliconflow`。

使用云端检索时，建库会向硅基流动国内站的 `BAAI/bge-m3` 发送资料片段，查询时会发送检索文本。模型生成独立索引。请把真实 Key 留在用户级配置中。

## 运行公开样例

样例用两份虚构文本演示从资料清单到检索。激活虚拟环境后，在仓库根目录依次执行以下命令。

```sh
python -X utf8 skills/research-report-workflow/scripts/paperqa_corpus.py --project examples/sample-project check
python -X utf8 skills/research-report-workflow/scripts/paperqa_corpus.py --project examples/sample-project build
python -X utf8 skills/research-report-workflow/scripts/paperqa_corpus.py --project examples/sample-project status
python -X utf8 skills/research-report-workflow/scripts/paperqa_corpus.py --project examples/sample-project search "晚间到访 192 288" --source pilot --limit 1
```

可按 [样例要求](examples/sample-project/requirements.md) 写报告，并对照 [样例成稿](examples/sample-project/sample-report.md)。索引写入样例目录下的 `.paperqa/`。

## 许可

本仓库采用 [MIT 许可证](LICENSE)。检索依赖 [PaperQA2](https://pypi.org/project/paper-qa/)。
