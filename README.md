# Auto Annotation Agent

这是一个面向数据标注页面的 ReAct 浏览器 agent。它会用 Playwright 操作网页，用视觉模型读取浏览器截图，并结合队列 workflow、外部标注规则和理由风格文件完成标注字段填写。

## 目录结构

```text
browse_agent/                               核心 agent、浏览器工具、LLM 调用和 workflow 加载
annotation_server/                         FastAPI 后端，负责启动任务、读取截图和保存纠偏
frontend/                                  Vue 前端控制台
workflows/                                  队列级做题流程，只写步骤和字段顺序
manuals/coding_aesthetic_pairwise_singleimage/
  source_manual.md                          原始标注手册留档
  rules.md                                  标注规则硬约束
  reason_style.md                           理由写法硬约束
  personal_reason_style.md                  你的个人理由表达习惯
  learned_patterns.md                       人工纠偏后沉淀的可复用经验
tools/                                      手册拆分和个人风格生成脚本
auth/state.json                             登录态，首次登录后复用
memory/workflows/                           同队列页面操作记忆
memory/corrections/                         前端纠偏记录
```

`output/`、`__pycache__/`、`.venv/`、`.idea/` 等都属于运行产物或本地环境，已写入 `.gitignore`。

## 配置

创建 `.env`：

```env
LLM_API_KEY=...
LLM_MODEL_ID=...
LLM_BASE_URL=...
```

安装依赖：

```powershell
uv sync
uv run playwright install chromium
```

前端依赖：

```powershell
cd frontend
npm install
cd ..
```

## Web 控制台运行

启动 FastAPI 后端：

```powershell
uv run annotation-api
```

另开一个终端启动 Vue 前端：

```powershell
cd frontend
npm run dev
```

打开 `http://127.0.0.1:5173`，在页面里填写标注 URL、任务说明、浏览器参数和是否允许自动提交。前端会显示运行状态、最后截图、ReAct 轨迹、后端日志，并提供“用户纠偏”入口。

默认流程是单题自动填写、人工复核提交：agent 填完当前题后会保留浏览器页面；你确认无误后点击前端的 `提交并继续下一题`，后端会提交当前题并在同一个浏览器会话里继续下一题。下一题填完后仍会停下来等待你复核，不需要重新输入 URL 或重新启动任务。

如果你修改了后端 Python 代码，可以点击页面右上角的 `重启服务`。后端会在确认没有运行中任务、没有保留浏览器页面后自动重启；如果当前还保留着标注页，需要先关闭浏览器或处理完任务。

如果先构建前端：

```powershell
cd frontend
npm run build
cd ..
uv run annotation-api
```

后端会自动托管 `frontend/dist`，这时只需要访问 `http://127.0.0.1:8000`。

## CLI 运行

默认会复用 `auth/state.json`。如果第一次遇到登录页，浏览器会停住等你手动登录，后续运行会自动复用登录态。

```powershell
uv run python main.py --url "https://example.com/annotation" --task "根据页面说明完成当前数据标注" --headed
```

常用选项：

```powershell
uv run python main.py --url "..." --task "..." --max-steps 12
uv run python main.py --url "..." --task "..." --reset-workflow-memory
uv run python main.py --url "..." --task "..." --close-browser-on-finish
```

默认不会自动提交，也不会自动进入下一题；填写完成后会停下来等人工复核。只有显式允许自动提交时，才会点击提交类按钮。

## 标注规则与理由风格

当前队列的正式配置是：

- `workflows/coding_aesthetic_pairwise_singleimage.yaml`
- `manuals/coding_aesthetic_pairwise_singleimage/source_manual.md`
- `manuals/coding_aesthetic_pairwise_singleimage/rules.md`
- `manuals/coding_aesthetic_pairwise_singleimage/reason_style.md`
- `manuals/coding_aesthetic_pairwise_singleimage/personal_reason_style.md`

建议分工：

- `workflow.yaml`：只写做题步骤，例如先读 Prompt、再检查产物、再填哪些字段。
- `rules.md`：写废弃规则、评分选项、维度定义、禁止事项，是判断结果的硬约束。
- `reason_style.md`：写理由长度、禁用词、口吻、禁止写法，是理由表达的硬约束。
- `personal_reason_style.md`：写你的个人表达习惯，只影响“像不像你写的”，不能覆盖规则和风格硬约束。

如果理由太长、出现禁用词、把最终选择写进原因字段，程序会在写入前拦截并要求 LLM 重写。

## 从外部手册生成规则文件

拿到新的标注手册后，可以先生成草稿：

```powershell
uv run python tools/generate_manual_assets.py `
  --input "C:\path\manual.docx" `
  --task-type coding_aesthetic_pairwise_singleimage `
  --domain aidp.juejin.cn `
  --template-id 7645180039307185962 `
  --template-type 1000 `
  --org "AIDP Coding"
```

脚本会生成 `manuals/generated/<task_type>/` 和 `workflows/<task_type>.generated.yaml`。这些只是草稿，主程序会自动忽略 `.generated.yaml`；人工检查后再移动到正式队列目录。

## 生成个人理由风格

可以用你平时写的理由样本生成个人风格画像，支持 `txt/md/csv/jsonl/docx`：

```powershell
uv run python tools/build_reason_style_profile.py --input "C:\path\reasons.docx"
```

默认输出到：

```text
manuals/coding_aesthetic_pairwise_singleimage/personal_reason_style.md
```

个人风格只迁移语气、句式和详略习惯，不迁移其他队列的具体判分规则。
