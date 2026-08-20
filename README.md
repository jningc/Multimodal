
导入解析数据:
分格式手写（docx/pptx/pymupdf）:简单文档
一把梭（MinerU/Docling 等）: 慢但准 , 版式复杂、扫描件、PPT 图表多
    本地
    api调用:多延迟和费用

# 园区多模态客服

教学场景复现 / 非官方。面向游客的图文检索客服：政策文本问答 + 按需返图 + 实时排队/开闭园。  
**是图文统一检索，不是实时多模态**（无语音、无实时视频流）。

数据为自备课件文档与海报，用于练习图文检索与 Function Calling，不代表迪士尼官方产品。  
实时排队来自 [ThemeParks.wiki](https://themeparks.wiki)（第三方 REST，不是维基百科）。

## 流程

```text
raw_data（docx / pptx / pdf + 图片）
  → parse_docx.py 解析/复制
  → chunker.py 切块（标题结构 + 逐块标园区）
  → embedding.py 通义多模态向量 + FAISS
用户问题
  → Function Calling 选择 search / get_park_live
  → 园区过滤 + 重排后作答
  → UI 展示「本次调用了哪个 tool」和命中图片
```

## 数据位置

| 路径 | 说明 |
|------|------|
| `raw_data/` | 原始文档（票务、攻略、会员、邮轮等） |
| `raw_data/1-聚在一起说奇妙.jpg` | 2024 龙年春节全家福海报 |
| `raw_data/2-万圣节.jpeg` | 万圣节「万圣趴」海报 |
| `raw_data/1-产品与服务详情/` | 含 9 张邮轮价目表截图 |
| `output/` | MinerU 解析出的 markdown |
| `output/images/` 与各子目录 | 入库用的本地图片副本 |
| `output/faiss_index/` | 图文统一 FAISS 索引 |

密钥写在 `.env` 的 `DASHSCOPE_API_KEY`，不要提交到 git。

## 建库

首次或更换文档/图片后（全量重建）：

```bash
python parse_docx.py      # 文档解析为 markdown，图片复制到 output
python embedding.py       # 切块 + 通义多模态 embedding + 写入 FAISS
```

已有 `output/` 时，`parse_docx.py` 可跳过，直接 `python embedding.py`（`chunker` 会 `loader(parse=False)` 读已有 markdown）。

只补几份新文件、旧文档内容没变时，不必全库重算向量：

```bash
python embedding.py --add raw_data/万圣节.jpeg
python embedding.py --add raw_data/某文件夹
```

`--add` 只处理你指定的文件或目录：没有 markdown 就解析这一份，已经解析过就跳过 MinerU，再把新块追加进已有索引。旧文件改过内容、删过文件、改了切块规则或 embedding 模型时，不要用 `--add`，走上面的全量。若 `app.py` 已在跑，增量写完后重启网页进程才能搜到新内容。

海报 OCR 弱时，把图上的主文案写进对应 `output/*/….md`，重排才压得过阈值。

## 提问

Web 界面（十分钟演示走这里）：

```bash
python app.py
```

浏览器打开 http://127.0.0.1:8000 。页面通过 `POST /ask` 调用 `agent_ask.ask()`。

命令行（默认跑一段三轮追问：上海门票 → 那香港呢 → 有什么优惠吗）：

```bash
python agent_ask.py
```

单步冒烟：

```bash
python chunker.py     # 查看切块
python retriever.py   # 查看检索
python tools.py       # 试 search / get_park_live
python park_live.py   # 试上海迪士尼实时排队
```

评测：

```bash
python evaluate.py             # 只评检索层，不调生成模型，约 20 秒
python evaluate.py --agent     # 加评工具路由
python evaluate.py --multiturn # 加跑多轮追问用例
```

## 十分钟演示

侧边栏已按此顺序排好。先点「清空对话」，再从上到下点一遍。排队数据需写明 Powered by ThemeParks.wiki。

| 顺序 | 问题 | 预期 tool | 预期形态 |
|------|------|-----------|----------|
| 1 | 上海迪士尼门票怎么买 | `search` | 纯文答，价格必须是上海 |
| 2 | 那香港呢 | `search` | 追问切到香港，不能沿用上海数字 |
| 3 | 给我看看万圣节的海报 | `search` | 带图答（万圣趴海报） |
| 4 | 创极速光轮现在排多久 | `get_park_live` | 实时候时 |
| 5 | 今天乐园开门吗，顺便介绍一下门票 | `get_park_live` + `search` | 开闭园 + 门票说明 |

可选加问「给我看看新年海报」或「聚在一起说奇妙」，应出春节全家福那张。  
「那香港呢」必须接在第 1 条后面点，没有上文模型无法补全园区。

## 模块

| 文件 | 作用 |
|------|------|
| `parse_docx.py` | MinerU 解析文档；图片复制 + OCR |
| `chunker.py` | 按标题切块、合并短节、逐块标园区；图片整张入库 |
| `embedding.py` | 通义多模态 embedding + FAISS 建库 |
| `retriever.py` | 加载索引，按园区和模态过滤后检索 |
| `rerank.py` | gte-rerank 精排，低于阈值视为未命中 |
| `tools.py` | `search` / `get_park_live` |
| `park_live.py` | ThemeParks.wiki 上海迪士尼 live 排队/开闭园 |
| `agent_ask.py` | Function Calling 编排；多轮只保留问题、延续园区 |
| `app.py` | FastAPI 网页：回答、图片、本次 tool；接口 `POST /ask` |
| `evaluate.py` / `eval_set.json` | 检索与工具路由评测 |

文档解析选型：版式简单可手写（docx/pptx）；版式复杂、扫描件、PPT 图表多用 MinerU 一类方案（本项目走 API，有延迟和费用）。
