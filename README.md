
导入解析数据:
分格式手写（docx/pptx/pymupdf）:简单文档
一把梭（MinerU/Docling 等）: 慢但准 , 版式复杂、扫描件、PPT 图表多
    本地
    api调用:多延迟和费用

# 园区多模态客服

教学场景复现 / 非官方。面向游客的图文检索客服：政策文本问答 + 按需返图 + 实时排队/开闭园。  
**是图文统一检索，不是实时多模态**（无语音、无实时视频流）。

数据为自备课件文档与示意图，用于练习图文检索与 Function Calling，不代表迪士尼官方产品。  
实时排队来自 [ThemeParks.wiki](https://themeparks.wiki)（第三方 REST，不是维基百科）。

## 流程

```text
raw_data（docx + 图片）
  → parse_docx.py 解析/复制
  → chunker.py 切块
  → embedding.py 通义多模态向量 + FAISS
用户问题
  → Function Calling 选择 search / get_park_live
  → 客服话术 + 附加图片
  → UI 展示「本次调用了哪个 tool」
```

## 数据位置

| 路径 | 说明 |
|------|------|
| `raw_data/` | 原始 docx（门票、老人票、攻略、会员制度） |
| `raw_data/images/` | 原始海报（万圣节、聚在一起说奇妙） |
| `output/` | MinerU 解析出的 markdown |
| `output/images/` | 入库用的本地图片副本 |
| `output/faiss_index/` | 图文统一 FAISS 索引 |

密钥写在 `.env` 的 `DASHSCOPE_API_KEY`，不要提交到 git。

## 建库

首次或更换文档/图片后：

```bash
python parse_docx.py      # 文档解析为 markdown，图片复制到 output
python embedding.py       # 切块 + 通义多模态 embedding + 写入 FAISS
```

已有 `output/` 时，`parse_docx.py` 可跳过，直接 `python embedding.py`（`chunker` 会 `loader(parse=False)` 读已有 markdown）。

## 提问

命令行（默认跑一段三轮追问，可改 `agent_ask.py` 底部问题）：

```bash
python agent_ask.py
```

Web 界面（多轮聊天 + 出图 + 本次 tool 名称）：

```bash
streamlit run app.py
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

## 用例

| 问题 | 预期 tool | 预期形态 |
|------|-----------|----------|
| 上海迪士尼门票怎么买 | `search` | 纯文答 |
| 给我看看万圣节的海报 | `search` | 带图答 |
| 创极速光轮现在排多久 | `get_park_live` | 实时候时 |
| 今天乐园开门吗，顺便介绍一下门票 | `get_park_live` + `search` | 开闭园 + 门票说明 |

界面侧边栏已放这 4 条，可一键演示。排队数据需写明 Powered by ThemeParks.wiki。

## 模块

| 文件 | 作用 |
|------|------|
| `parse_docx.py` | MinerU 解析文档；图片只复制路径 |
| `chunker.py` | 文本递归切分；图片整张入库 |
| `embedding.py` | 通义多模态 embedding + FAISS 建库 |
| `retriever.py` | 加载索引，按问题检索 |
| `tools.py` | `search` / `get_park_live` |
| `park_live.py` | ThemeParks.wiki 上海迪士尼 live 排队/开闭园 |
| `agent_ask.py` | Function Calling 编排 |
| `app.py` | Streamlit：回答、图片、本次 tool |
| `techer/` | 学习笔记，不参与主路径 |
