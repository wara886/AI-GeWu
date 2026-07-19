import os
from typing import Dict, Type


def build_marketplace(manifest_type: Type) -> Dict[str, object]:
    root = os.path.join(os.path.dirname(__file__), "catalog")

    def builtin(skill_id, name, description, tags, triggers, source_url, permissions, **kwargs):
        return manifest_type(
            id=skill_id,
            name=name,
            description=description,
            tags=tags,
            triggers=triggers,
            source_url=source_url,
            official=True,
            catalog_path=os.path.join(root, skill_id),
            permissions=permissions,
            version=str(kwargs.pop("version", "1.0.0")),
            **kwargs,
        )

    def github(skill_id, name, description, tags, source_url, stars=0, **kwargs):
        return manifest_type(
            id=skill_id,
            name=name,
            description=description,
            tags=tags,
            source_url=source_url,
            stars=stars,
            official=False,
            **kwargs,
        )

    items = [
        builtin(
            "paper-daily-digest",
            "论文前沿日报",
            "每日检索、下载两篇非成像光学与两篇 Agent 前沿论文，生成含摘要、创新点、实验结果和图片排版的 Word 日报。",
            ["论文日报", "非成像光学", "Agent", "Word"],
            [
                "论文日报", "今日论文", "今天的四篇论文", "每天下载论文", "每日论文", "四篇论文",
                "论文下载", "论文下载skill", "论文下载 skill", "论文下载技能", "下载论文skill", "下载论文 skill",
                "非成像光学前沿", "agent前沿论文", "agent 前沿论文", "再下载两篇论文", "追加两篇论文", "paper-daily-digest",
            ],
            "https://github.com/wara886/AGI-saber",
            ["network:academic-search", "filesystem:papers", "document:write"],
            version="1.4.0",
            network_required=True,
            input_schema={"mode": "dry-run|execute", "date": "YYYY-MM-DD", "papers_per_track": 2, "tracks": ["non-imaging-optics", "ai-agent"]},
            output_schema={"pdfs": 4, "manifest": "json", "analysis": "json", "report": "docx"},
            semantic_terms=[
                "文献雷达", "论文速递", "学术日报", "文献下载", "前沿文献", "顶刊论文",
                "论文抓取", "论文下载助手", "每日文献下载", "四篇前沿论文",
            ],
        ),
        builtin(
            "scientific-brainstorming",
            "科研选题与创新推演",
            "把研究方向转成可证伪假设，经过反例挑战、资源约束和最小实验筛选创新点。",
            ["科研选题", "假设", "创新点"],
            ["科研选题", "研究选题", "创新点", "科学假设", "选题判断", "研究方向", "scientific-brainstorming"],
            "https://github.com/K-Dense-AI/scientific-agent-skills",
            ["network:academic-search"],
            network_required=True,
            input_schema={"research_direction": "string", "constraints": "object"},
            output_schema={"ranked_ideas": "array", "minimum_experiments": "array"},
            semantic_terms=["头脑风暴", "课题发散", "创新性", "研究问题", "假设生成"],
        ),
        builtin(
            "literature-review",
            "结构化文献综述",
            "记录检索协议、筛选与去重，构建证据矩阵、争议图和可追溯研究空白。",
            ["文献综述", "证据矩阵", "研究空白"],
            ["文献综述", "相关工作", "研究现状", "研究空白", "证据矩阵", "系统综述", "literature-review"],
            "https://github.com/K-Dense-AI/scientific-agent-skills",
            ["network:academic-search", "document:read"],
            network_required=True,
            input_schema={"question": "string", "date_range": "string", "inclusion_criteria": "array"},
            output_schema={"search_protocol": "object", "evidence_matrix": "array", "gaps": "array"},
            semantic_terms=["综述论文", "领域脉络", "文献脉络", "prisma", "证据综合"],
        ),
        builtin(
            "scientific-visualization",
            "科研图表与论文排版",
            "设计期刊级科研图表、多面板叙事、无障碍配色、图注和 Word/PDF 图片布局。",
            ["科研绘图", "论文图表", "排版"],
            ["科研绘图", "论文图表", "结果图", "多面板", "图注", "图片排版", "scientific-visualization"],
            "https://github.com/K-Dense-AI/scientific-agent-skills",
            ["filesystem:artifacts", "document:write"],
            input_schema={"data": "file-or-object", "target_venue": "string"},
            output_schema={"figure_plan": "object", "figures": "array", "captions": "array"},
            semantic_terms=["nature figure", "期刊配图", "可视化", "图片布局", "投稿图片"],
        ),
        github("nature-skills", "Nature 科研全流程", "检索、写作、润色、审稿回复、数据与汇报等 Nature 风格科研工作流合集。", ["科研", "写作", "投稿"], "https://github.com/Yuan1z0825/nature-skills"),
        github("scientific-agent-skills", "Scientific Agent Skills", "覆盖科研检索、统计、写作、可视化与领域数据库的大型开源 Skill 合集。", ["科研", "数据库", "分析"], "https://github.com/K-Dense-AI/scientific-agent-skills", 28200),
        github(
            "superpowers",
            "Superpowers · 系统化调试",
            "从 Superpowers 固定版本安装系统化调试流程：先复现与收集证据，再定位根因、验证假设并实施单一修复。",
            ["工程", "调试", "根因分析"],
            "https://github.com/obra/superpowers/tree/d884ae04edebef577e82ff7c4e143debd0bbec99/skills/systematic-debugging",
            228000,
            remote_skill_url="https://raw.githubusercontent.com/obra/superpowers/d884ae04edebef577e82ff7c4e143debd0bbec99/skills/systematic-debugging/SKILL.md",
            source_ref="d884ae04edebef577e82ff7c4e143debd0bbec99",
            version="6.1.1-systematic-debugging",
            permissions=["instructions:read"],
            triggers=["系统化调试", "根因分析", "systematic-debugging", "superpowers"],
            semantic_terms=["排查 bug", "定位故障", "复现问题", "调试流程", "错误诊断"],
            conflict_group="debugging-methodology",
        ),
        github("planning-with-files", "Planning with Files", "用计划、发现和进度文件维持长任务上下文。", ["规划", "长任务", "上下文"], "https://github.com/OthmanAdi/planning-with-files"),
        github("agent-reach", "Agent-Reach", "连接社区与内容平台的外部信息读取工作流；安装前需审计权限与依赖。", ["联网", "社区", "检索"], "https://github.com/Panniantong/Agent-Reach"),
        github("humanizer-zh", "Humanizer-zh", "识别并弱化中文文本中的模板化 AI 写作痕迹。", ["中文写作", "润色"], "https://github.com/op7418/Humanizer-zh"),
        github("gitnexus", "GitNexus", "把代码库索引为知识图谱，用于依赖、调用链和影响面分析。", ["代码图谱", "MCP", "Graph RAG"], "https://github.com/nxpatterns/gitnexus"),
        github("official-openai-plugins", "OpenAI 官方 Plugins", "OpenAI 当前维护的 Codex Plugin 与 Skill 示例及官方模型广场入口。", ["官方", "Codex", "Plugin"], "https://github.com/openai/plugins"),
        github("awesome-codex-skills", "Awesome Codex Skills", "社区维护的 Codex Skill 索引，适合发现后再做安全审计。", ["合集", "Codex"], "https://github.com/ComposioHQ/awesome-codex-skills"),
    ]
    return {item.id: item for item in items}
