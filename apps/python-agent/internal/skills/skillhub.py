import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

import requests


_ANTHROPIC_SKILLS_REF = "9d2f1ae187231d8199c64b5b762e1bdf2244733d"
_MAX_REMOTE_SKILL_BYTES = 64 * 1024
_REMOTE_DOWNLOAD_ATTEMPTS = 3


@dataclass(frozen=True)
class SkillManifest:
    id: str
    name: str
    description: str
    tags: List[str] = field(default_factory=list)
    triggers: List[str] = field(default_factory=list)
    source_url: str = ""
    official: bool = False
    stars: int = 0
    body: str = ""
    remote_skill_url: str = ""
    source_ref: str = ""

    def to_dict(self, installed: bool = False, enabled: bool = False) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
            "triggers": list(self.triggers),
            "source_url": self.source_url,
            "official": self.official,
            "stars": self.stars,
            "installed": installed,
            "enabled": enabled,
            "has_instructions": bool(self.body or self.remote_skill_url),
            "installable": bool(self.body or self.remote_skill_url),
            "source_ref": self.source_ref,
        }


class SkillHubService:
    """Curated local SkillHub registry with isolated installation state."""

    def __init__(self, data_dir: str, enabled: bool = True):
        self.enabled = bool(enabled)
        self.data_dir = os.path.abspath(os.path.expanduser(data_dir))
        self.state_path = os.path.join(self.data_dir, "installed.json")
        self.skills_dir = os.path.join(self.data_dir, "skills")
        self.marketplace = self._default_marketplace()

    def installed(self) -> Dict[str, Any]:
        state = self._read_state()
        skills = []
        for skill_id, item in sorted(state.items(), key=lambda pair: pair[1].get("installed_at", 0), reverse=True):
            manifest = self.marketplace.get(skill_id)
            if not manifest:
                continue
            skills.append({
                **manifest.to_dict(installed=True, enabled=bool(item.get("enabled", True))),
                "installed_at": int(item.get("installed_at") or 0),
                "local_path": os.path.join(self._skill_dir(skill_id), "SKILL.md"),
            })
        return {"ok": True, "success": True, "skills": skills}

    def marketplace_payload(self) -> Dict[str, Any]:
        state = self._read_state()
        featured = []
        github = []
        for manifest in self.marketplace.values():
            payload = manifest.to_dict(
                installed=manifest.id in state,
                enabled=bool(state.get(manifest.id, {}).get("enabled", True)),
            )
            if manifest.official:
                featured.append(payload)
            else:
                github.append(payload)
        github.sort(key=lambda item: int(item.get("stars") or 0), reverse=True)
        return {
            "ok": True,
            "success": True,
            "hub_status": "ok" if self.enabled else "disabled",
            "featured": featured,
            "github": github,
        }

    def install(self, skill_id: str) -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        manifest = self.marketplace.get(clean_id)
        if not self.enabled:
            raise ValueError("SkillHub 已关闭")
        if not manifest:
            raise ValueError("未知 skill_id，当前只允许安装官方清单中的 Skill")
        if not (manifest.body or manifest.remote_skill_url):
            raise ValueError("该项目仅供参考，不包含可安装的 Skill 指令")
        body = self._load_install_body(manifest)
        state = self._read_state()
        state[clean_id] = {
            "enabled": True,
            "installed_at": int(state.get(clean_id, {}).get("installed_at") or time.time()),
            "path": self._skill_dir(clean_id),
        }
        self._write_skill_files(manifest, body)
        self._write_state(state)
        return {"ok": True, "success": True, "skill": manifest.to_dict(installed=True, enabled=True)}

    def uninstall(self, skill_id: str) -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        state = self._read_state()
        removed = clean_id in state
        state.pop(clean_id, None)
        self._write_state(state)
        target = self._skill_dir(clean_id)
        if os.path.isdir(target):
            shutil.rmtree(target)
        return {"ok": True, "success": True, "removed": removed, "skill_id": clean_id}

    def toggle(self, skill_id: str, enabled: bool) -> Dict[str, Any]:
        clean_id = self._normalize_id(skill_id)
        if clean_id not in self.marketplace:
            raise ValueError("未知 skill_id")
        state = self._read_state()
        if clean_id not in state:
            raise ValueError("Skill 尚未安装")
        state[clean_id]["enabled"] = bool(enabled)
        self._write_state(state)
        return {"ok": True, "success": True, "skill_id": clean_id, "enabled": bool(enabled)}

    def active_instructions(self, query: str, *, max_skills: int = 2, max_chars: int = 2400) -> List[Dict[str, Any]]:
        query_text = str(query or "").lower()
        state = self._read_state()
        matches: List[Dict[str, Any]] = []
        for skill_id, item in state.items():
            if not bool(item.get("enabled", True)):
                continue
            manifest = self.marketplace.get(skill_id)
            if not manifest:
                continue
            if not self._matches_query(manifest, query_text):
                continue
            content = self._read_skill_body(manifest)
            if not content:
                continue
            matches.append({
                "id": manifest.id,
                "name": manifest.name,
                "description": manifest.description,
                "path": os.path.join(self._skill_dir(manifest.id), "SKILL.md"),
                "matched_triggers": [t for t in manifest.triggers if t and t.lower() in query_text],
                "content_chars": len(content),
                "content": content[:max_chars],
            })
            if len(matches) >= max(1, max_skills):
                break
        return matches

    def _read_state(self) -> Dict[str, Dict[str, Any]]:
        try:
            with open(self.state_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            return {}
        except json.JSONDecodeError:
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): v for k, v in data.items() if isinstance(v, dict)}

    def _write_state(self, state: Dict[str, Dict[str, Any]]) -> None:
        os.makedirs(self.data_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix="installed-", suffix=".json", dir=self.data_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, ensure_ascii=False, indent=2, sort_keys=True)
            os.replace(tmp_path, self.state_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def _skill_dir(self, skill_id: str) -> str:
        return os.path.join(self.skills_dir, skill_id)

    def _write_skill_files(self, manifest: SkillManifest, content: str) -> None:
        target = self._skill_dir(manifest.id)
        os.makedirs(target, exist_ok=True)
        body = str(content or "").strip() + "\n"
        manifest_json = {
            "id": manifest.id,
            "name": manifest.name,
            "description": manifest.description,
            "tags": manifest.tags,
            "triggers": manifest.triggers,
            "source_url": manifest.source_url,
            "source_ref": manifest.source_ref,
            "remote_skill_url": manifest.remote_skill_url,
            "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        }
        with open(os.path.join(target, "skill.json"), "w", encoding="utf-8") as handle:
            json.dump(manifest_json, handle, ensure_ascii=False, indent=2, sort_keys=True)
        with open(os.path.join(target, "SKILL.md"), "w", encoding="utf-8") as handle:
            handle.write(body)

    def _read_skill_body(self, manifest: SkillManifest) -> str:
        path = os.path.join(self._skill_dir(manifest.id), "SKILL.md")
        try:
            with open(path, "r", encoding="utf-8") as handle:
                content = handle.read(12000)
        except FileNotFoundError:
            return manifest.body.strip()
        return content.strip()

    @staticmethod
    def _load_install_body(manifest: SkillManifest) -> str:
        if manifest.body.strip():
            return manifest.body.strip()
        url = str(manifest.remote_skill_url or "").strip()
        if not url.startswith("https://raw.githubusercontent.com/anthropics/skills/"):
            raise ValueError("远程 Skill 来源不在允许列表中")
        response = None
        last_error: requests.RequestException | None = None
        for attempt in range(_REMOTE_DOWNLOAD_ATTEMPTS):
            try:
                response = requests.get(url, timeout=(3, 15))
                response.raise_for_status()
                last_error = None
                break
            except requests.RequestException as exc:
                last_error = exc
                if attempt + 1 < _REMOTE_DOWNLOAD_ATTEMPTS:
                    time.sleep(0.25 * (attempt + 1))
        if response is None or last_error is not None:
            raise ValueError(f"下载 Skill 失败：{last_error}") from last_error
        content = response.content
        if not content or len(content) > _MAX_REMOTE_SKILL_BYTES:
            raise ValueError("远程 Skill 内容为空或超过 64KB 限制")
        text = content.decode("utf-8", errors="strict").strip()
        if "# " not in text or "name:" not in text[:1200]:
            raise ValueError("远程文件不是有效的 SKILL.md")
        return text

    @staticmethod
    def _matches_query(manifest: SkillManifest, query_text: str) -> bool:
        haystack = query_text.lower()
        for trigger in manifest.triggers:
            if trigger and trigger.lower() in haystack:
                return True
        return False

    @staticmethod
    def _normalize_id(skill_id: str) -> str:
        value = str(skill_id or "").strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,80}", value):
            raise ValueError("无效 skill_id")
        return value

    @staticmethod
    def _default_marketplace() -> Dict[str, SkillManifest]:
        items = [
            SkillManifest(
                id="optics-research",
                name="光学科研分析",
                description="面向非成像光学、CPC、光学扩展量和复杂公式，完成假设审计、推导、计算与仿真验证。",
                tags=["光学", "科研", "公式审计"],
                triggers=[
                    "非成像光学", "光学设计", "cpc", "复合抛物面", "光学扩展量", "etendue",
                    "接受角", "集光比", "光学公式", "照度", "辐亮度", "光线追迹",
                ],
                source_url="https://github.com/wara886/AGI-saber",
                official=True,
                body="""---
name: optics-research
description: Audit and solve non-imaging optics research questions with explicit assumptions, units, evidence, calculations, and validation.
---

# 光学科研分析

用于非成像光学、CPC、光学扩展量、接受角、集光比、照度/辐亮度和光线追迹问题。

## 工作流
1. 先明确目标量、几何维度（2D/3D）、介质折射率、波段、角度定义和单位；缺失信息用“待确认假设”列出，不静默补齐。
2. 将结论分成“文献证据 / 物理定律 / 本次计算 / 工程假设”。用户上传论文时优先引用文档，不把模型常识伪装成文献原句。
3. 对每个公式给出符号表、适用边界和量纲检查。涉及最大集光比时先确认二维或三维及折射率约定，再选公式。
4. 数值题使用沙箱或可复核计算；展示代入值、单位、关键中间量，并做极限情况和数量级检查。
5. 设计验证：至少给出一个解析基线、一个光线追迹/仿真方案和一个可测指标；说明误差来源与容差。

## 输出
按“结论、已知与假设、推导/计算、验证方案、仍需信息”组织。证据不足时明确边界，不编造论文、公式编号或实验结果。
""",
            ),
            SkillManifest(
                id="rag-quality-audit",
                name="RAG 质量审计",
                description="从语料、索引、召回、融合、重排、准入到生成，定位 RAG 失败并设计防回退实验。",
                tags=["RAG", "Benchmark", "根因分析"],
                triggers=[
                    "rag质量", "rag 质量", "rag评测", "rag 评测", "召回率", "ndcg", "mrr",
                    "hitrate", "golden query", "答非所问", "检索失败", "召回失败", "reranker",
                ],
                source_url="https://github.com/wara886/AGI-saber",
                official=True,
                body="""---
name: rag-quality-audit
description: Diagnose hybrid RAG failures across corpus, indexing, retrieval, fusion, reranking, gating, generation, and citations.
---

# RAG 质量审计

## 输入
收集 query、gold doc/chunk、Top-K 内容与分数、Dense/BM25/KG/RRF 诊断、reranker 输入、answer gate 和最终答案。缺少哪层数据就标记哪层不可判定。

## 诊断顺序
1. Corpus：gold 是否真实存在，版本和文档 ID 是否一致。
2. Index：chunk 是否进入 PostgreSQL、Milvus、ES、Neo4j，向量维度和元标签是否匹配。
3. Recall：分别看 Dense/BM25/KG 是否命中，不用融合指标掩盖单路故障。
4. Fusion/Rerank：检查 RRF 后名次、重复 chunk、metadata boost 和 reranker 是否把直接证据降权。
5. Gate/Generation：证据已命中却拒答属于准入问题；证据正确但答案错误属于生成/引用问题。

## 评估规则
- NDCG/Recall/Hit 只描述检索，不等于答案正确率。
- 每个修复先跑失败 query，再跑 10/50 条防回退，最后跑完整集；固定语料、参数、模型和随机性。
- 每次只改变一个主要变量，记录基线、假设、diff、指标和副作用。

## 输出
给出失败层级、可核验证据、最小修复、单题验证、回归矩阵和是否可发布。禁止为了提分修改 gold 迎合当前结果。
""",
            ),
            SkillManifest(
                id="agent-runtime-diagnostics",
                name="Agent 运行诊断",
                description="依据 SSE、trace、snapshot、工具结果和沙箱策略定位取消、重试、串扰与恢复问题。",
                tags=["Agent", "Runtime", "可观测性"],
                triggers=[
                    "agent诊断", "agent 诊断", "运行诊断", "sse", "trace", "任务快照", "取消污染",
                    "状态串扰", "工具超时", "节点重试", "replan", "sandbox", "沙箱故障", "恢复失败",
                ],
                source_url="https://github.com/wara886/AGI-saber",
                official=True,
                body="""---
name: agent-runtime-diagnostics
description: Diagnose stateful Agent failures from SSE events, task traces, snapshots, structured tool results, retries, and sandbox policy.
---

# Agent 运行诊断

## 工作流
1. 固定最小复现：user_id、task_id、输入、开关、工具、开始/结束时间和预期行为。
2. 按时间线对齐 route、graph_ready、node_start、step、tool_call、token、final、done；区分“后端未发事件”和“前端未渲染事件”。
3. 检查状态边界：取消信号、短期记忆、偏好、snapshot、tool state 必须按用户和任务隔离；用第二用户并发请求验证串扰。
4. 检查 ToolResult：success、error_code、retryable、duration、payload schema 必须一致。只有幂等节点允许自动重试；外部写入和命令执行先确认副作用。
5. 沙箱失败按风险分类、镜像/后端、超时、资源限制、网络、只读文件系统逐层定位，不用放宽安全策略掩盖故障。
6. 恢复测试必须覆盖取消后新请求、节点超时、软失败 fallback、snapshot resume 和 SSE 断线。

## 输出
提供复现步骤、事件时间线、证据指向的根因、最小修复、回归用例和剩余风险。没有 trace 证据时只给调查假设，不宣称已定位。
""",
            ),
            SkillManifest(
                id="ml-experiment-design",
                name="模型实验设计",
                description="为光学与通用 AI 模型训练设计数据切分、基线、H100 训练、消融和可复现实验。",
                tags=["模型训练", "H100", "实验设计"],
                triggers=[
                    "模型训练", "训练实验", "实验设计", "h100", "多卡训练", "数据集切分",
                    "消融实验", "超参数", "微调", "lora", "grpo", "光学模型", "物理约束网络",
                ],
                source_url="https://github.com/wara886/AGI-saber",
                official=True,
                body="""---
name: ml-experiment-design
description: Design reproducible optical and general ML experiments with leakage-safe data splits, baselines, H100 execution, ablations, and decision criteria.
---

# 模型实验设计

## 工作流
1. 将研究问题写成可证伪假设，明确输入、输出、约束、主指标、次指标和成功阈值。
2. 数据审计：样本来源、标注一致性、重复/近重复、类别与设备分布；按主体、时间或设备分组切分，避免同源泄漏。
3. 建立最低可用基线、公开强基线和拟议方法；先用小规模 overfit/smoke 验证数据与损失，再扩到正式训练。
4. H100 计划需说明 GPU 数、精度、DDP/FSDP/DeepSpeed、global batch、梯度累积、显存预算、checkpoint、失败恢复和预计 GPU-hours。
5. 光学任务同时报告数据指标与物理一致性指标；模型结论不能替代光学守恒、量纲或实验测量。
6. 消融只改变一个关键因素，至少覆盖数据、损失、结构和训练策略；多次随机种子报告均值与方差。
7. 保存代码版本、配置、数据版本、环境、seed、日志、权重和评估脚本，定义提前停止及发布门槛。

## 输出
给出假设、数据表、基线、训练配置、评估矩阵、消融、资源预算、风险与停止条件；信息不足时列待确认项，不虚构训练结果。
""",
            ),
        ]
        return {item.id: item for item in items}
