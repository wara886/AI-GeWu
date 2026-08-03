"""Safe image-understanding and audio-transcription workflows.

The public API accepts files, while provider-specific payload construction stays
inside the LLM adapter.  New media processors can be registered later without
changing the upload endpoint contract.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from internal.attachments import DOCUMENT_SUFFIXES, StructuredAttachmentParser
from internal.llm.llm import Message


IMAGE_MIMES = {"image/jpeg", "image/png", "image/gif", "image/webp", "image/bmp"}
AUDIO_MIMES = {"audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav"}
VIDEO_MIMES = {"video/mp4", "video/quicktime", "video/webm", "video/x-m4v"}
MAX_BATCH_ATTACHMENTS = 5
MAX_VIDEO_SECONDS = 5 * 60
MAX_VIDEO_FRAMES = 6


@dataclass(frozen=True)
class MultimodalArtifact:
    artifact_id: str
    owner_hash: str
    path: Path
    title: str
    media_kind: str
    workspace_file_id: str = ""

    def to_dict(self) -> Dict[str, str]:
        legacy_download_path = f"/api/multimodal/artifacts/{self.artifact_id}"
        payload = {
            "artifact_id": self.artifact_id,
            "title": self.title,
            "media_kind": self.media_kind,
            "download_path": legacy_download_path,
        }
        if self.workspace_file_id:
            payload["workspace_file_id"] = self.workspace_file_id
            payload["download_path"] = f"/api/workspace/files/{self.workspace_file_id}/download"
            payload["legacy_download_path"] = legacy_download_path
        return payload


class MultimodalService:
    """Dispatch bounded attachments to registered media processors."""

    def __init__(
        self,
        llm: Any,
        *,
        output_root: Path,
        max_bytes: int = 20 * 1024 * 1024,
        web_enhancer: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        workspace_repository: Optional[Any] = None,
    ):
        self.llm = llm
        self.output_root = Path(output_root).expanduser().resolve()
        self.max_bytes = max(1, int(max_bytes))
        self.web_enhancer = web_enhancer
        self.workspace_repository = workspace_repository
        self.document_parser = StructuredAttachmentParser()
        self._processors: Dict[str, Callable[..., Dict[str, Any]]] = {
            "image": self._process_image,
            "audio": self._process_audio,
            "document": self._process_document,
            "video": self._process_video,
        }

    def register_processor(self, kind: str, processor: Callable[..., Dict[str, Any]]) -> None:
        """Extension point for future video/document media processors."""
        normalized = str(kind or "").strip().lower()
        if not normalized or not callable(processor):
            raise ValueError("processor kind and callable are required")
        self._processors[normalized] = processor

    def process(
        self,
        *,
        user_id: str,
        filename: str,
        content: bytes,
        content_type: str,
        prompt: str = "",
        language: str = "auto",
        use_web: bool = False,
    ) -> Dict[str, Any]:
        data = bytes(content or b"")
        if not data:
            raise ValueError("附件内容为空")
        if len(data) > self.max_bytes:
            raise ValueError(f"附件不能超过 {self.max_bytes // (1024 * 1024)} MB")
        suffix = Path(str(filename or "")).suffix.lower()
        if suffix in DOCUMENT_SUFFIXES:
            mime = str(content_type or mimetypes.guess_type(str(filename or ""))[0] or "application/octet-stream")
            kind = "document"
        else:
            mime = self._normalized_mime(filename, content_type)
            kind = self._media_kind(mime)
            self._validate_signature(data, mime)
        processor = self._processors.get(kind)
        if processor is None:
            raise ValueError(f"暂不支持 {kind} 类型")
        result = processor(
            user_id=str(user_id or "default_user"),
            filename=Path(str(filename or "attachment")).name,
            content=data,
            mime=mime,
            prompt=str(prompt or "").strip(),
            language=str(language or "auto").strip().lower(),
            use_web=bool(use_web),
        )
        artifact_id = str((result.get("artifact") or {}).get("artifact_id") or "")
        result.setdefault("attachment_id", artifact_id)
        result.setdefault("parser_version", str(result.get("parser") or ""))
        return result

    def process_many(
        self,
        *,
        user_id: str,
        attachments: Sequence[Mapping[str, Any]],
        prompt: str = "",
        language: str = "auto",
        use_web: bool = False,
    ) -> Dict[str, Any]:
        """Parse several named sources and synthesize one source-aware answer."""
        items = list(attachments or [])
        if not items:
            raise ValueError("附件内容为空")
        if len(items) > MAX_BATCH_ATTACHMENTS:
            raise ValueError(f"每次最多处理 {MAX_BATCH_ATTACHMENTS} 个附件")
        total_bytes = sum(len(bytes(item.get("content") or b"")) for item in items)
        if total_bytes > self.max_bytes * 3:
            raise ValueError(f"多个附件合计不能超过 {(self.max_bytes * 3) // (1024 * 1024)} MB")

        request = str(prompt or "").strip() or "请比较这些附件，概括共同点、差异、关键结论和需要关注的问题。"
        results: List[Dict[str, Any]] = []
        for item in items:
            results.append(self.process(
                user_id=user_id,
                filename=str(item.get("filename") or "attachment"),
                content=bytes(item.get("content") or b""),
                content_type=str(item.get("content_type") or ""),
                prompt=request,
                language=language,
                # Public retrieval is performed once after cross-file synthesis,
                # avoiding duplicated searches and conflicting source panels.
                use_web=False,
            ))

        evidence_sections = []
        for index, result in enumerate(results, 1):
            artifact_id = str(result.get("attachment_id") or "")
            evidence_sections.append(
                f'<attachment_evidence index="{index}" id="{artifact_id}" '
                f'filename="{result.get("filename")}">\n'
                f'{str(result.get("answer") or "")[:12_000]}\n'
                "</attachment_evidence>"
            )
        base_answer = self.llm.chat(
            [Message(
                role="user",
                content=(
                    f"用户要求：{request}\n\n" + "\n\n".join(evidence_sections) +
                    "\n\n请综合回答。每项主张都要说明来自哪个文件；同名概念冲突时分别陈述，"
                    "不要把不同附件的数字、结论或位置标记拼成一条证据。"
                ),
            )],
            system_prompt=(
                "你是多附件证据综合助手。附件之间相互独立，必须按 filename 和 id 保持来源边界；"
                "引用页码、幻灯片、工作表或代码行时同时写出文件名。"
            ),
        )
        enhancement = self._web_enhancement(request, base_answer, bool(use_web))
        answer = str(enhancement.get("answer") or base_answer).strip()
        source_index = "\n".join(
            f'- [{index}] {result.get("filename")} · ID {result.get("attachment_id")}'
            for index, result in enumerate(results, 1)
        )
        markdown = self._markdown_document(
            title="多附件综合分析",
            filename="、".join(str(result.get("filename") or "附件") for result in results),
            body=answer,
            prompt=request,
            extra=f"- 附件数：{len(results)}\n\n## 附件索引\n\n{source_index}\n",
        )
        artifact = self._write_artifact(user_id, "多附件综合分析", "document", markdown)
        steps = [
            {"type": "Thought", "title": "建立附件清单", "content": f"已为 {len(results)} 个附件分配独立来源标识。"},
            {"type": "Action", "title": "分别解析附件", "content": "已按各自文件类型提取内容，未混合原始证据。"},
            {"type": "Action", "title": "跨附件综合", "content": "已按文件名和来源 ID 比较共同点、差异与结论。"},
        ]
        if use_web:
            steps.append({
                "type": "Retrieval",
                "title": "核验公开资料",
                "content": "已在附件综合之后统一执行公开网页检索。" if enhancement.get("web_enhanced") else "已请求公开检索，本轮保留附件分析结果。",
            })
        steps.append({"type": "Observation", "title": "生成综合产物", "content": "已生成带附件索引的 Markdown 产物。"})
        return {
            "success": True,
            "mode": "multimodal",
            "kind": "attachment_batch",
            "filename": "、".join(str(result.get("filename") or "附件") for result in results),
            "answer": answer,
            "artifact": artifact.to_dict(),
            "attachment_id": artifact.artifact_id,
            "attachment_ids": [str(result.get("attachment_id") or "") for result in results],
            "items": results,
            "web_requested": bool(enhancement.get("web_requested")),
            "web_enhanced": bool(enhancement.get("web_enhanced")),
            "web_reason": str(enhancement.get("web_reason") or ""),
            "web_query": str(enhancement.get("web_query") or ""),
            "search_results": list(enhancement.get("search_results") or []),
            "tool_call": enhancement.get("tool_call"),
            "parser_version": "attachment-batch-v1",
            "steps": steps,
        }

    def _process_document(self, **kwargs: Any) -> Dict[str, Any]:
        parsed = self.document_parser.parse(
            kwargs["filename"], kwargs["content"], kwargs["mime"],
        )
        if not parsed.text.strip():
            detail = parsed.warnings[0] if parsed.warnings else "文件没有可读取的文本内容"
            raise ValueError(detail)
        prompt = kwargs["prompt"] or "请概括附件内容，并列出关键结构、结论与需要关注的问题。"
        evidence = parsed.evidence_text()
        # Direct attachment analysis is intentionally bounded.  Full-size files
        # belong in the knowledge-base path, which chunks and retrieves them.
        max_chars = 80_000
        truncated = len(evidence) > max_chars
        bounded = evidence[:max_chars]
        base_answer = self.llm.chat(
            [Message(
                role="user",
                content=(
                    f"用户要求：{prompt}\n\n"
                    f"附件：{parsed.filename}\n解析器：{parsed.parser}\n"
                    f"带位置标记的附件正文：\n{bounded}\n\n"
                    "仅依据附件正文回答。引用信息时使用对应的页码、行号、幻灯片或工作表位置；"
                    "附件中没有的信息必须明确说明。上传的代码只用于只读分析，不得声称已经执行。"
                ),
            )],
            system_prompt="你是严谨的附件分析助手，必须保留证据位置并区分原文与推断。",
        )
        enhancement = self._web_enhancement(prompt, base_answer, bool(kwargs.get("use_web")))
        answer = str(enhancement.get("answer") or base_answer).strip()
        warnings = list(parsed.warnings)
        if truncated:
            warnings.append("附件较长，本轮只分析前 80000 个字符；完整问答请加入个人知识库")
        locator_lines = []
        for element in parsed.elements[:100]:
            location = ", ".join(f"{key}={value}" for key, value in element.locator.items())
            locator_lines.append(f"- {element.type}: {location or 'file'}")
        web_note = "- 联网增强：已使用公开网页证据\n" if enhancement.get("web_enhanced") else (
            "- 联网增强：已请求，本轮没有形成可用公开证据\n" if kwargs.get("use_web") else ""
        )
        extra = (
            f"- 文件类型：{parsed.kind}\n- 解析器：{parsed.parser}\n"
            f"- SHA-256：{parsed.sha256}\n"
            + web_note
            + ("- 提示：" + "；".join(warnings) + "\n" if warnings else "")
            + "\n## 证据位置\n\n" + "\n".join(locator_lines)
        )
        markdown = self._markdown_document(
            title="附件解析", filename=parsed.filename, body=answer, prompt=prompt, extra=extra,
        )
        artifact = self._write_artifact(kwargs["user_id"], "附件解析", "document", markdown)
        return {
            "success": True,
            "mode": "multimodal",
            "kind": "document",
            "document_kind": parsed.kind,
            "filename": parsed.filename,
            "mime_type": parsed.mime_type,
            "answer": answer,
            "artifact": artifact.to_dict(),
            "structured_artifact": parsed.to_dict(include_text=False),
            "sha256": parsed.sha256,
            "parser": parsed.parser,
            "warnings": warnings,
            "read_only": True,
            "web_requested": bool(enhancement.get("web_requested")),
            "web_enhanced": bool(enhancement.get("web_enhanced")),
            "web_reason": str(enhancement.get("web_reason") or ""),
            "web_query": str(enhancement.get("web_query") or ""),
            "search_results": list(enhancement.get("search_results") or []),
            "tool_call": enhancement.get("tool_call"),
            "steps": [
                {"type": "Thought", "title": "识别附件类型", "content": f"已识别为 {parsed.kind}，采用只读解析。"},
                {"type": "Action", "title": "提取结构化证据", "content": f"使用 {parsed.parser} 提取 {len(parsed.elements)} 个带位置元素。"},
                *([{"type": "Retrieval", "title": "核验公开资料", "content": "已合并可核验网页证据。" if enhancement.get("web_enhanced") else "已请求公开检索，本轮保留附件证据。"}] if kwargs.get("use_web") else []),
                {"type": "Observation", "title": "整理附件回答", "content": "已生成回答和可下载 Markdown 产物。"},
            ],
        }

    def _web_enhancement(self, prompt: str, base_answer: str, requested: bool) -> Dict[str, Any]:
        enhancement: Dict[str, Any] = {
            "web_requested": bool(requested),
            "web_enhanced": False,
            "web_reason": "not_requested",
            "answer": base_answer,
            "search_results": [],
            "tool_call": None,
        }
        if requested and callable(self.web_enhancer):
            try:
                enhancement.update(self.web_enhancer(prompt, base_answer) or {})
            except Exception as exc:
                enhancement.update({"web_reason": "enhancer_failed", "web_error": str(exc)})
        elif requested:
            enhancement["web_reason"] = "enhancer_unavailable"
        return enhancement

    def artifact_for_user(self, user_id: str, artifact_id: str) -> Optional[Path]:
        normalized = str(artifact_id or "")
        if not re.fullmatch(r"[a-f0-9]{32}", normalized):
            return None
        repository = self.workspace_repository
        if repository is not None and bool(getattr(repository, "enabled", False)):
            for row in repository.list(owner_id=str(user_id or "default_user"), limit=200):
                metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                if str(metadata.get("multimodal_artifact_id") or "") != normalized:
                    continue
                return repository.path_for(
                    str(row.get("file_id") or ""),
                    owner_id=str(user_id or "default_user"),
                )
        path = self._owner_root(user_id) / f"{normalized}.md"
        return path if path.is_file() else None

    def _process_image(self, **kwargs: Any) -> Dict[str, Any]:
        prompt = kwargs["prompt"] or "请描述图片中的关键内容；若包含文字、公式、图表或界面，请提取并解释。"
        base_answer = self.llm.analyze_image(kwargs["content"], kwargs["mime"], prompt)
        route_reader = getattr(self.llm, "last_vision_route", None)
        route_trace = route_reader() if callable(route_reader) else {}
        if not isinstance(route_trace, dict):
            route_trace = {}
        enhancement = self._web_enhancement(prompt, base_answer, bool(kwargs.get("use_web")))
        answer = str(enhancement.get("answer") or base_answer).strip()
        web_note = "- 联网增强：已使用公开网页证据\n" if enhancement.get("web_enhanced") else (
            "- 联网增强：已请求但未找到适合公开检索的实体或来源\n" if kwargs.get("use_web") else ""
        )
        markdown = self._markdown_document(
            title="图片解析",
            filename=kwargs["filename"],
            body=answer,
            prompt=prompt,
            extra=web_note,
        )
        artifact = self._write_artifact(kwargs["user_id"], "图片解析", "image", markdown)
        steps = [
            {
                "type": "Thought",
                "title": "识别附件任务",
                "content": "已识别为图片理解任务，并按用户问题确定解析重点。",
            },
        ]
        selected_model = str(route_trace.get("selected_model") or "").strip()
        selected_provider = str(route_trace.get("selected_provider") or "").strip()
        if route_trace.get("fallback_used"):
            steps.append({
                "type": "Action",
                "title": "切换备用视觉通道",
                "content": f"主视觉通道不可用，已自动切换至 {selected_model or selected_provider or '备用 Provider'}。",
            })
        provider_label = selected_model or selected_provider
        steps.append({
            "type": "Action",
            "title": "视觉模型解析",
            "content": (
                f"已由 {provider_label} 解析 {kwargs['mime']} 图片中的可见文字、结构和场景信息。"
                if provider_label
                else f"已解析 {kwargs['mime']} 图片中的可见文字、结构和场景信息。"
            ),
        })
        if kwargs.get("use_web"):
            source_count = len(enhancement.get("search_results") or [])
            web_query = str(enhancement.get("web_query") or "").strip()
            if enhancement.get("web_enhanced"):
                steps.extend([
                    {
                        "type": "Retrieval",
                        "title": "检索公开资料",
                        "content": f"使用公开搜索词核验图片实体：{web_query}" if web_query else "已检索图片中的公开实体。",
                    },
                    {
                        "type": "Observation",
                        "title": "校验联网证据",
                        "content": f"获得 {source_count} 条可展示来源，并与视觉解析结果合并。",
                    },
                ])
            else:
                reason_labels = {
                    "no_public_query": "图片中没有适合发送到公开搜索服务的实体。",
                    "web_unavailable": "联网服务不可用或没有返回可核验来源。",
                    "enhancer_failed": "联网核验失败，已保留视觉模型的原始解析结果。",
                    "enhancer_unavailable": "当前没有可用的联网增强器。",
                }
                steps.append({
                    "type": "Retrieval",
                    "title": "检查联网证据",
                    "content": reason_labels.get(str(enhancement.get("web_reason") or ""), "没有形成可用的公开网页证据。"),
                })
        steps.append({
            "type": "Observation",
            "title": "整理解析结果",
            "content": "已生成最终回答和可下载的 Markdown 解析产物。",
        })
        return {
            "success": True,
            "mode": "multimodal",
            "kind": "image",
            "filename": kwargs["filename"],
            "mime_type": kwargs["mime"],
            "answer": answer,
            "artifact": artifact.to_dict(),
            "web_requested": bool(enhancement.get("web_requested")),
            "web_enhanced": bool(enhancement.get("web_enhanced")),
            "web_reason": str(enhancement.get("web_reason") or ""),
            "web_query": str(enhancement.get("web_query") or ""),
            "search_results": list(enhancement.get("search_results") or []),
            "tool_call": enhancement.get("tool_call"),
            "provider_route": route_trace,
            "steps": steps,
        }

    def _process_audio(self, **kwargs: Any) -> Dict[str, Any]:
        transcript = self.llm.transcribe_audio(
            kwargs["content"], kwargs["mime"], language=kwargs["language"],
        )
        answer = transcript
        analysis = ""
        if kwargs["prompt"] and any(
            marker in kwargs["prompt"] for marker in ("总结", "提炼", "分析", "回答", "问题", "行动项", "待办", "翻译")
        ):
            analysis = self.llm.chat(
                [Message(
                    role="user",
                    content=(
                        f"用户要求：{kwargs['prompt']}\n\n"
                        f"语音转写：\n{transcript}\n\n"
                        "只根据转写回答；听不清或转写没有的信息要明确说明。"
                    ),
                )],
                system_prompt="你是严谨的语音记录整理助手。不得补充转写中不存在的事实。",
            )
            answer = f"## 语音转写\n\n{transcript}\n\n## 基于转写的回答\n\n{analysis}"
        extra_sections = f"\n## 基于转写的回答\n\n{analysis}\n" if analysis else ""
        markdown = self._markdown_document(
            title="语音转写",
            filename=kwargs["filename"],
            body=transcript,
            prompt=kwargs["prompt"],
            body_heading="转写正文",
            extra=f"- 语言：{kwargs['language']}\n",
        )
        if extra_sections:
            markdown += extra_sections
        if kwargs["prompt"] and not analysis:
            answer = f"## 语音转写\n\n{transcript}\n\n> 已按要求生成 Markdown 转写文档；附加问题可基于上面的转写继续提问。"
        enhancement = self._web_enhancement(kwargs["prompt"], answer, bool(kwargs.get("use_web")))
        answer = str(enhancement.get("answer") or answer).strip()
        if enhancement.get("web_enhanced"):
            markdown += f"\n## 联网核验\n\n{answer}\n"
        artifact = self._write_artifact(kwargs["user_id"], "语音转写", "audio", markdown)
        steps = [
            {
                "type": "Thought",
                "title": "识别附件任务",
                "content": "已识别为音频转写任务，并确定语言和整理要求。",
            },
            {
                "type": "Action",
                "title": "语音模型转写",
                "content": f"已使用语音模型完成 {kwargs['mime']} 音频转写。",
            },
        ]
        if analysis:
            steps.append({
                "type": "Action",
                "title": "整理转写内容",
                "content": "已严格依据转写正文处理用户的总结或分析要求。",
            })
        if kwargs.get("use_web"):
            steps.append({
                "type": "Retrieval",
                "title": "核验公开资料",
                "content": "已结合转写内容核验公开资料。" if enhancement.get("web_enhanced") else "已请求公开检索，本轮保留转写结果。",
            })
        steps.append({
            "type": "Observation",
            "title": "输出转写结果",
            "content": "已生成最终回答和可下载的 Markdown 转写产物。",
        })
        return {
            "success": True,
            "mode": "multimodal",
            "kind": "audio",
            "filename": kwargs["filename"],
            "mime_type": kwargs["mime"],
            "answer": answer,
            "transcript": transcript,
            "artifact": artifact.to_dict(),
            "web_requested": bool(enhancement.get("web_requested")),
            "web_enhanced": bool(enhancement.get("web_enhanced")),
            "web_reason": str(enhancement.get("web_reason") or ""),
            "web_query": str(enhancement.get("web_query") or ""),
            "search_results": list(enhancement.get("search_results") or []),
            "tool_call": enhancement.get("tool_call"),
            "steps": steps,
        }

    def _process_video(self, **kwargs: Any) -> Dict[str, Any]:
        """Analyze a short video as bounded keyframes plus an optional audio track."""
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            raise RuntimeError("视频解析组件 ffmpeg/ffprobe 未就绪")
        suffix = Path(kwargs["filename"]).suffix.lower() or ".mp4"
        prompt = kwargs["prompt"] or "请概括视频内容、时间线、画面重点和语音中的关键信息。"
        warnings: List[str] = []
        with tempfile.TemporaryDirectory(prefix="gewu-video-") as tmp:
            root = Path(tmp)
            source = root / f"source{suffix}"
            source.write_bytes(kwargs["content"])
            metadata = self._probe_video(ffprobe, source)
            duration = float(metadata.get("duration") or 0.0)
            if duration <= 0:
                raise ValueError("视频时长信息无效")
            if duration > MAX_VIDEO_SECONDS:
                raise ValueError(f"视频时长不能超过 {MAX_VIDEO_SECONDS // 60} 分钟")

            frame_count = max(1, min(MAX_VIDEO_FRAMES, int(duration // 20) + 2))
            timestamps = [duration * (index + 1) / (frame_count + 1) for index in range(frame_count)]
            frame_evidence = []
            for index, timestamp in enumerate(timestamps, 1):
                frame_path = root / f"frame-{index:02d}.jpg"
                command = [
                    ffmpeg, "-nostdin", "-loglevel", "error", "-y",
                    "-ss", f"{timestamp:.3f}", "-i", str(source),
                    "-frames:v", "1", "-vf", "scale='min(1280,iw)':-2", "-q:v", "3", str(frame_path),
                ]
                completed = subprocess.run(command, capture_output=True, timeout=60, check=False)
                if completed.returncode != 0 or not frame_path.is_file():
                    warnings.append(f"{self._format_timestamp(timestamp)} 关键帧提取失败")
                    continue
                try:
                    description = self.llm.analyze_image(
                        frame_path.read_bytes(),
                        "image/jpeg",
                        f"这是视频 {kwargs['filename']} 在 {self._format_timestamp(timestamp)} 的关键帧。"
                        f"用户要求：{prompt}。请只描述当前帧可见内容，不推断前后发生的事件。",
                    )
                except Exception as exc:
                    warnings.append(f"{self._format_timestamp(timestamp)} 关键帧解析失败：{type(exc).__name__}")
                    continue
                frame_evidence.append({
                    "timestamp_seconds": round(timestamp, 3),
                    "timestamp": self._format_timestamp(timestamp),
                    "answer": str(description or "").strip(),
                })

            transcript = ""
            if metadata.get("has_audio"):
                audio_path = root / "audio.wav"
                completed = subprocess.run(
                    [
                        ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
                        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio_path),
                    ],
                    capture_output=True,
                    timeout=120,
                    check=False,
                )
                if completed.returncode == 0 and audio_path.is_file() and audio_path.stat().st_size > 44:
                    try:
                        transcript = str(self.llm.transcribe_audio(
                            audio_path.read_bytes(), "audio/wav", language=kwargs["language"],
                        ) or "").strip()
                    except Exception as exc:
                        warnings.append(f"音轨转写失败：{type(exc).__name__}")
                else:
                    warnings.append("音轨提取失败")

        if not frame_evidence and not transcript:
            raise RuntimeError("视频中没有形成可用的关键帧或音轨证据")
        visual_text = "\n\n".join(
            f"[timestamp={item['timestamp']}]\n{item['answer']}" for item in frame_evidence
        ) or "（本轮没有可用关键帧）"
        transcript_text = transcript or "（视频没有可用音轨转写）"
        base_answer = self.llm.chat(
            [Message(
                role="user",
                content=(
                    f"用户要求：{prompt}\n\n<video_frames>\n{visual_text}\n</video_frames>\n\n"
                    f"<audio_transcript>\n{transcript_text[:20_000]}\n</audio_transcript>\n\n"
                    "请按时间线综合回答，分别标明画面证据和音轨证据；不同时间点的信息不要拼接成同一事件。"
                ),
            )],
            system_prompt=(
                "你是短视频证据分析助手。关键帧是离散采样，不代表中间所有画面；"
                "音轨转写可能有识别误差。只陈述证据支持的内容并保留时间位置。"
            ),
        )
        enhancement = self._web_enhancement(prompt, base_answer, bool(kwargs.get("use_web")))
        answer = str(enhancement.get("answer") or base_answer).strip()
        frame_index = "\n".join(
            f"- {item['timestamp']}：{item['answer'][:240]}" for item in frame_evidence
        )
        extra = (
            f"- 时长：{self._format_timestamp(duration)}\n"
            f"- 关键帧：{len(frame_evidence)}\n"
            f"- 音轨：{'已转写' if transcript else '无有效转写'}\n"
            + (f"- 提示：{'；'.join(warnings)}\n" if warnings else "")
            + f"\n## 关键帧索引\n\n{frame_index or '无'}\n"
            + (f"\n## 音轨转写\n\n{transcript}\n" if transcript else "")
        )
        markdown = self._markdown_document(
            title="视频解析", filename=kwargs["filename"], body=answer, prompt=prompt, extra=extra,
        )
        artifact = self._write_artifact(kwargs["user_id"], "视频解析", "video", markdown)
        steps = [
            {"type": "Thought", "title": "探测视频轨道", "content": f"视频时长 {self._format_timestamp(duration)}，已识别画面与音轨。"},
            {"type": "Action", "title": "抽取关键帧", "content": f"已均匀采样并解析 {len(frame_evidence)} 个关键帧。"},
            {"type": "Action", "title": "处理音轨", "content": "已完成音轨转写。" if transcript else "本轮没有有效音轨转写。"},
        ]
        if kwargs.get("use_web"):
            steps.append({
                "type": "Retrieval", "title": "核验公开资料",
                "content": "已在视频证据综合后核验公开资料。" if enhancement.get("web_enhanced") else "已请求公开检索，本轮保留视频证据。",
            })
        steps.append({"type": "Observation", "title": "形成视频摘要", "content": "已生成带时间位置的回答和 Markdown 产物。"})
        return {
            "success": True,
            "mode": "multimodal",
            "kind": "video",
            "filename": kwargs["filename"],
            "mime_type": kwargs["mime"],
            "answer": answer,
            "transcript": transcript,
            "duration_seconds": round(duration, 3),
            "frames": frame_evidence,
            "warnings": warnings,
            "parser": "ffmpeg-keyframe-audio-v1",
            "artifact": artifact.to_dict(),
            "web_requested": bool(enhancement.get("web_requested")),
            "web_enhanced": bool(enhancement.get("web_enhanced")),
            "web_reason": str(enhancement.get("web_reason") or ""),
            "web_query": str(enhancement.get("web_query") or ""),
            "search_results": list(enhancement.get("search_results") or []),
            "tool_call": enhancement.get("tool_call"),
            "steps": steps,
        }

    @staticmethod
    def _probe_video(ffprobe: str, source: Path) -> Dict[str, Any]:
        completed = subprocess.run(
            [
                ffprobe, "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                "-of", "json", str(source),
            ],
            capture_output=True,
            timeout=30,
            check=False,
        )
        if completed.returncode != 0:
            raise ValueError("视频容器读取失败")
        try:
            payload = json.loads(completed.stdout.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise ValueError("视频元数据读取失败") from exc
        streams = list(payload.get("streams") or [])
        return {
            "duration": float((payload.get("format") or {}).get("duration") or 0.0),
            "has_audio": any(str(stream.get("codec_type")) == "audio" for stream in streams),
        }

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        total = max(0, int(round(float(seconds or 0))))
        return f"{total // 60:02d}:{total % 60:02d}"

    def _write_artifact(self, user_id: str, title: str, kind: str, markdown: str) -> MultimodalArtifact:
        artifact_id = uuid.uuid4().hex
        filename = f"{title}_{artifact_id[:8]}.md"
        repository = self.workspace_repository
        if repository is not None and bool(getattr(repository, "enabled", False)):
            row = repository.stage(
                markdown.encode("utf-8"),
                owner_id=str(user_id or "default_user"),
                filename=filename,
                content_type="text/markdown; charset=utf-8",
                kind="artifact",
            )
            file_id = str(row.get("file_id") or "")
            saved = repository.mark(
                file_id,
                owner_id=str(user_id or "default_user"),
                status="available",
                metadata={
                    "source": "multimodal",
                    "media_kind": str(kind or ""),
                    "multimodal_artifact_id": artifact_id,
                },
            )
            path = repository.path_for(file_id, owner_id=str(user_id or "default_user"))
            if not saved or path is None:
                raise RuntimeError("多模态产物登记到文件工作区失败")
            return MultimodalArtifact(
                artifact_id,
                self._owner_hash(user_id),
                path,
                filename,
                kind,
                workspace_file_id=file_id,
            )
        owner_hash = self._owner_hash(user_id)
        root = self._owner_root(user_id)
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{artifact_id}.md"
        temp = root / f".{artifact_id}.tmp"
        temp.write_text(markdown, encoding="utf-8")
        os.replace(temp, path)
        return MultimodalArtifact(artifact_id, owner_hash, path, filename, kind)

    def _owner_root(self, user_id: str) -> Path:
        return self.output_root / f"user-{self._owner_hash(user_id)}"

    @staticmethod
    def _owner_hash(user_id: str) -> str:
        return hashlib.sha256(str(user_id or "default_user").encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _markdown_document(
        *,
        title: str,
        filename: str,
        body: str,
        prompt: str,
        body_heading: str = "分析结果",
        extra: str = "",
    ) -> str:
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        metadata = f"- 原文件：{filename}\n- 处理时间：{timestamp}\n{extra}"
        request = f"\n## 用户要求\n\n{prompt}\n" if prompt else ""
        return f"# {title}\n\n{metadata}{request}\n## {body_heading}\n\n{str(body or '').strip()}\n"

    @staticmethod
    def _normalized_mime(filename: str, content_type: str) -> str:
        mime = str(content_type or "").split(";", 1)[0].strip().lower()
        aliases = {"image/jpg": "image/jpeg", "audio/x-wav": "audio/wav"}
        mime = aliases.get(mime, mime)
        allowed = IMAGE_MIMES | AUDIO_MIMES | VIDEO_MIMES
        if mime not in allowed:
            guessed = str(mimetypes.guess_type(str(filename or ""))[0] or "").lower()
            mime = aliases.get(guessed, guessed)
        if mime not in allowed:
            raise ValueError("支持常见图片、MP3/WAV 音频和 MP4/MOV/WebM 视频")
        return mime

    @staticmethod
    def _media_kind(mime: str) -> str:
        if mime.startswith("image/"):
            return "image"
        if mime.startswith("video/"):
            return "video"
        return "audio"

    @staticmethod
    def _validate_signature(content: bytes, mime: str) -> None:
        signatures = {
            "image/jpeg": lambda b: b.startswith(b"\xff\xd8\xff"),
            "image/png": lambda b: b.startswith(b"\x89PNG\r\n\x1a\n"),
            "image/gif": lambda b: b.startswith((b"GIF87a", b"GIF89a")),
            "image/webp": lambda b: len(b) >= 12 and b[:4] == b"RIFF" and b[8:12] == b"WEBP",
            "image/bmp": lambda b: b.startswith(b"BM"),
            "audio/wav": lambda b: len(b) >= 12 and b[:4] == b"RIFF" and b[8:12] == b"WAVE",
            "audio/mpeg": lambda b: b.startswith(b"ID3") or (len(b) >= 2 and b[0] == 0xFF and (b[1] & 0xE0) == 0xE0),
            "audio/mp3": lambda b: b.startswith(b"ID3") or (len(b) >= 2 and b[0] == 0xFF and (b[1] & 0xE0) == 0xE0),
            "video/mp4": lambda b: len(b) >= 12 and b[4:8] == b"ftyp",
            "video/quicktime": lambda b: len(b) >= 12 and b[4:8] == b"ftyp",
            "video/x-m4v": lambda b: len(b) >= 12 and b[4:8] == b"ftyp",
            "video/webm": lambda b: b.startswith(b"\x1aE\xdf\xa3"),
        }
        validator = signatures.get(mime)
        if validator is None or not validator(content):
            raise ValueError("附件内容与声明的文件类型不一致")
