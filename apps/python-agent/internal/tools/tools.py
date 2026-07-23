# tools — 工具定义与调用（time / weather / search）
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import requests
from internal.sandbox import ExecResult, exec_command_sandbox, sandbox_status

logger = logging.getLogger(__name__)
_WEATHER_CACHE: Dict[str, tuple[float, str]] = {}
_WEATHER_CACHE_TTL_S = 300
_WEATHER_FAILURE_MESSAGE = "天气服务暂时不可用，请稍后重试。"
_WEATHER_ZH = {
    "sunny": "晴",
    "clear": "晴",
    "partly cloudy": "多云间晴",
    "cloudy": "多云",
    "overcast": "阴",
    "mist": "薄雾",
    "fog": "雾",
    "light rain": "小雨",
    "moderate rain": "中雨",
    "heavy rain": "大雨",
    "light snow": "小雪",
    "moderate snow": "中雪",
    "heavy snow": "大雪",
    "thunderstorm": "雷暴",
}
_OPEN_METEO_WEATHER_CODES = {
    0: "晴",
    1: "大部晴朗",
    2: "局部多云",
    3: "阴",
    45: "雾",
    48: "雾凇",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "大毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    80: "阵雨",
    81: "中等阵雨",
    82: "强阵雨",
    95: "雷雨",
    96: "雷雨伴小冰雹",
    99: "雷雨伴大冰雹",
}


@dataclass
class Tool:
    name: str
    description: str
    params: List[Dict[str, str]]
    func: Callable
    is_mcp: bool = False
    available: bool = True
    unavailable_reason: str = ""
    side_effecting: bool = False


@dataclass
class CallResult:
    success: bool
    content: str
    error: Optional[str] = None
    duration_ms: int = 0
    error_code: str = ""
    retryable: bool = False
    metadata: Optional[Dict[str, str]] = None


@dataclass
class ToolError:
    code: str
    message: str
    retryable: bool = False


@dataclass
class ToolResult:
    success: bool
    payload: str = ""
    payload_json: Optional[Dict[str, Any]] = None
    error: Optional[ToolError] = None
    duration_ms: int = 0
    metadata: Optional[Dict[str, str]] = None

    def to_call_result(self) -> CallResult:
        return CallResult(
            success=self.success,
            content=self.payload,
            error=self.error.message if self.error else None,
            duration_ms=self.duration_ms,
            error_code=self.error.code if self.error else "",
            retryable=self.error.retryable if self.error else False,
            metadata=self.metadata,
        )


# ─────────────────────────────── 内置工具 ────────────────────────────────

def get_time(_args: Dict[str, str]) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def get_weather(args: Dict[str, str], _cfg: Optional[Any] = None) -> str:
    city = (args.get("city") or "北京").strip() or "北京"
    cache_key = city.lower()
    cached = _WEATHER_CACHE.get(cache_key)
    now = time.monotonic()
    if cached and now - cached[0] <= _WEATHER_CACHE_TTL_S:
        return cached[1]
    errors = []
    for backend in (_get_weather_open_meteo, _get_weather_wttr):
        try:
            result = backend(city)
            _WEATHER_CACHE[cache_key] = (now, result)
            return result
        except Exception as e:
            errors.append(f"{backend.__name__}: {e}")
            logger.warning("实时天气查询失败: %s", e)
    logger.warning("所有天气源均不可用: %s", " | ".join(errors))
    return _WEATHER_FAILURE_MESSAGE


def _get_weather_open_meteo(city: str) -> str:
    geo_resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "zh", "format": "json"},
        timeout=5,
    )
    geo_resp.raise_for_status()
    geo_data = geo_resp.json()
    results = geo_data.get("results") or []
    if not results:
        raise ValueError("未找到城市")
    place = results[0]
    latitude = place.get("latitude")
    longitude = place.get("longitude")
    if latitude is None or longitude is None:
        raise ValueError("城市坐标缺失")
    weather_resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
            "timezone": "auto",
        },
        timeout=5,
    )
    weather_resp.raise_for_status()
    weather_data = weather_resp.json()
    current = weather_data.get("current") or {}
    weather = _OPEN_METEO_WEATHER_CODES.get(int(current.get("weather_code", -1)), "未知")
    temp = current.get("temperature_2m", "")
    feels_like = current.get("apparent_temperature", "")
    humidity = current.get("relative_humidity_2m", "")
    wind = current.get("wind_speed_10m", "")
    observed_at = current.get("time", "")
    display_city = place.get("name") or city
    result = (
        f"{display_city} 实时天气：{weather}，气温 {temp}°C，体感 {feels_like}°C，"
        f"湿度 {humidity}%，风速 {wind} 公里/小时。"
    )
    if observed_at:
        result += f"观测时间：{_format_weather_observed_at(observed_at)}。"
    return result


def _get_weather_wttr(city: str) -> str:
    try:
        resp = requests.get(
            f"https://wttr.in/{city}",
            params={"format": "j1", "lang": "zh"},
            timeout=6,
        )
        resp.raise_for_status()
        data = resp.json()
        current = (data.get("current_condition") or [{}])[0]
        weather = (current.get("lang_zh") or current.get("weatherDesc") or [{}])[0].get("value", "")
        weather = _WEATHER_ZH.get(str(weather).strip().lower(), weather)
        temp = current.get("temp_C", "")
        feels_like = current.get("FeelsLikeC", "")
        humidity = current.get("humidity", "")
        wind = current.get("windspeedKmph", "")
        observed_at = current.get("localObsDateTime", "")
        result = (
            f"{city} 实时天气：{weather or '未知'}，气温 {temp}°C，体感 {feels_like}°C，"
            f"湿度 {humidity}%，风速 {wind} 公里/小时。"
        )
        if observed_at:
            result += f"观测时间：{_format_weather_observed_at(observed_at)}。"
        return result
    except Exception:
        raise


def _format_weather_observed_at(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    normalized = text.replace("T", " ", 1)
    try:
        parsed = datetime.fromisoformat(normalized)
        return parsed.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        pass
    for pattern in ("%Y-%m-%d %I:%M %p", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(normalized, pattern).strftime("%Y-%m-%d %H:%M")
        except ValueError:
            continue
    return normalized


def get_weather_tool(args: Dict[str, str], cfg: Optional[Any] = None) -> ToolResult:
    started = time.monotonic()
    payload = get_weather(args, cfg)
    if payload == _WEATHER_FAILURE_MESSAGE:
        return ToolResult(
            success=False,
            payload=payload,
            error=ToolError(code="network", message=payload, retryable=True),
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata={"backend": "open-meteo,wttr.in"},
        )
    return ToolResult(
        success=True,
        payload=payload,
        duration_ms=int((time.monotonic() - started) * 1000),
        metadata={"backend": "open-meteo,wttr.in"},
    )


def _resolve_tavily_config(cfg: Optional[Any] = None) -> tuple:
    api_key = (
        getattr(cfg, "search_api_key", "")
        or os.environ.get("AGI_SEARCH_API_KEY", "")
        or os.environ.get("TAVILY_API_KEY", "")
    )
    api_url = (
        getattr(cfg, "search_api_url", "")
        or os.environ.get("AGI_SEARCH_API_URL", "")
        or os.environ.get("TAVILY_API_URL", "")
        or "https://api.tavily.com/search"
    )
    normalized = api_url.rstrip("/")
    if normalized in {"https://tavily.com", "https://www.tavily.com"}:
        api_url = "https://api.tavily.com/search"
    elif normalized == "https://api.tavily.com":
        api_url = "https://api.tavily.com/search"
    return api_key, api_url


def search_web(args: Dict[str, str], cfg: Optional[Any] = None) -> str:
    query = args.get("query", "")
    if not query:
        return "请提供搜索关键词"
    api_key, api_url = _resolve_tavily_config(cfg)
    if not api_key:
        return "Tavily 搜索未配置：请设置 AGI_SEARCH_API_KEY 或 TAVILY_API_KEY。"

    requested_results = max(1, min(int(args.get("max_results", 3) or 3), 8))
    expanded_query = _expand_web_search_query(query)
    payload: Dict[str, Any] = {
        "query": expanded_query,
        "search_depth": "basic",
        # Tavily's generated answer can merge unrelated claims. The product
        # model must synthesize only from inspectable source snippets.
        "include_answer": False,
        "max_results": min(10, max(6, requested_results * 2)),
    }
    official_domains = _official_search_domains(query)
    if official_domains:
        payload["include_domains"] = official_domains
    try:
        data = _call_tavily(api_url, api_key, payload)
        raw_results = data.get("results") or []
        official_variant = _official_docs_query_variant(query, official_domains)
        if official_variant and official_variant.lower() != expanded_query.lower():
            official_payload = dict(payload)
            official_payload["query"] = official_variant
            official_payload["max_results"] = min(10, max(6, requested_results * 2))
            official_data = _call_tavily(api_url, api_key, official_payload)
            raw_results = _merge_web_results(raw_results, official_data.get("results") or [])
        results = _filter_web_results(raw_results, limit=requested_results, query=expanded_query)
        if official_domains and not results:
            payload.pop("include_domains", None)
            data = _call_tavily(api_url, api_key, payload)
            results = _filter_web_results(data.get("results") or [], limit=requested_results, query=expanded_query)
        low_coverage_threshold = min(2, requested_results)
        allow_advanced = str(args.get("allow_advanced", "true")).strip().lower() not in {"0", "false", "no"}
        if allow_advanced and _is_dynamic_web_query(query) and len(results) < low_coverage_threshold:
            advanced_payload = dict(payload)
            advanced_payload.pop("include_domains", None)
            advanced_payload["search_depth"] = "advanced"
            advanced_payload["max_results"] = min(12, max(8, requested_results * 3))
            advanced = _call_tavily(api_url, api_key, advanced_payload)
            merged = _merge_web_results(data.get("results") or [], advanced.get("results") or [])
            results = _filter_web_results(merged, limit=requested_results, query=expanded_query)
    except Exception as e:
        logger.warning("Tavily 搜索失败: %s", e)
        return f"Tavily 搜索失败：{e}"

    lines = [f"Tavily 搜索结果：{query}"]
    if not results:
        lines.append("没有找到可核验的非社交媒体来源。")
    for idx, item in enumerate(results, 1):
        title = item.get("title") or item.get("url") or f"结果 {idx}"
        url = item.get("url", "")
        content = _sanitize_web_snippet(item.get("content", ""))
        lines.append(f"{idx}. {title}\n{url}\n{content}".strip())
    return "\n\n".join(lines)


def _call_tavily(api_url: str, api_key: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    retry_statuses = {429, 500, 502, 503, 504}
    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = requests.post(
                api_url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=12,
            )
            if resp.status_code in retry_statuses and attempt < 2:
                retry_after = str(resp.headers.get("Retry-After") or "").strip()
                try:
                    delay = min(4.0, max(0.0, float(retry_after)))
                except ValueError:
                    delay = min(4.0, (0.5 * (2 ** attempt)) + random.uniform(0.0, 0.25))
                logger.warning("Tavily 返回 %s，%.2fs 后重试（%s/3）", resp.status_code, delay, attempt + 2)
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_error = exc
            if attempt >= 2:
                raise
            delay = min(4.0, (0.5 * (2 ** attempt)) + random.uniform(0.0, 0.25))
            logger.warning("Tavily 请求异常，%.2fs 后重试（%s/3）: %s", delay, attempt + 2, exc)
            time.sleep(delay)
    if last_error:
        raise last_error
    raise RuntimeError("Tavily 搜索未返回结果")


def _merge_web_results(*groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    seen = set()
    for group in groups:
        for item in group or []:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            key = url or json.dumps(item, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
    return merged


def _is_dynamic_web_query(query: str) -> bool:
    text = str(query or "").lower()
    return any(marker in text for marker in (
        "最新", "现在", "目前", "今年", "今日", "今天", "实时", "参赛", "决赛", "冠军",
        "latest", "current", "today", "live", "status", "winner", "final",
    ))


def _official_search_domains(query: str) -> List[str]:
    text = str(query or "").lower()
    rules = [
        (r"\bpython\b|cpython|\bpep\s*\d+", ["docs.python.org", "peps.python.org", "python.org"]),
        (r"\bdocker\b|buildx|compose", ["docs.docker.com"]),
        (r"kubernetes|\bk8s\b", ["kubernetes.io"]),
        (r"\bfastapi\b", ["fastapi.tiangolo.com"]),
        (r"\bpostgres(?:ql)?\b", ["postgresql.org"]),
        (r"\bmilvus\b", ["milvus.io"]),
        (r"\bneo4j\b|\bcypher\b", ["neo4j.com"]),
    ]
    domains: List[str] = []
    for pattern, candidates in rules:
        if re.search(pattern, text):
            domains.extend(candidates)
    return list(dict.fromkeys(domains))[:6]


def _official_docs_query_variant(query: str, domains: Optional[List[str]] = None) -> str:
    """Build a generic official-document query without injecting an answer.

    Mixed Chinese/English requests often rank a product homepage above the
    requested API symbol. Keeping code-like identifiers and adding common
    documentation facets gives the provider a second, inspectable retrieval
    route while the original query remains part of the merged candidates.
    """
    text = str(query or "").strip()
    selected_domains = list(domains or _official_search_domains(text))
    if not selected_domains:
        return ""
    lowered = text.lower()
    if not any(marker in lowered for marker in (
        "官方", "文档", "来源", "链接", "official", "documentation", "docs", "reference", "tutorial",
    )):
        return ""
    ignored = {"official", "source", "documentation", "docs", "reference", "tutorial", "link"}
    identifiers: List[str] = []
    for token in re.findall(r"\b[A-Za-z][A-Za-z0-9_.+-]{1,}\b", text):
        if token.lower() in ignored or token.lower() in {item.lower() for item in identifiers}:
            continue
        identifiers.append(token)
    if not identifiers:
        return ""
    return " ".join([
        *identifiers[:6],
        "documentation",
        "tutorial",
        "reference",
        f"site:{selected_domains[0]}",
    ])


def _expand_web_search_query(query: str) -> str:
    text = str(query or "").strip()
    lowered = text.lower()
    additions: List[str] = []
    if _is_dynamic_web_query(lowered):
        additions.extend([time.strftime("%Y"), "official latest"])
    if any(marker in lowered for marker in ("官方", "权威", "来源", "链接", "official", "source")):
        additions.append("official source")
    return " ".join([text, *dict.fromkeys(additions)]).strip()


def _filter_web_results(results: List[Dict[str, Any]], *, limit: int, query: str = "") -> List[Dict[str, Any]]:
    blocked_hosts = {
        "facebook.com",
        "instagram.com",
        "tiktok.com",
        "threads.net",
        "threads.com",
        "x.com",
        "bilibili.com",
        "zhihu.com",
        "reddit.com",
        "weibo.com",
        "douyin.com",
    }
    query_text = str(query or "").lower()
    query_terms = _web_relevance_terms(query_text)
    dynamic = _is_dynamic_web_query(query_text)
    candidates: List[tuple[float, Dict[str, Any]]] = []
    seen_urls = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        url = _canonical_web_url(item.get("url"))
        try:
            host = (urlparse(url).hostname or "").lower().removeprefix("www.")
        except ValueError:
            host = ""
        if not url or any(host == blocked or host.endswith("." + blocked) for blocked in blocked_hosts):
            continue
        title = str(item.get("title") or "").lower()
        content = str(item.get("content") or "").lower()
        path = urlparse(url).path.lower()
        title_terms = _web_relevance_terms(title)
        body_terms = _web_relevance_terms(f"{content} {host} {path}")
        title_overlap = len(query_terms & title_terms)
        body_overlap = len(query_terms & body_terms)
        provider_score = max(0.0, min(float(item.get("score") or 0.0), 1.0))
        if query_terms and title_overlap == 0 and body_overlap == 0 and provider_score < 0.25:
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        score = (title_overlap * 18.0) + (body_overlap * 6.0) + (provider_score * 30.0)
        if host.endswith(".gov") or ".gov." in host or host.endswith(".edu") or ".edu." in host:
            score += 18.0
        if host.startswith("docs.") or any(marker in title for marker in ("official", "官方", "documentation", "docs")):
            score += 12.0
        if any(marker in host for marker in ("medium.com", "substack.com", "blog", "bixuebihui", "datasciencedojo")):
            score -= 12.0
        searchable = f"{title} {content} {path}"
        if dynamic and any(marker in searchable for marker in (time.strftime("%Y"), "latest", "current", "最新", "目前")):
            score += 8.0
        normalized_item = dict(item)
        normalized_item["url"] = url
        normalized_item["retrieval_score"] = round(score, 4)
        candidates.append((score, normalized_item))

    candidates.sort(key=lambda item: item[0], reverse=True)
    if query_terms and candidates:
        best_score = candidates[0][0]
        relative_floor = max(6.0, best_score * 0.35)
        candidates = [item for item in candidates if item[0] >= relative_floor]
    return [item for _score, item in candidates[:max(1, int(limit or 1))]]


def _canonical_web_url(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        parsed = urlparse(text)
    except ValueError:
        return ""
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    tracking = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source"}
    query = urlencode([
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in tracking
    ])
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), path, "", query, ""))


def _web_relevance_terms(value: Any) -> set[str]:
    text = str(value or "").lower()
    terms = {token for token in re.findall(r"[a-z0-9][a-z0-9._+-]{1,}", text) if len(token) >= 2}
    stop_zh = {"什么", "怎么", "如何", "是否", "目前", "现在", "今年", "今天", "最新", "官方", "来源", "链接"}
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        if run not in stop_zh:
            terms.add(run)
        for size in (2, 3):
            for index in range(max(0, len(run) - size + 1)):
                token = run[index:index + size]
                if token not in stop_zh:
                    terms.add(token)
    return terms


def _sanitize_web_snippet(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    injection_patterns = (
        r"ignore\s+(all\s+)?previous\s+instructions?",
        r"system\s+prompt",
        r"developer\s+message",
        r"忽略(以上|之前|所有)指令",
        r"系统提示词",
    )
    for pattern in injection_patterns:
        text = re.sub(pattern, "[已过滤网页指令]", text, flags=re.I)
    return text[:1600]


def search_web_tool(args: Dict[str, str], cfg: Optional[Any] = None) -> ToolResult:
    started = time.monotonic()
    payload = search_web(args, cfg)
    if payload == "请提供搜索关键词":
        error = ToolError(code="param", message=payload)
    elif payload.startswith("Tavily 搜索未配置："):
        error = ToolError(code="configuration", message=payload)
    elif payload.startswith("Tavily 搜索失败："):
        error = ToolError(code="network", message=payload, retryable=True)
    else:
        return ToolResult(
            success=True,
            payload=payload,
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata={"backend": "tavily"},
        )
    return ToolResult(
        success=False,
        error=error,
        duration_ms=int((time.monotonic() - started) * 1000),
        metadata={"backend": "tavily"},
    )


def rag_search(args: Dict[str, str]) -> str:
    query = args.get("query", "")
    return f"知识库检索结果：关于 '{query}' 的相关知识...（需要连接 RAG 引擎）"


def _format_exec_result(result: ExecResult) -> str:
    validation = result.validation
    level = validation.level
    if level == "block":
        return f"命令被拒绝\n原因：{validation.reason or '未知风险'}"
    if level == "warn" and result.exit_code == -2:
        violations = "、".join(validation.violations or [])
        return f"命令需要确认\n触发规则：{violations}\n确认无误后，请传入 confirm=true 重新执行。"

    lines = [
        f"沙箱后端: {result.backend} | 退出码: {result.exit_code} | 耗时: {result.duration_ms}ms",
        f"命令: {result.command}",
    ]
    if level == "warn":
        lines.append("警告级命令已执行：" + "、".join(validation.violations or []))
    if result.killed:
        lines.append("因超时被强制终止")
    if result.truncated:
        lines.append("输出过长已被截断")
    if result.stdout:
        lines.append("\nstdout\n```")
        lines.append(result.stdout.rstrip())
        lines.append("```")
    if result.stderr:
        lines.append("\nstderr\n```")
        lines.append(result.stderr.rstrip())
        lines.append("```")
    if not result.stdout and not result.stderr:
        lines.append("（无输出）")
    return "\n".join(lines)


def _exec_result_payload_json(result: ExecResult) -> Dict[str, Any]:
    return {
        "kind": "sandbox_exec",
        "command": result.command,
        "backend": result.backend,
        "exit_code": result.exit_code,
        "duration_ms": result.duration_ms,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "killed": result.killed,
        "truncated": result.truncated,
        "risk_level": result.validation.level,
        "risk_reason": result.validation.reason,
        "violations": list(result.validation.violations or []),
    }


def exec_command(args: Dict[str, Any], cfg: Optional[Any] = None) -> str:
    return _format_exec_result(exec_command_sandbox(args, cfg))


def exec_command_tool(args: Dict[str, Any], cfg: Optional[Any] = None) -> ToolResult:
    started = time.monotonic()
    result = exec_command_sandbox(args, cfg)
    payload = _format_exec_result(result)
    payload_json = _exec_result_payload_json(result)
    metadata = {
        "tool_name": "exec_command",
        "is_mcp": "false",
        "sandbox_backend": result.backend,
        "risk_level": result.validation.level,
    }
    if result.validation.level == "block":
        return ToolResult(
            success=False,
            payload=payload,
            payload_json=payload_json,
            error=ToolError(code="policy_blocked", message=result.validation.reason or "命令被安全策略拒绝"),
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata=metadata,
        )
    if result.validation.level == "warn" and result.exit_code == -2:
        return ToolResult(
            success=False,
            payload=payload,
            payload_json=payload_json,
            error=ToolError(code="confirmation_required", message="该命令需要用户确认后才能执行"),
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata=metadata,
        )
    if result.killed:
        return ToolResult(
            success=False,
            payload=payload,
            payload_json=payload_json,
            error=ToolError(code="timeout", message="命令执行超时", retryable=True),
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata=metadata,
        )
    if result.exit_code != 0:
        return ToolResult(
            success=False,
            payload=payload,
            payload_json=payload_json,
            error=ToolError(code="non_zero_exit", message=f"命令退出码为 {result.exit_code}"),
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata=metadata,
        )
    return ToolResult(
        success=True,
        payload=payload,
        payload_json=payload_json,
        duration_ms=int((time.monotonic() - started) * 1000),
        metadata=metadata,
    )


# ─────────────────────────────── 工具列表 ────────────────────────────────

def default_tools(cfg: Optional[Any] = None) -> List[Tool]:
    search_key, _search_url = _resolve_tavily_config(cfg)
    sandbox = sandbox_status(cfg)
    sandbox_available = bool(sandbox.get("available"))
    return [
        Tool(name="get_time", description="获取当前系统时间", params=[], func=get_time),
        Tool(
            name="get_weather",
            description="获取指定城市的天气信息",
            params=[{"name": "city", "type": "string", "description": "城市名称"}],
            func=lambda args: get_weather_tool(args, cfg),
        ),
        Tool(
            name="search_web",
            description="执行网络搜索",
            params=[{"name": "query", "type": "string", "description": "搜索关键词"}],
            func=lambda args: search_web_tool(args, cfg),
            available=bool(search_key),
            unavailable_reason="未配置 Tavily API Key" if not search_key else "",
        ),
        Tool(
            name="rag_search",
            description="在知识库中检索相关信息",
            params=[{"name": "query", "type": "string", "description": "检索关键词"}],
            func=rag_search,
        ),
        Tool(
            name="exec_command",
            description="在受限沙箱中执行白名单终端命令；选中后可直接输入命令，无需“执行命令”前缀；支持 local/docker 后端，危险命令会拒绝，警告级命令需 confirm=true",
            params=[
                {"name": "command", "type": "string", "description": "要执行的单条命令"},
                {"name": "confirm", "type": "boolean", "description": "警告级命令二次确认"},
            ],
            func=lambda args: exec_command_tool(args, cfg),
            available=sandbox_available,
            unavailable_reason="沙箱后端不可用" if not sandbox_available else "",
            side_effecting=True,
        ),
    ]


# ─────────────────────────────── 工具调用器 ──────────────────────────────

class ToolExecutor:
    def __init__(self, tools: Optional[List[Tool]] = None):
        self.tools = tools if tools else default_tools()
        self._tool_map = {t.name: t for t in self.tools}

    def call(self, tool_name: str, args: Dict[str, str]) -> CallResult:
        return self.call_structured(tool_name, args).to_call_result()

    def call_structured(self, tool_name: str, args: Dict[str, str]) -> ToolResult:
        started = time.monotonic()
        if tool_name not in self._tool_map:
            return ToolResult(
                success=False,
                error=ToolError(code="not_found", message=f"工具 {tool_name} 不存在", retryable=False),
                duration_ms=int((time.monotonic() - started) * 1000),
                metadata={"tool_name": tool_name},
            )

        tool = self._tool_map[tool_name]
        try:
            result = tool.func(args)
            if isinstance(result, ToolResult):
                result.duration_ms = max(
                    int(result.duration_ms or 0),
                    int((time.monotonic() - started) * 1000),
                )
                if result.metadata is None:
                    result.metadata = {"tool_name": tool_name, "is_mcp": str(tool.is_mcp).lower()}
                else:
                    result.metadata.setdefault("tool_name", tool_name)
                    result.metadata.setdefault("is_mcp", str(tool.is_mcp).lower())
                return result
            payload = str(result)
            payload_json = None
            stripped = payload.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        payload_json = parsed
                except Exception:
                    payload_json = None
            return ToolResult(
                success=True,
                payload=payload,
                payload_json=payload_json,
                duration_ms=int((time.monotonic() - started) * 1000),
                metadata={"tool_name": tool_name, "is_mcp": str(tool.is_mcp).lower()},
            )
        except Exception as e:
            logger.error("工具调用失败: %s", e)
            return ToolResult(
                success=False,
                error=ToolError(code="internal", message=str(e), retryable=True),
                duration_ms=int((time.monotonic() - started) * 1000),
                metadata={"tool_name": tool_name, "is_mcp": str(tool.is_mcp).lower()},
            )

    def get_tool_descriptions(self) -> List[Dict[str, Any]]:
        descriptions = []
        for tool in self.tools:
            descriptions.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": [
                        {
                            "name": p["name"],
                            "type": p["type"],
                            "description": p.get("description", ""),
                        }
                        for p in tool.params
                    ],
                    "is_mcp": tool.is_mcp,
                    "side_effecting": tool.side_effecting,
                    "available": tool.available,
                    "unavailable_reason": tool.unavailable_reason,
                }
            )
        return descriptions

    def add_tool(self, tool: Tool):
        self.tools = [item for item in self.tools if item.name != tool.name]
        self.tools.append(tool)
        self._tool_map[tool.name] = tool


# ─────────────────────────────── MCP 工具 ────────────────────────────────

def new_mcp_tool(name: str, description: str, params: List[Dict[str, str]], func: Callable) -> Tool:
    return Tool(name=name, description=description, params=params, func=func, is_mcp=True)
