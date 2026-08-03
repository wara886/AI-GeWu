# tools — 工具定义与调用（time / weather / search）
import json
import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

import requests
from internal.sandbox import ExecResult, exec_command_sandbox, sandbox_status
from internal.tools.web_source_acquisition import WebSourceSnapshotCache

logger = logging.getLogger(__name__)
_WEATHER_CACHE: Dict[str, tuple[float, str]] = {}
_WEATHER_CACHE_TTL_S = 300
_WEATHER_FAILURE_MESSAGE = "天气服务暂时不可用，请稍后重试。"
_WEB_SOURCE_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "web_source_policy.json"
_WEB_SOURCE_POLICY_CACHE: Optional[Dict[str, Any]] = None
_WEB_SOURCE_POLICY_LOCK = threading.Lock()
_PUBLIC_METADATA_CACHE: Dict[str, tuple[float, List[Dict[str, Any]]]] = {}
_PUBLIC_METADATA_CACHE_TTL_S = 300
_PUBLIC_METADATA_LOCK = threading.Lock()
_TRUSTED_PUBLIC_METADATA_ADAPTERS = {"official_document", "openalex_doi"}
_TAVILY_KEY_POOL_LOCK = threading.Lock()
_TAVILY_KEY_POOL_STATE: Dict[tuple[str, ...], Dict[str, Any]] = {}
_TAVILY_CALL_CONTEXT = threading.local()
_TAVILY_DISABLE_KEY_STATUSES = {401, 403, 432}
_TAVILY_RETRY_STATUSES = {429, 500, 502, 503, 504}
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
    payload_json: Optional[Dict[str, Any]] = None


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
            payload_json=self.payload_json,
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


def _normalize_tavily_keys(value: Any) -> List[str]:
    if isinstance(value, str):
        raw_keys = value.split(",")
    elif isinstance(value, (list, tuple)):
        raw_keys = value
    else:
        raw_keys = []
    keys: List[str] = []
    seen = set()
    for item in raw_keys:
        key = str(item or "").strip()
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def _resolve_tavily_keys(cfg: Optional[Any] = None) -> List[str]:
    if cfg is not None:
        configured_pool = _normalize_tavily_keys(getattr(cfg, "search_api_keys", []))
        if configured_pool:
            return configured_pool
        configured_key = str(getattr(cfg, "search_api_key", "") or "").strip()
        if configured_key:
            return [configured_key]
    env_pool = _normalize_tavily_keys(
        os.environ.get("AGI_SEARCH_API_KEYS", "") or os.environ.get("TAVILY_API_KEYS", "")
    )
    if env_pool:
        return env_pool
    env_key = str(
        os.environ.get("AGI_SEARCH_API_KEY", "") or os.environ.get("TAVILY_API_KEY", "")
    ).strip()
    return [env_key] if env_key else []


def _resolve_tavily_config(cfg: Optional[Any] = None) -> tuple:
    api_keys = _resolve_tavily_keys(cfg)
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
    return (api_keys[0] if api_keys else ""), api_url


def _tavily_key_candidates(api_keys: List[str]) -> List[int]:
    pool_id = tuple(api_keys)
    with _TAVILY_KEY_POOL_LOCK:
        state = _TAVILY_KEY_POOL_STATE.setdefault(pool_id, {"active_index": 0, "disabled": set()})
        disabled = set(state["disabled"])
        start = int(state["active_index"]) % len(api_keys)
        return [
            index
            for offset in range(len(api_keys))
            if (index := (start + offset) % len(api_keys)) not in disabled
        ]


def _update_tavily_key_state(
    api_keys: List[str],
    index: int,
    *,
    disable: bool = False,
    advance: bool = False,
) -> None:
    pool_id = tuple(api_keys)
    with _TAVILY_KEY_POOL_LOCK:
        state = _TAVILY_KEY_POOL_STATE.setdefault(pool_id, {"active_index": 0, "disabled": set()})
        if disable:
            state["disabled"].add(index)
        for offset in range(len(api_keys)):
            candidate = (index + offset + (1 if disable or advance else 0)) % len(api_keys)
            if candidate not in state["disabled"]:
                state["active_index"] = candidate
                return


def _provider_http_request_count(rows: List[Dict[str, Any]]) -> int:
    return sum(max(0, int(row.get("http_request_count", 1) or 0)) for row in rows)


def _web_source_snapshot_cache(cfg: Optional[Any]) -> Optional[WebSourceSnapshotCache]:
    if not bool(getattr(cfg, "web_source_cache_enabled", False)):
        return None
    return WebSourceSnapshotCache(
        str(getattr(cfg, "web_source_cache_dir", "") or ".cache/web-source"),
        dynamic_ttl_s=int(getattr(cfg, "web_source_cache_dynamic_ttl_s", 120) or 120),
        static_ttl_s=int(getattr(cfg, "web_source_cache_static_ttl_s", 900) or 900),
    )


def _search_web_response(args: Dict[str, str], cfg: Optional[Any] = None) -> tuple[str, Dict[str, Any]]:
    query = args.get("query", "")
    if not query:
        message = "请提供搜索关键词"
        return message, {"kind": "web_search_result", "query": "", "results": [], "provider_request_count": 0}
    api_keys = _resolve_tavily_keys(cfg)
    _api_key, api_url = _resolve_tavily_config(cfg)
    if not api_keys:
        message = "Tavily 搜索未配置：请设置 AGI_SEARCH_API_KEYS 或 TAVILY_API_KEYS。"
        return message, {"kind": "web_search_result", "query": query, "results": [], "provider_request_count": 0}

    requested_results = max(1, min(int(args.get("max_results", 3) or 3), 8))
    authority_budget_enabled = bool(getattr(cfg, "web_authority_budget_enabled", False))
    expanded_query = _expand_web_search_query(query)
    payload: Dict[str, Any] = {
        "query": expanded_query,
        "search_depth": "basic",
        # Tavily's generated answer can merge unrelated claims. The product
        # model must synthesize only from inspectable source snippets.
        "include_answer": False,
        "max_results": min(10, max(6, requested_results * 2)),
    }
    official_domains = _official_search_domains(
        query,
        reputation_policy_enabled=authority_budget_enabled,
    )
    if official_domains:
        payload["include_domains"] = official_domains
    provider_requests: List[Dict[str, Any]] = []
    public_metadata_diagnostics: List[Dict[str, Any]] = []
    official_variant_decision = "not_applicable"
    source_cache = _web_source_snapshot_cache(cfg)
    source_cache_dynamic = _is_dynamic_web_query(query)
    source_cache_identity = str(args.get("cache_identity") or "").strip()

    def call_provider(request_payload: Dict[str, Any], reason: str) -> Dict[str, Any]:
        request_diagnostic = {
            "reason": reason,
            "search_depth": str(request_payload.get("search_depth") or "basic"),
            "domain_restricted": bool(request_payload.get("include_domains")),
        }
        provider_requests.append(request_diagnostic)
        _TAVILY_CALL_CONTEXT.metadata = {}
        try:
            if source_cache is not None:
                try:
                    request_identity = (
                        f"{source_cache_identity}:{reason}" if source_cache_identity else ""
                    )
                    lookup = source_cache.lookup(
                        "tavily",
                        api_url,
                        request_payload,
                        request_identity=request_identity,
                    )
                    request_diagnostic.update(lookup.provenance)
                    if lookup.response is not None:
                        return lookup.response
                except Exception as exc:
                    logger.warning("Web 来源快照读取失败，回退实时检索: %s", type(exc).__name__)
                    request_diagnostic.update({
                        "source_acquisition": "cache_miss",
                        "source_cache_enabled": True,
                        "source_cache_hit": False,
                        "source_cache_reason": "cache_read_error",
                        "source_cache_error": type(exc).__name__,
                    })
            else:
                request_diagnostic.update({
                    "source_acquisition": "live_uncached",
                    "source_cache_enabled": False,
                    "source_cache_hit": False,
                })
            response = _call_tavily(api_url, api_keys, request_payload)
            if source_cache is not None:
                try:
                    request_diagnostic.update(source_cache.store(
                        "tavily",
                        api_url,
                        request_payload,
                        response,
                        dynamic=source_cache_dynamic,
                        request_identity=request_identity,
                    ))
                except Exception as exc:
                    logger.warning("Web 来源快照写入失败，不影响实时结果: %s", type(exc).__name__)
                    request_diagnostic.update({
                        "source_acquisition": "live_uncached",
                        "source_cache_enabled": True,
                        "source_cache_hit": False,
                        "source_cache_reason": "cache_write_error",
                        "source_cache_error": type(exc).__name__,
                    })
            return response
        finally:
            metadata = dict(getattr(_TAVILY_CALL_CONTEXT, "metadata", {}) or {})
            if metadata:
                request_diagnostic.update(metadata)

    try:
        data = call_provider(payload, "initial")
        raw_results = data.get("results") or []
        official_rows, official_diagnostic = _official_document_metadata(query)
        if official_diagnostic:
            public_metadata_diagnostics.append(official_diagnostic)
            if official_diagnostic.get("provider_request_executed"):
                provider_requests.append({
                    "reason": "public_metadata_adapter",
                    "adapter": str(official_diagnostic.get("adapter") or ""),
                    "domain_restricted": True,
                    "http_request_count": int(official_diagnostic.get("http_request_count") or 1),
                })
            raw_results = _merge_web_results(raw_results, official_rows)
        if authority_budget_enabled:
            metadata_rows, metadata_diagnostic = _openalex_doi_metadata(query)
            if metadata_diagnostic:
                public_metadata_diagnostics.append(metadata_diagnostic)
                if metadata_diagnostic.get("provider_request_executed"):
                    provider_requests.append({
                        "reason": "public_metadata_adapter",
                        "adapter": str(metadata_diagnostic.get("adapter") or ""),
                        "domain_restricted": True,
                    })
                raw_results = _merge_web_results(raw_results, metadata_rows)
        results = _filter_web_results(
            raw_results,
            limit=requested_results,
            query=expanded_query,
            authority_ranking=authority_budget_enabled,
        )
        official_variant = _official_docs_query_variant(query, official_domains)
        if official_variant and official_variant.lower() != expanded_query.lower():
            required_count = min(2, requested_results)
            has_authority = any(int(item.get("authority_rank") or 0) >= 2 for item in results)
            run_official_variant = (
                not authority_budget_enabled
                or len(results) < required_count
                or not has_authority
            )
            if run_official_variant:
                official_variant_decision = "executed_insufficient_initial_authority"
                official_payload = dict(payload)
                official_payload["query"] = official_variant
                official_payload["max_results"] = min(10, max(6, requested_results * 2))
                official_data = call_provider(official_payload, "official_document_variant")
                raw_results = _merge_web_results(raw_results, official_data.get("results") or [])
                results = _filter_web_results(
                    raw_results,
                    limit=requested_results,
                    query=expanded_query,
                    authority_ranking=authority_budget_enabled,
                )
            else:
                official_variant_decision = "skipped_sufficient_initial_authority"
        if official_domains and not results:
            payload.pop("include_domains", None)
            data = call_provider(payload, "domain_restriction_fallback")
            raw_results = data.get("results") or []
            results = _filter_web_results(
                data.get("results") or [],
                limit=requested_results,
                query=expanded_query,
                authority_ranking=authority_budget_enabled,
            )
        low_coverage_threshold = min(2, requested_results)
        allow_advanced = str(args.get("allow_advanced", "true")).strip().lower() not in {"0", "false", "no"}
        if allow_advanced and _is_dynamic_web_query(query) and len(results) < low_coverage_threshold:
            advanced_payload = dict(payload)
            advanced_payload.pop("include_domains", None)
            advanced_payload["search_depth"] = "advanced"
            advanced_payload["max_results"] = min(12, max(8, requested_results * 3))
            advanced = call_provider(advanced_payload, "dynamic_low_coverage")
            merged = _merge_web_results(raw_results, advanced.get("results") or [])
            results = _filter_web_results(
                merged,
                limit=requested_results,
                query=expanded_query,
                authority_ranking=authority_budget_enabled,
            )
        if authority_budget_enabled:
            results, live_diagnostic = _observe_live_policy_result(results, query)
            if live_diagnostic:
                public_metadata_diagnostics.append(live_diagnostic)
                if live_diagnostic.get("provider_request_executed"):
                    provider_requests.append({
                        "reason": "public_metadata_adapter",
                        "adapter": str(live_diagnostic.get("adapter") or ""),
                        "domain_restricted": True,
                        "http_request_count": int(live_diagnostic.get("http_request_count") or 1),
                    })
    except Exception as e:
        logger.warning("Tavily 搜索失败: %s", e)
        message = f"Tavily 搜索失败：{e}"
        status_code = getattr(getattr(e, "response", None), "status_code", None)
        retryable = status_code in {429, 500, 502, 503, 504} if status_code is not None else True
        return message, {
            "kind": "web_search_result",
            "query": query,
            "expanded_query": expanded_query,
            "results": [],
            "provider_request_count": _provider_http_request_count(provider_requests),
            "provider_requests": provider_requests,
            "public_metadata_diagnostics": public_metadata_diagnostics,
            "error_code": "network" if retryable else "provider_rejected",
            "retryable": retryable,
            "provider_status_code": int(status_code or 0),
        }

    lines = [f"Tavily 搜索结果：{query}"]
    if not results:
        lines.append("没有找到可核验的非社交媒体来源。")
    for idx, item in enumerate(results, 1):
        title = item.get("title") or item.get("url") or f"结果 {idx}"
        url = item.get("url", "")
        content = _sanitize_web_snippet(item.get("content", ""))
        lines.append(f"{idx}. {title}\n{url}\n{content}".strip())
    return "\n\n".join(lines), {
        "kind": "web_search_result",
        "query": query,
        "expanded_query": expanded_query,
        "results": results,
        "provider_request_count": _provider_http_request_count(provider_requests),
        "provider_requests": provider_requests,
        "public_metadata_diagnostics": public_metadata_diagnostics,
        "authority_budget_enabled": authority_budget_enabled,
        "official_variant_decision": official_variant_decision,
    }


def search_web(args: Dict[str, str], cfg: Optional[Any] = None) -> str:
    payload, _structured = _search_web_response(args, cfg)
    return payload


def _call_tavily(api_url: str, api_key: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    api_keys = _normalize_tavily_keys(api_key)
    if not api_keys:
        raise ValueError("Tavily API key pool is empty")
    candidates = _tavily_key_candidates(api_keys)
    if not candidates:
        _TAVILY_CALL_CONTEXT.metadata = {
            "key_pool_size": len(api_keys),
            "key_rotation_count": 0,
            "http_request_count": 0,
        }
        raise RuntimeError("Tavily API key pool has no available keys; replace keys or restart after quota reset")

    last_error: Optional[Exception] = None
    http_request_count = 0
    rotation_count = 0
    for key_index in candidates:
        current_key = api_keys[key_index]
        for attempt in range(3):
            try:
                http_request_count += 1
                resp = requests.post(
                    api_url,
                    headers={
                        "Authorization": f"Bearer {current_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=12,
                )
                if resp.status_code in _TAVILY_DISABLE_KEY_STATUSES:
                    resp.raise_for_status()
                if resp.status_code == 429 and len(api_keys) > 1:
                    resp.raise_for_status()
                if resp.status_code in _TAVILY_RETRY_STATUSES and attempt < 2:
                    retry_after = str(resp.headers.get("Retry-After") or "").strip()
                    try:
                        delay = min(4.0, max(0.0, float(retry_after)))
                    except ValueError:
                        delay = min(4.0, (0.5 * (2 ** attempt)) + random.uniform(0.0, 0.25))
                    logger.warning("Tavily 返回 %s，%.2fs 后重试（%s/3）", resp.status_code, delay, attempt + 2)
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                data = resp.json()
                _update_tavily_key_state(api_keys, key_index)
                _TAVILY_CALL_CONTEXT.metadata = {
                    "key_slot": key_index + 1,
                    "key_pool_size": len(api_keys),
                    "key_rotation_count": rotation_count,
                    "http_request_count": http_request_count,
                }
                return data
            except requests.RequestException as exc:
                last_error = exc
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                if status_code in _TAVILY_DISABLE_KEY_STATUSES:
                    _update_tavily_key_state(api_keys, key_index, disable=True)
                    rotation_count += 1
                    logger.warning(
                        "Tavily Key 槽位 %s/%s 返回 %s，%s",
                        key_index + 1,
                        len(api_keys),
                        status_code,
                        "已停用并切换下一槽位" if len(api_keys) > 1 else "已停用且没有备用槽位",
                    )
                    break
                if status_code == 429 and len(api_keys) > 1:
                    _update_tavily_key_state(api_keys, key_index, advance=True)
                    rotation_count += 1
                    logger.warning(
                        "Tavily Key 槽位 %s/%s 暂时限流，切换下一槽位",
                        key_index + 1,
                        len(api_keys),
                    )
                    break
                if status_code is not None and status_code not in _TAVILY_RETRY_STATUSES:
                    _TAVILY_CALL_CONTEXT.metadata = {
                        "key_slot": key_index + 1,
                        "key_pool_size": len(api_keys),
                        "key_rotation_count": rotation_count,
                        "http_request_count": http_request_count,
                    }
                    raise
                if attempt >= 2:
                    _TAVILY_CALL_CONTEXT.metadata = {
                        "key_slot": key_index + 1,
                        "key_pool_size": len(api_keys),
                        "key_rotation_count": rotation_count,
                        "http_request_count": http_request_count,
                    }
                    raise
                response = getattr(exc, "response", None)
                retry_after = str(getattr(response, "headers", {}).get("Retry-After") or "").strip()
                try:
                    delay = min(4.0, max(0.0, float(retry_after)))
                except ValueError:
                    delay = min(4.0, (0.5 * (2 ** attempt)) + random.uniform(0.0, 0.25))
                logger.warning("Tavily 请求异常，%.2fs 后重试（%s/3）: %s", delay, attempt + 2, exc)
                time.sleep(delay)
    _TAVILY_CALL_CONTEXT.metadata = {
        "key_pool_size": len(api_keys),
        "key_rotation_count": rotation_count,
        "http_request_count": http_request_count,
    }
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
    explicit_dynamic = any(marker in text for marker in (
        "最新", "现在", "目前", "今年", "今日", "今天", "实时",
        "latest", "current", "currently", "today", "live", "status",
    ))
    if explicit_dynamic:
        return True
    years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", text)
    if years and time.strftime("%Y") not in years:
        return False
    mutable_fact = any(marker in text for marker in (
        "价格", "月费", "费率", "套餐", "稳定版", "当前版本",
        "price", "pricing", "monthly fee", "rate", "stable version", "availability",
    ))
    return mutable_fact or any(marker in text for marker in ("参赛", "决赛", "冠军", "winner", "final"))


def _is_software_lifecycle_query(query: str) -> bool:
    text = re.sub(r"\s+", " ", str(query or "")).lower()
    return any(marker in text for marker in (
        "支持策略",
        "支持周期",
        "版本支持",
        "生命周期",
        "停止维护",
        "终止支持",
        "support policy",
        "support lifecycle",
        "supported versions",
        "release policy",
        "end of life",
        " eol",
    ))


def _is_package_registry_page(host: str, path: str) -> bool:
    normalized_host = str(host or "").lower().removeprefix("www.")
    normalized_path = str(path or "").lower()
    return (
        normalized_host.startswith(("pkg.", "packages.", "pypi."))
        or normalized_host in {"npmjs.com", "pypi.org", "crates.io", "packagist.org"}
        or any(marker in normalized_path for marker in ("/package/", "/packages/", "/project/"))
    )


def _official_search_domains(
    query: str,
    *,
    reputation_policy_enabled: bool = False,
) -> List[str]:
    text = str(query or "").lower()
    rules = [
        (r"\bpython\b|cpython|\bpep\s*\d+", ["docs.python.org", "peps.python.org", "python.org"]),
        (
            r"\bgolang\b|go语言|\bgo\b(?=.{0,48}(?:版本|支持|发布|语言|模块|包管理|"
            r"version|release|support|language|module|package|runtime|toolchain))",
            ["go.dev"],
        ),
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
    if reputation_policy_enabled:
        query_terms = _web_relevance_terms(text)
        policy = _load_web_source_policy()
        for domain, entry in dict(policy.get("domains") or {}).items():
            category = str(entry.get("category") or "")
            if int(entry.get("rank") or 0) != 3 or "documentation" not in category:
                continue
            domain_terms = {
                token for token in re.split(r"[^a-z0-9]+", domain)
                if token not in {"com", "docs", "help", "net", "org", "support", "www"}
            }
            if query_terms & domain_terms:
                domains.append(domain)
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
    if "go.dev" in selected_domains and _is_software_lifecycle_query(lowered):
        return "Go programming language release history support policy site:go.dev/doc/devel/release"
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


def _load_web_source_policy() -> Dict[str, Any]:
    """Load the opt-in source policy and fail closed on malformed entries."""
    global _WEB_SOURCE_POLICY_CACHE
    if _WEB_SOURCE_POLICY_CACHE is not None:
        return _WEB_SOURCE_POLICY_CACHE
    with _WEB_SOURCE_POLICY_LOCK:
        if _WEB_SOURCE_POLICY_CACHE is not None:
            return _WEB_SOURCE_POLICY_CACHE
        try:
            raw = json.loads(_WEB_SOURCE_POLICY_PATH.read_text(encoding="utf-8"))
            if int(raw.get("schema_version") or 0) != 1:
                raise ValueError("unsupported schema_version")
            version = str(raw.get("policy_version") or "").strip()
            if not version:
                raise ValueError("policy_version is required")
            entries: Dict[str, Dict[str, Any]] = {}
            document_ids: set[str] = set()
            document_urls: set[str] = set()
            for source in raw.get("domains") or []:
                if not isinstance(source, dict):
                    raise ValueError("domain entries must be objects")
                domain = str(source.get("domain") or "").strip().lower().removeprefix("www.")
                if not re.fullmatch(r"[a-z0-9.-]+", domain) or "." not in domain:
                    raise ValueError(f"invalid policy domain: {domain!r}")
                rank = int(source.get("rank") or 0)
                tier = str(source.get("tier") or "")
                expected_tier = {1: "public_source", 2: "authoritative_secondary", 3: "official_primary"}.get(rank)
                if tier != expected_tier:
                    raise ValueError(f"rank/tier mismatch for {domain}")
                provenance_url = str(source.get("provenance_url") or "").strip()
                if not provenance_url.startswith("https://"):
                    raise ValueError(f"HTTPS provenance_url is required for {domain}")
                freshness_mode = str(source.get("freshness_mode") or "")
                if freshness_mode not in {"", "live_record_observation"}:
                    raise ValueError(f"unsupported freshness_mode for {domain}")
                path_patterns = source.get("freshness_path_patterns") or []
                if not isinstance(path_patterns, list) or any(
                    not isinstance(pattern, str) or not pattern.startswith("/")
                    for pattern in path_patterns
                ):
                    raise ValueError(f"invalid freshness_path_patterns for {domain}")
                if domain in entries:
                    raise ValueError(f"duplicate policy domain: {domain}")
                documents = source.get("canonical_documents") or []
                if not isinstance(documents, list):
                    raise ValueError(f"canonical_documents must be a list for {domain}")
                canonical_documents: List[Dict[str, str]] = []
                for document in documents:
                    if not isinstance(document, dict):
                        raise ValueError(f"canonical document entries must be objects for {domain}")
                    document_id = str(document.get("id") or "").strip().lower()
                    topic = str(document.get("topic") or "").strip().lower()
                    document_url = str(document.get("url") or "").strip()
                    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,63}", document_id):
                        raise ValueError(f"invalid canonical document id for {domain}: {document_id!r}")
                    if not re.fullmatch(r"[a-z][a-z0-9_]{1,63}", topic):
                        raise ValueError(f"invalid canonical document topic for {domain}: {topic!r}")
                    try:
                        parsed_document_url = urlparse(document_url)
                    except ValueError as exc:
                        raise ValueError(f"invalid canonical document URL for {domain}") from exc
                    document_host = (parsed_document_url.hostname or "").lower().removeprefix("www.")
                    if (
                        parsed_document_url.scheme.lower() != "https"
                        or not document_host
                        or parsed_document_url.username
                        or parsed_document_url.password
                        or parsed_document_url.fragment
                        or not (
                            document_host == domain
                            or document_host.endswith("." + domain)
                        )
                    ):
                        raise ValueError(f"canonical document URL must be HTTPS on {domain}")
                    canonical_url = _canonical_web_url(document_url)
                    if not canonical_url:
                        raise ValueError(f"invalid canonical document URL for {domain}")
                    if document_id in document_ids:
                        raise ValueError(f"duplicate canonical document id: {document_id}")
                    if canonical_url in document_urls:
                        raise ValueError(f"duplicate canonical document URL: {canonical_url}")
                    document_ids.add(document_id)
                    document_urls.add(canonical_url)
                    canonical_documents.append({
                        "id": document_id,
                        "topic": topic,
                        "url": canonical_url,
                    })
                entries[domain] = {
                    "domain": domain,
                    "rank": rank,
                    "tier": tier,
                    "category": str(source.get("category") or "unspecified"),
                    "provenance_url": provenance_url,
                    "freshness_mode": freshness_mode,
                    "freshness_path_patterns": list(dict.fromkeys(path_patterns)),
                    "canonical_documents": canonical_documents,
                }
            _WEB_SOURCE_POLICY_CACHE = {"version": version, "domains": entries}
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("Web 来源信誉策略加载失败，保持通用分类: %s", exc)
            _WEB_SOURCE_POLICY_CACHE = {"version": "unavailable", "domains": {}}
    return _WEB_SOURCE_POLICY_CACHE


def _web_source_policy_entry(host: str) -> tuple[str, Optional[Dict[str, Any]]]:
    normalized = str(host or "").lower().removeprefix("www.").rstrip(".")
    policy = _load_web_source_policy()
    matches = [
        (domain, entry)
        for domain, entry in dict(policy.get("domains") or {}).items()
        if normalized == domain or normalized.endswith("." + domain)
    ]
    if not matches:
        return str(policy.get("version") or ""), None
    _domain, entry = max(matches, key=lambda item: len(item[0]))
    return str(policy.get("version") or ""), dict(entry)


class _OfficialDocumentHTMLParser(HTMLParser):
    """Extract visible document blocks without executing or interpreting markup."""

    _BLOCK_TAGS = {"article", "h1", "h2", "h3", "h4", "li", "main", "p", "section"}
    # HTMLParser does not apply the browser's implied-end-tag rules, and some
    # production pages omit closing navigation tags. Only skip raw-content
    # elements here; topic scoring removes unrelated navigation text later.
    _SKIP_TAGS = {"noscript", "script", "style", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._current: List[str] = []
        self._skip_depth = 0
        self._title_depth = 0
        self._title_parts: List[str] = []
        self.blocks: List[str] = []

    @property
    def title(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._title_parts)).strip()

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", " ".join(self._current)).strip()
        self._current.clear()
        if len(text) >= 24 and (not self.blocks or self.blocks[-1] != text):
            self.blocks.append(text)

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        normalized = tag.lower()
        if normalized in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if normalized == "title":
            self._title_depth += 1
        if normalized in self._BLOCK_TAGS and self._current:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        normalized = tag.lower()
        if normalized in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if normalized == "title":
            self._title_depth = max(0, self._title_depth - 1)
        if normalized in self._BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = re.sub(r"\s+", " ", str(data or "")).strip()
        if not text:
            return
        if self._title_depth:
            self._title_parts.append(text)
        else:
            self._current.append(text)

    def close(self) -> None:
        super().close()
        self._flush()


def _official_document_topics(query: str) -> set[str]:
    topics: set[str] = set()
    if _is_software_lifecycle_query(query):
        topics.add("software_lifecycle")
    return topics


def _official_document_excerpt(body: str, *, topic: str, query: str) -> tuple[str, str]:
    parser = _OfficialDocumentHTMLParser()
    parser.feed(body)
    parser.close()
    topic_terms = {
        "software_lifecycle": {
            "major release", "minor release", "release history", "security", "support", "supported",
        },
    }.get(topic, set())
    query_terms = _web_relevance_terms(query)
    ranked: List[tuple[float, int, str]] = []
    for index, block in enumerate(parser.blocks):
        lowered = block.lower()
        topic_hits = sum(1 for marker in topic_terms if marker in lowered)
        if topic_terms and not topic_hits:
            continue
        overlap = len(query_terms & _web_relevance_terms(lowered))
        ranked.append(((topic_hits * 10.0) + overlap, index, block))
    if not ranked:
        raise ValueError("official document has no topic-relevant content")
    selected = sorted(ranked, key=lambda item: (-item[0], item[1]))[:4]
    selected.sort(key=lambda item: item[1])
    excerpt = " ".join(item[2] for item in selected)
    return parser.title, _sanitize_web_snippet(excerpt)


def _official_document_metadata(query: str) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fetch a query-matched, policy-pinned first-party document."""
    topics = _official_document_topics(query)
    if not topics:
        return [], {}
    official_domains = set(_official_search_domains(query, reputation_policy_enabled=True))
    if not official_domains:
        return [], {}
    policy = _load_web_source_policy()
    matches: List[tuple[str, Dict[str, str]]] = []
    for domain, entry in dict(policy.get("domains") or {}).items():
        if domain not in official_domains:
            continue
        for document in entry.get("canonical_documents") or []:
            if str(document.get("topic") or "") in topics:
                matches.append((domain, dict(document)))
    if not matches:
        return [], {}

    domain, document = sorted(matches, key=lambda item: (item[0], item[1]["id"]))[0]
    document_id = str(document["id"])
    topic = str(document["topic"])
    endpoint = str(document["url"])
    policy_version = str(policy.get("version") or "")
    cache_key = f"official_document:{policy_version}:{document_id}"
    with _PUBLIC_METADATA_LOCK:
        cached = _PUBLIC_METADATA_CACHE.get(cache_key)
        if cached and time.monotonic() - cached[0] <= _PUBLIC_METADATA_CACHE_TTL_S:
            return [dict(item) for item in cached[1]], {
                "adapter": "official_document",
                "document_id": document_id,
                "topic": topic,
                "domain": domain,
                "policy_version": policy_version,
                "cache_hit": True,
                "provider_request_executed": False,
                "http_request_count": 0,
                "success": True,
            }

    diagnostic = {
        "adapter": "official_document",
        "document_id": document_id,
        "topic": topic,
        "domain": domain,
        "policy_version": policy_version,
        "cache_hit": False,
        "provider_request_executed": True,
        "http_request_count": 1,
        "success": False,
    }
    try:
        response = requests.get(
            endpoint,
            headers={
                "User-Agent": "AI-GeWu/1.0 (+https://github.com/wara886/AI-GeWu)",
                "Range": "bytes=0-262143",
            },
            timeout=(3.05, 6),
            allow_redirects=False,
        )
        response.raise_for_status()
        if int(response.status_code) not in {200, 206}:
            raise ValueError("official document redirects are not accepted")
        content_type = str(response.headers.get("Content-Type") or "").lower()
        if not any(kind in content_type for kind in ("text/html", "application/xhtml+xml")):
            raise ValueError("unsupported official document content type")
        body = response.content[:262144].decode(response.encoding or "utf-8", errors="ignore")
        title, excerpt = _official_document_excerpt(body, topic=topic, query=query)
        rows = [{
            "title": title or document_id,
            "url": endpoint,
            "content": excerpt,
            "score": 1.0,
            "metadata_adapter": "official_document",
            "official_document_id": document_id,
            "official_document_topic": topic,
        }]
        with _PUBLIC_METADATA_LOCK:
            _PUBLIC_METADATA_CACHE[cache_key] = (time.monotonic(), [dict(item) for item in rows])
        diagnostic["success"] = True
        return rows, diagnostic
    except (requests.RequestException, ValueError, TypeError, UnicodeError) as exc:
        diagnostic["error"] = type(exc).__name__
        logger.info("受控官方文档适配失败，继续使用搜索结果: %s", exc)
        return [], diagnostic


def _extract_doi(value: str) -> str:
    match = re.search(r"\b10\.\d{4,9}/[-._;()/:a-z0-9]+", str(value or ""), re.IGNORECASE)
    return match.group(0).rstrip(".,;:!?)]}").lower() if match else ""


def _openalex_doi_metadata(query: str) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Resolve a DOI against a timestamped public scholarly record."""
    doi = _extract_doi(query)
    if not doi:
        return [], {}
    cache_key = f"openalex:{doi}"
    with _PUBLIC_METADATA_LOCK:
        cached = _PUBLIC_METADATA_CACHE.get(cache_key)
        if cached and time.monotonic() - cached[0] <= _PUBLIC_METADATA_CACHE_TTL_S:
            return [dict(item) for item in cached[1]], {
                "adapter": "openalex_doi",
                "identifier": doi,
                "cache_hit": True,
                "provider_request_executed": False,
                "success": True,
            }
        endpoint = f"https://api.openalex.org/works/https://doi.org/{quote(doi, safe='')}"
        diagnostic = {
            "adapter": "openalex_doi",
            "identifier": doi,
            "cache_hit": False,
            "provider_request_executed": True,
            "success": False,
        }
        try:
            response = requests.get(
                endpoint,
                headers={"User-Agent": "AI-GeWu/1.0 (+https://github.com/wara886/AI-GeWu)"},
                timeout=(3.05, 6),
                allow_redirects=False,
            )
            response.raise_for_status()
            record = response.json()
            record_doi = str(record.get("doi") or "").lower().removeprefix("https://doi.org/")
            record_url = _canonical_web_url(record.get("id"))
            if record_doi != doi or not record_url:
                raise ValueError("OpenAlex identifier mismatch")
            primary = record.get("primary_location") if isinstance(record.get("primary_location"), dict) else {}
            source = primary.get("source") if isinstance(primary.get("source"), dict) else {}
            title = re.sub(r"\s+", " ", str(record.get("title") or doi)).strip()
            updated_at = str(record.get("updated_date") or "").strip()
            content = "; ".join(filter(None, (
                f"DOI {doi}",
                f"title: {title}",
                f"record type: {str(record.get('type') or 'unknown')}",
                f"is_retracted: {str(bool(record.get('is_retracted'))).lower()}",
                f"primary source: {str(source.get('display_name') or '')}",
                f"publication date: {str(record.get('publication_date') or '')}",
                f"record updated: {updated_at}",
            )))
            rows = [{
                "title": f"OpenAlex record: {title}",
                "url": record_url,
                "content": content,
                "score": 1.0,
                "published_date": str(record.get("publication_date") or ""),
                "updated_at": updated_at,
                "metadata_adapter": "openalex_doi",
            }]
            _PUBLIC_METADATA_CACHE[cache_key] = (time.monotonic(), [dict(item) for item in rows])
            diagnostic["success"] = True
            return rows, diagnostic
        except (requests.RequestException, ValueError, TypeError, json.JSONDecodeError) as exc:
            diagnostic["error"] = type(exc).__name__
            logger.info("OpenAlex DOI 元数据适配失败: %s", exc)
            return [], diagnostic


def _observe_live_policy_result(
    results: List[Dict[str, Any]],
    query: str,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Attach access-time evidence only to allowlisted live-record pages."""
    if not _is_dynamic_web_query(query):
        return results, {}
    query_terms = _web_relevance_terms(query)
    for index, item in enumerate(results):
        host = str(item.get("domain") or (urlparse(str(item.get("url") or "")).hostname or ""))
        policy_version, policy = _web_source_policy_entry(host)
        if not policy or policy.get("freshness_mode") != "live_record_observation":
            continue
        url = _canonical_web_url(item.get("url"))
        path_patterns = list(policy.get("freshness_path_patterns") or [])
        source_path = urlparse(url).path.lower()
        if path_patterns and not any(pattern.lower() in source_path for pattern in path_patterns):
            continue
        diagnostic = {
            "adapter": "live_record_observation",
            "domain": str(policy.get("domain") or ""),
            "policy_version": policy_version,
            "provider_request_executed": True,
            "http_request_count": 0,
            "success": False,
        }
        last_error: Optional[Exception] = None
        for attempt in range(2):
            diagnostic["http_request_count"] = attempt + 1
            try:
                response = requests.get(
                    url,
                    headers={
                        "User-Agent": "AI-GeWu/1.0 (+https://github.com/wara886/AI-GeWu)",
                        "Range": "bytes=0-262143",
                    },
                    timeout=(3.05, 5 if attempt == 0 else 3),
                    allow_redirects=False,
                )
                response.raise_for_status()
                if 300 <= int(response.status_code) < 400:
                    raise ValueError("redirects are not accepted for live-record observation")
                content_type = str(response.headers.get("Content-Type") or "").lower()
                if not any(kind in content_type for kind in ("text/", "application/json", "application/ld+json")):
                    raise ValueError("unsupported live-record content type")
                body = response.content[:262144].decode(response.encoding or "utf-8", errors="ignore")
                overlap = query_terms & _web_relevance_terms(body)
                required_overlap = min(2, len(query_terms))
                if required_overlap and len(overlap) < required_overlap:
                    raise ValueError("live record does not overlap the query")
                observed_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                enriched = dict(item)
                enriched["observed_at"] = observed_at
                enriched["freshness_markers"] = list(dict.fromkeys([
                    *list(item.get("freshness_markers") or []),
                    observed_at[:10],
                ]))
                enriched["freshness_evidence_kind"] = "allowlisted_live_record_observation"
                enriched["freshness_policy_version"] = policy_version
                updated = list(results)
                updated[index] = enriched
                diagnostic.update({"success": True, "observed_at": observed_at})
                return updated, diagnostic
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = exc
                if attempt == 0:
                    continue
                break
            except (requests.RequestException, ValueError, UnicodeError) as exc:
                last_error = exc
                break
        diagnostic["error"] = type(last_error).__name__ if last_error else "unknown"
        logger.info("实时目录记录观察失败: %s", last_error)
        return results, diagnostic
    return results, {}


def _auditable_web_freshness_markers(item: Dict[str, Any], *, title: str, path: str) -> List[str]:
    """Extract current-year signals without treating every body-year mention as freshness."""
    current_year = time.strftime("%Y")
    published = " ".join(
        str(item.get(field) or "")
        for field in ("published_date", "published_at", "date", "updated_at")
    ).lower()
    metadata_text = f"{title} {path} {published}"
    markers: List[str] = []
    if current_year in metadata_text:
        markers.append(current_year)
    markers.extend(re.findall(
        rf"\b{current_year}[-/.](?:0?[1-9]|1[0-2])(?:[-/.](?:0?[1-9]|[12]\d|3[01]))?\b",
        metadata_text,
    ))
    markers.extend(re.findall(
        rf"{current_year}年(?:0?[1-9]|1[0-2])月(?:(?:0?[1-9]|[12]\d|3[01])日)?",
        metadata_text,
    ))

    content = re.sub(r"\s+", " ", str(item.get("content") or "")).lower()
    full_date_patterns = (
        rf"\b{current_year}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])\b",
        rf"{current_year}年(?:0?[1-9]|1[0-2])月(?:0?[1-9]|[12]\d|3[01])日",
        rf"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        rf"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        rf"\s+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,\s*{current_year}\b",
        rf"\b(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+"
        rf"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        rf"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        rf"\s+{current_year}\b",
    )
    body_matches = [
        match.group(0)
        for pattern in full_date_patterns
        for match in re.finditer(pattern, content, re.IGNORECASE)
    ]
    contextual_year = bool(re.search(
        rf"\b(?:as\s+of|last\s+updated|updated|published|effective|released|release\s+date|dated)"
        rf"\b.{{0,48}}?\b(?:early|mid|late)?[- ]?{current_year}\b",
        content,
        re.IGNORECASE,
    )) or bool(re.search(
        rf"(?:截至|更新于|发布于|生效于|发布日期).{{0,24}}{current_year}年?",
        content,
    ))
    if body_matches or contextual_year:
        markers.append(current_year)
        markers.extend(body_matches)
    return list(dict.fromkeys(markers))


def _classify_web_authority(
    item: Dict[str, Any],
    query: str = "",
    *,
    reputation_policy_enabled: bool = False,
) -> Dict[str, Any]:
    """Classify source authority with generic, inspectable signals only."""
    url = _canonical_web_url(item.get("url"))
    host = (urlparse(url).hostname or "").lower().removeprefix("www.") if url else ""
    title = str(item.get("title") or "").lower()
    content = str(item.get("content") or "").lower()
    path = urlparse(url).path.lower() if url else ""
    query_terms = _web_relevance_terms(str(query or "").lower())
    host_terms = {
        part for part in re.split(r"[^a-z0-9]+", host)
        if len(part) >= 3 and part not in {"www", "com", "org", "net", "edu", "gov"}
    }
    reasons: List[str] = []
    rank = 1
    tier = "public_source"
    policy_version = ""
    policy_entry: Optional[Dict[str, Any]] = None
    if reputation_policy_enabled:
        policy_version, policy_entry = _web_source_policy_entry(host)

    low_quality_markers = (
        "medium.com", "substack.com", "blogspot.", "wordpress.com",
        "bixuebihui", "datasciencedojo", "aggregator", "scrape",
    )
    if any(marker in host for marker in low_quality_markers):
        rank = 0
        tier = "low_quality_or_aggregator"
        reasons.append("aggregator_or_personal_publishing_host")

    public_institution = (
        host.endswith(".gov") or ".gov." in host or host.endswith(".gov.cn")
        or host.endswith(".edu") or ".edu." in host or ".ac." in host
        or host.endswith("europa.eu")
    )
    standards_or_docs = (
        host.startswith(("docs.", "developer.", "developers.", "support.", "help."))
        or any(marker in path for marker in (
            "/docs/", "/documentation/", "/reference/", "/standards/", "/support/", "/help/",
        ))
        or any(marker in title for marker in ("official documentation", "official docs", "官方文档"))
    )
    compact_host = re.sub(r"[^a-z0-9]+", "", host)
    organization_match = bool(query_terms & host_terms) or any(
        len(term) >= 4 and term in compact_host
        for term in query_terms
    )
    official_claim = any(marker in f"{title} {content}" for marker in ("official", "官方", "press release", "newsroom"))

    if rank != 0:
        if public_institution:
            rank = 3
            tier = "official_primary"
            reasons.append("government_or_education_domain")
        elif standards_or_docs and (organization_match or official_claim):
            rank = 3
            tier = "official_primary"
            reasons.append("documentation_or_standards_endpoint")
        elif standards_or_docs:
            rank = max(rank, 2)
            tier = "authoritative_secondary"
            reasons.append("documentation_endpoint_without_verified_publisher_match")
        elif organization_match and official_claim:
            rank = 3
            tier = "official_primary"
            reasons.extend(("organization_domain_matches_query", "explicit_official_publisher_signal"))
        elif organization_match:
            rank = max(rank, 2)
            tier = "authoritative_secondary"
            reasons.append("organization_domain_matches_query")
        elif official_claim:
            rank = max(rank, 2)
            tier = "authoritative_secondary"
            reasons.append("explicit_official_publisher_signal")

    if policy_entry and rank != 0:
        policy_rank = int(policy_entry.get("rank") or 1)
        if policy_rank > rank:
            rank = policy_rank
            tier = str(policy_entry.get("tier") or tier)
        reasons.append(f"source_reputation_policy:{policy_entry.get('category') or 'unspecified'}")

    freshness_markers = _auditable_web_freshness_markers(item, title=title, path=path)
    result = {
        "domain": host,
        "authority_tier": tier,
        "authority_rank": rank,
        "authority_reasons": list(dict.fromkeys(reasons)) or ["no_primary_authority_signal"],
        "freshness_markers": list(dict.fromkeys(freshness_markers)),
    }
    if policy_entry:
        result.update({
            "authority_policy_version": policy_version,
            "authority_policy_category": str(policy_entry.get("category") or ""),
            "authority_policy_provenance": str(policy_entry.get("provenance_url") or ""),
            "freshness_policy_mode": str(policy_entry.get("freshness_mode") or ""),
        })
    return result


def _filter_web_results(
    results: List[Dict[str, Any]],
    *,
    limit: int,
    query: str = "",
    authority_ranking: bool = True,
) -> List[Dict[str, Any]]:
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
    lifecycle_query = _is_software_lifecycle_query(query_text)
    verified_official_domains = set(_official_search_domains(query_text))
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
        if lifecycle_query and _is_package_registry_page(host, path):
            continue
        title_terms = _web_relevance_terms(title)
        body_terms = _web_relevance_terms(f"{content} {host} {path}")
        title_overlap = len(query_terms & title_terms)
        body_overlap = len(query_terms & body_terms)
        provider_score = max(0.0, min(float(item.get("score") or 0.0), 1.0))
        if query_terms and title_overlap == 0 and body_overlap == 0 and provider_score < 0.10:
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        authority = _classify_web_authority(
            item,
            query_text,
            reputation_policy_enabled=authority_ranking,
        )
        if host in verified_official_domains and int(authority.get("authority_rank") or 0) < 3:
            authority.update({
                "authority_rank": 3,
                "authority_tier": "official_primary",
                "authority_reasons": list(dict.fromkeys([
                    *list(authority.get("authority_reasons") or []),
                    "verified_technology_documentation_domain",
                ])),
            })
        score = (title_overlap * 18.0) + (body_overlap * 6.0) + (provider_score * 30.0)
        if str(item.get("metadata_adapter") or "") in _TRUSTED_PUBLIC_METADATA_ADAPTERS:
            # These rows come from bounded, identifier/domain-validated adapters.
            # Keep their stable evidence identity even while reputation-ranking
            # experiments are disabled; arbitrary provider metadata is ignored.
            score += 60.0
        if authority_ranking:
            score += {3: 18.0, 2: 9.0, 1: 0.0, 0: -12.0}[int(authority["authority_rank"])]
        else:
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
        normalized_item["provider_score"] = round(provider_score, 6)
        normalized_item["retrieval_score"] = round(score, 4)
        normalized_item.update(authority)
        candidates.append((score, normalized_item))

    candidates.sort(key=lambda item: item[0], reverse=True)
    if query_terms and candidates:
        best_score = candidates[0][0]
        relative_floor = max(6.0, best_score * 0.35)
        candidates = [item for item in candidates if item[0] >= relative_floor]
    result_limit = max(1, int(limit or 1))
    if not authority_ranking or result_limit == 1:
        return [item for _score, item in candidates[:result_limit]]

    selected: List[tuple[float, Dict[str, Any]]] = []
    remaining = list(candidates)
    seen_domains: set[str] = set()
    while remaining and len(selected) < result_limit:
        choice_index = 0
        if selected:
            for index, (_score, candidate) in enumerate(remaining):
                domain = str(candidate.get("domain") or "")
                if domain and domain not in seen_domains:
                    choice_index = index
                    break
        choice = remaining.pop(choice_index)
        selected.append(choice)
        domain = str(choice[1].get("domain") or "")
        if domain:
            seen_domains.add(domain)
    return [item for _score, item in selected]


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
    stop_en = {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
        "current", "currently", "did", "do", "does", "for", "from", "how", "in", "is", "latest",
        "of", "on", "or", "official", "should", "source", "that", "the", "these", "this", "those",
        "to", "today", "was", "were", "what", "when", "where", "which", "who", "whom", "whose",
        "why", "would",
    }
    terms = {
        token for token in re.findall(r"[a-z0-9][a-z0-9._+-]{1,}", text)
        if len(token) >= 2 and token not in stop_en
    }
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
    payload, payload_json = _search_web_response(args, cfg)
    if payload == "请提供搜索关键词":
        error = ToolError(code="param", message=payload)
    elif payload.startswith("Tavily 搜索未配置："):
        error = ToolError(code="configuration", message=payload)
    elif payload.startswith("Tavily 搜索失败："):
        error = ToolError(
            code=str(payload_json.get("error_code") or "network"),
            message=payload,
            retryable=bool(payload_json.get("retryable", True)),
        )
    else:
        return ToolResult(
            success=True,
            payload=payload,
            payload_json=payload_json,
            duration_ms=int((time.monotonic() - started) * 1000),
            metadata={
                "backend": "tavily",
                "provider_request_count": str(payload_json.get("provider_request_count") or 0),
            },
        )
    return ToolResult(
        success=False,
        payload_json=payload_json,
        error=error,
        duration_ms=int((time.monotonic() - started) * 1000),
        metadata={
            "backend": "tavily",
            "provider_request_count": str(payload_json.get("provider_request_count") or 0),
        },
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
    def __init__(
        self,
        tools: Optional[List[Tool]] = None,
        overlay_provider: Optional[Callable[[], Mapping[str, Tool]]] = None,
    ):
        self.tools = tools if tools else default_tools()
        self._tool_map = {t.name: t for t in self.tools}
        self._overlay_provider = overlay_provider

    def set_overlay_provider(self, provider: Optional[Callable[[], Mapping[str, Tool]]]) -> None:
        self._overlay_provider = provider

    def base_tool_names(self) -> set[str]:
        return set(self._tool_map)

    def tool_map(self, overlay: Optional[Mapping[str, Tool]] = None) -> Dict[str, Tool]:
        dynamic = overlay
        if dynamic is None and self._overlay_provider is not None:
            dynamic = self._overlay_provider()
        # Built-in tools take precedence so a dynamic tool can never shadow a
        # trusted process-wide capability such as exec_command.
        effective = dict(dynamic or {})
        effective.update(self._tool_map)
        return effective

    def call(self, tool_name: str, args: Dict[str, str]) -> CallResult:
        return self.call_structured(tool_name, args).to_call_result()

    def call_structured(self, tool_name: str, args: Dict[str, str]) -> ToolResult:
        started = time.monotonic()
        tools = self.tool_map()
        if tool_name not in tools:
            return ToolResult(
                success=False,
                error=ToolError(code="not_found", message=f"工具 {tool_name} 不存在", retryable=False),
                duration_ms=int((time.monotonic() - started) * 1000),
                metadata={"tool_name": tool_name},
            )

        tool = tools[tool_name]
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

    def get_tool_descriptions(
        self,
        overlay: Optional[Mapping[str, Tool]] = None,
    ) -> List[Dict[str, Any]]:
        descriptions = []
        for tool in self.tool_map(overlay).values():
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
