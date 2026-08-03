import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


_EXEC_ALLOWLIST = {
    "cat",
    "echo",
    "head",
    "ls",
    "python",
    "python3",
    "pwd",
    "tail",
    "wc",
}

SANDBOX_MAX_COMMAND_CHARS = 500
SANDBOX_MAX_TIMEOUT_S = 300
SANDBOX_MAX_OUTPUT_CHARS = 12000

_EXEC_BLOCK_RULES = [
    (re.compile(r"rm\s+(-[rfRF]+\s+)?/"), "禁止删除根路径"),
    (re.compile(r"rm\s+-[rfRF]*r[fF]*\s"), "禁止 rm -rf"),
    (re.compile(r"\bdd\s+if="), "禁止 dd 设备写入"),
    (re.compile(r"\bmkfs\b"), "禁止格式化文件系统"),
    (re.compile(r">\s*/dev/(sd|hd|nvme|vd|xvd)"), "禁止写入块设备"),
    (re.compile(r":\s*\(\s*\)\s*\{.*:\s*\|"), "禁止 Fork 炸弹"),
    (re.compile(r"\bsudo\b"), "禁止 sudo"),
    (re.compile(r"\bsu\s"), "禁止 su"),
    (re.compile(r"\bchmod\s+[0-7]*7[0-7][0-7]\b"), "禁止 chmod 777"),
    (re.compile(r"\bchown\s+root\b"), "禁止变更为 root 属主"),
    (re.compile(r"\b(shutdown|reboot|halt|poweroff|init 0)\b"), "禁止系统关机/重启"),
    (re.compile(r"\bsystemctl\s+(stop|disable|mask)\b"), "禁止停止系统服务"),
    (re.compile(r"\biptables\b"), "禁止修改防火墙规则"),
    (re.compile(r"\$\("), "禁止命令替换 $()"),
    (re.compile("`"), "禁止反引号命令替换"),
    (re.compile(r"\beval\b"), "禁止 eval"),
    (re.compile(r"/etc/(passwd|shadow|sudoers|ssh)"), "禁止访问系统凭证文件"),
    (re.compile(r"~/?\.(ssh|aws|docker|kube)/"), "禁止访问凭证目录"),
    (re.compile(r"\.\./\.\./"), "禁止多级路径遍历"),
    (re.compile(r"\b(curl|wget|nc|netcat|ncat)\s.*http"), "禁止网络外联"),
    (re.compile(r"\bssh\b"), "禁止 SSH 连接"),
    (re.compile(r"\bkillall\b"), "禁止 killall"),
    (re.compile(r"\bnohup\b"), "禁止 nohup 后台驻留"),
]

_EXEC_WARN_RULES = [
    (re.compile(r"\brm\s"), "删除文件操作"),
    (re.compile(r">\s*\w"), "输出重定向"),
    (re.compile(r"\bkill\s"), "进程终止操作"),
    (re.compile(r"\bpip\s+install\b"), "安装 Python 包"),
    (re.compile(r"\bnpm\s+install\b"), "安装 Node 包"),
    (re.compile(r"\bapt(-get)?\s+install\b"), "安装系统包"),
    (re.compile(r"\bapk\s+add\b"), "安装 Alpine 包"),
    (re.compile(r";\s*\S"), "命令链（分号分隔）"),
    (re.compile(r"\|"), "管道符"),
    (re.compile(r"&&"), "条件命令链 &&"),
    (re.compile(r"\|\|"), "条件命令链 ||"),
]


@dataclass
class SandboxConfig:
    backend: str = "disabled"
    image: str = "python:3.11-alpine"
    timeout_s: int = 10
    max_output: int = 4000
    memory_mb: int = 128
    cpu_percent: int = 50
    max_pids: int = 64
    network_disabled: bool = True
    read_only_rootfs: bool = True
    allow_unsafe_local: bool = False
    allowlist: set = field(default_factory=lambda: set(_EXEC_ALLOWLIST))

    @classmethod
    def from_obj(cls, cfg: Optional[Any] = None) -> "SandboxConfig":
        if isinstance(cfg, cls):
            return cfg
        return cls(
            backend=str(getattr(cfg, "sandbox_backend", os.environ.get("AGI_SANDBOX_BACKEND", "disabled")) or "disabled"),
            image=str(getattr(cfg, "sandbox_image", os.environ.get("AGI_SANDBOX_IMAGE", "python:3.11-alpine")) or "python:3.11-alpine"),
            timeout_s=int(getattr(cfg, "sandbox_timeout_s", os.environ.get("AGI_SANDBOX_TIMEOUT_S", 10)) or 10),
            max_output=int(getattr(cfg, "sandbox_max_output", os.environ.get("AGI_SANDBOX_MAX_OUTPUT", 4000)) or 4000),
            memory_mb=int(getattr(cfg, "sandbox_memory_mb", os.environ.get("AGI_SANDBOX_MEMORY_MB", 128)) or 128),
            cpu_percent=int(getattr(cfg, "sandbox_cpu_percent", os.environ.get("AGI_SANDBOX_CPU_PERCENT", 50)) or 50),
            max_pids=int(getattr(cfg, "sandbox_max_pids", os.environ.get("AGI_SANDBOX_MAX_PIDS", 64)) or 64),
            network_disabled=_truthy(getattr(cfg, "sandbox_network_disabled", os.environ.get("AGI_SANDBOX_NETWORK_DISABLED", "true"))),
            read_only_rootfs=_truthy(getattr(cfg, "sandbox_read_only_rootfs", os.environ.get("AGI_SANDBOX_READ_ONLY_ROOTFS", "true"))),
            allow_unsafe_local=_truthy(
                getattr(cfg, "sandbox_allow_unsafe_local", os.environ.get("AGI_SANDBOX_ALLOW_UNSAFE_LOCAL", "false"))
            ),
        )


@dataclass(frozen=True)
class SandboxPolicySnapshot:
    """Immutable effective policy shared by planning, validation and execution."""

    backend: str
    image: str
    timeout_s: int
    max_timeout_s: int
    max_command_chars: int
    max_output: int
    memory_mb: int
    cpu_percent: int
    max_pids: int
    network_disabled: bool
    read_only_rootfs: bool
    allow_unsafe_local: bool
    allowlist: tuple[str, ...]

    @classmethod
    def from_obj(
        cls,
        cfg: Optional[Any] = None,
        *,
        max_timeout_s: int = SANDBOX_MAX_TIMEOUT_S,
    ) -> "SandboxPolicySnapshot":
        sandbox_cfg = SandboxConfig.from_obj(cfg)
        timeout_limit = max(1, min(int(max_timeout_s or SANDBOX_MAX_TIMEOUT_S), SANDBOX_MAX_TIMEOUT_S))
        return cls(
            backend=sandbox_cfg.backend,
            image=sandbox_cfg.image,
            timeout_s=min(max(1, int(sandbox_cfg.timeout_s or 10)), timeout_limit),
            max_timeout_s=timeout_limit,
            max_command_chars=SANDBOX_MAX_COMMAND_CHARS,
            max_output=min(max(200, int(sandbox_cfg.max_output or 4000)), SANDBOX_MAX_OUTPUT_CHARS),
            memory_mb=max(0, int(sandbox_cfg.memory_mb or 0)),
            cpu_percent=max(0, int(sandbox_cfg.cpu_percent or 0)),
            max_pids=max(0, int(sandbox_cfg.max_pids or 0)),
            network_disabled=bool(sandbox_cfg.network_disabled),
            read_only_rootfs=bool(sandbox_cfg.read_only_rootfs),
            allow_unsafe_local=bool(sandbox_cfg.allow_unsafe_local),
            allowlist=tuple(sorted(sandbox_cfg.allowlist)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationResult:
    level: str
    reason: str = ""
    violations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"level": self.level, "reason": self.reason, "violations": self.violations}


@dataclass
class ExecResult:
    command: str
    validation: ValidationResult
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    duration_ms: int = 0
    killed: bool = False
    backend: str = "local-restricted"
    truncated: bool = False


def validate_command(command: str, cfg: Optional[SandboxConfig] = None) -> ValidationResult:
    sandbox_cfg = cfg or SandboxConfig()
    command = str(command or "").strip()
    if not command:
        return ValidationResult(level="block", reason="命令不能为空")
    if len(command) > SANDBOX_MAX_COMMAND_CHARS:
        return ValidationResult(
            level="block",
            reason=f"命令超过最大长度限制（{SANDBOX_MAX_COMMAND_CHARS} 字符）",
        )
    try:
        argv = shlex.split(command)
    except ValueError as e:
        return ValidationResult(level="block", reason=f"命令解析失败：{e}")
    if not argv:
        return ValidationResult(level="block", reason="命令不能为空")
    for pattern, reason in _EXEC_BLOCK_RULES:
        if pattern.search(command):
            return ValidationResult(level="block", reason=reason)
    first = os.path.basename(argv[0])
    if first not in sandbox_cfg.allowlist:
        return ValidationResult(level="block", reason=f"白名单模式：命令 \"{first}\" 未在允许列表中")
    violations = [label for pattern, label in _EXEC_WARN_RULES if pattern.search(command)]
    if violations:
        return ValidationResult(level="warn", violations=violations)
    return ValidationResult(level="safe")


def policy_snapshot() -> List[Dict[str, str]]:
    policies: List[Dict[str, str]] = []
    for pattern, reason in _EXEC_BLOCK_RULES:
        policies.append({"level": "block", "reason": reason, "pattern": pattern.pattern})
    for pattern, reason in _EXEC_WARN_RULES:
        policies.append({"level": "warn", "reason": reason, "pattern": pattern.pattern})
    return policies


class LocalSandbox:
    backend = "local-unsafe"

    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg

    def exec(
        self, command: str, validation: ValidationResult, timeout_s: int, max_output: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> ExecResult:
        try:
            argv = shlex.split(command)
        except ValueError as e:
            blocked = ValidationResult(level="block", reason=f"命令解析失败：{e}")
            return ExecResult(command=command, validation=blocked, exit_code=-1, backend=self.backend)

        started = time.monotonic()
        killed = False
        stdout, stderr, exit_code, killed = _run_cancellable_process(
            argv, timeout_s=timeout_s, cancel_event=cancel_event, cwd=os.getcwd(),
        )
        duration_ms = int((time.monotonic() - started) * 1000)
        stdout, stderr, truncated = _truncate_outputs(stdout, stderr, max_output)
        return ExecResult(
            command=command,
            validation=validation,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration_ms=duration_ms,
            killed=killed,
            backend=self.backend,
            truncated=truncated,
        )


class DockerSandbox:
    backend = "docker"

    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg

    def available(self) -> bool:
        if not shutil.which("docker"):
            return False
        try:
            subprocess.run(
                ["docker", "version", "--format", "{{.Server.Version}}"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=True,
            )
            return True
        except Exception:
            return False

    def exec(
        self, command: str, validation: ValidationResult, timeout_s: int, max_output: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> ExecResult:
        if not self.available():
            return ExecResult(
                command=command,
                validation=validation,
                stderr="Docker 后端不可用",
                exit_code=-3,
                backend=self.backend,
            )

        args = build_docker_args(command, self.cfg)
        started = time.monotonic()
        killed = False
        stdout, stderr, exit_code, killed = _run_cancellable_process(
            ["docker", *args], timeout_s=timeout_s, cancel_event=cancel_event,
        )
        if killed and cancel_event is not None and cancel_event.is_set():
            stderr += "\n[已取消] Worker 租约失效或用户取消任务"
        elif killed:
            stderr += f"\n[超时] 执行超过 {timeout_s}s 被强制终止"
        duration_ms = int((time.monotonic() - started) * 1000)
        stdout, stderr, truncated = _truncate_outputs(stdout, stderr, max_output)
        return ExecResult(
            command=command,
            validation=validation,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration_ms=duration_ms,
            killed=killed,
            backend=self.backend,
            truncated=truncated,
        )


class MockSandbox:
    backend = "mock"

    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg

    def exec(
        self, command: str, validation: ValidationResult, timeout_s: int, max_output: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> ExecResult:
        stdout = f"[mock sandbox] command accepted but not executed: {command}\n"
        stdout, stderr, truncated = _truncate_outputs(stdout, "", max_output)
        return ExecResult(
            command=command,
            validation=validation,
            stdout=stdout,
            stderr=stderr,
            exit_code=0,
            duration_ms=0,
            backend=self.backend,
            truncated=truncated,
        )


class DisabledSandbox:
    backend = "disabled"

    def __init__(self, cfg: SandboxConfig, reason: str = ""):
        self.cfg = cfg
        self.reason = reason or "沙箱执行已禁用；请配置可用的 Docker 隔离后端"

    def exec(
        self, command: str, validation: ValidationResult, timeout_s: int, max_output: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> ExecResult:
        return ExecResult(
            command=command,
            validation=validation,
            stderr=self.reason,
            exit_code=-3,
            backend=self.backend,
        )


def build_docker_args(command: str, cfg: SandboxConfig) -> List[str]:
    args = [
        "run",
        "--rm",
        "-i",
        "--security-opt",
        "no-new-privileges",
        "--cap-drop",
        "ALL",
    ]
    if cfg.network_disabled:
        args.extend(["--network", "none"])
    if cfg.read_only_rootfs:
        args.extend(["--read-only", "--tmpfs", "/tmp:rw,size=64m"])
    if cfg.memory_mb > 0:
        args.extend(["--memory", f"{cfg.memory_mb}m"])
    if cfg.cpu_percent > 0:
        args.extend(["--cpus", f"{cfg.cpu_percent / 100.0:.2f}"])
    if cfg.max_pids > 0:
        args.extend(["--pids-limit", str(cfg.max_pids)])
    args.extend([cfg.image, "sh", "-c", command])
    return args


def exec_command_sandbox(
    args: Dict[str, Any],
    cfg: Optional[Any] = None,
    *,
    cancel_event: Optional[threading.Event] = None,
    max_timeout_s: int = 30,
) -> ExecResult:
    sandbox_cfg = SandboxConfig.from_obj(cfg)
    policy = SandboxPolicySnapshot.from_obj(sandbox_cfg, max_timeout_s=max_timeout_s)
    command = str(args.get("command", "")).strip()
    confirm = _truthy(args.get("confirm"))
    timeout_s = min(
        max(int(args.get("timeout_s", sandbox_cfg.timeout_s) or sandbox_cfg.timeout_s), 1),
        policy.max_timeout_s,
    )
    max_output = min(
        max(int(args.get("max_output", policy.max_output) or policy.max_output), 200),
        SANDBOX_MAX_OUTPUT_CHARS,
    )
    validation = validate_command(command, sandbox_cfg)

    if validation.level == "block":
        return ExecResult(command=command, validation=validation, exit_code=-1, backend=_backend_name(sandbox_cfg))
    if validation.level == "warn" and not confirm:
        return ExecResult(command=command, validation=validation, exit_code=-2, backend=_backend_name(sandbox_cfg))

    if sandbox_cfg.backend == "docker":
        backend = DockerSandbox(sandbox_cfg)
    elif sandbox_cfg.backend == "mock":
        backend = MockSandbox(sandbox_cfg)
    elif sandbox_cfg.backend == "local" and sandbox_cfg.allow_unsafe_local:
        backend = LocalSandbox(sandbox_cfg)
    elif sandbox_cfg.backend == "local":
        backend = DisabledSandbox(
            sandbox_cfg,
            "Local Sandbox 无法落实断网、只读根目录和资源限制，已按 fail-closed 策略拒绝执行",
        )
    else:
        backend = DisabledSandbox(sandbox_cfg)
    return backend.exec(command, validation, timeout_s, max_output, cancel_event=cancel_event)


def _run_cancellable_process(
    argv: List[str],
    *,
    timeout_s: int,
    cancel_event: Optional[threading.Event],
    cwd: Optional[str] = None,
) -> tuple[str, str, int, bool]:
    """Poll a process so cancellation terminates it instead of waiting for timeout."""
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    started = time.monotonic()
    killed = False
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            killed = True
            proc.terminate()
            break
        if time.monotonic() - started >= timeout_s:
            killed = True
            proc.terminate()
            break
        time.sleep(0.05)
    if killed:
        try:
            stdout, stderr = proc.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
        return stdout or "", stderr or "", -9, True
    stdout, stderr = proc.communicate()
    return stdout or "", stderr or "", int(proc.returncode or 0), False


def sandbox_status(cfg: Optional[Any] = None) -> Dict[str, Any]:
    sandbox_cfg = SandboxConfig.from_obj(cfg)
    policy = SandboxPolicySnapshot.from_obj(sandbox_cfg)
    configured_backend = sandbox_cfg.backend
    if configured_backend == "docker":
        docker = DockerSandbox(sandbox_cfg)
        available = docker.available()
        effective_backend = "docker" if available else "unavailable"
    elif configured_backend == "mock":
        available = True
        effective_backend = "mock"
    elif configured_backend == "local" and sandbox_cfg.allow_unsafe_local:
        available = True
        effective_backend = "local-unsafe"
    elif configured_backend == "local":
        available = False
        effective_backend = "disabled"
    else:
        available = False
        effective_backend = "disabled"
    return {
        "configured_backend": configured_backend,
        "backend": effective_backend,
        "available": available,
        "image": sandbox_cfg.image,
        "timeout_s": sandbox_cfg.timeout_s,
        "max_output": sandbox_cfg.max_output,
        "memory_mb": sandbox_cfg.memory_mb,
        "cpu_percent": sandbox_cfg.cpu_percent,
        "max_pids": sandbox_cfg.max_pids,
        "network_disabled": sandbox_cfg.network_disabled,
        "read_only_rootfs": sandbox_cfg.read_only_rootfs,
        "allow_unsafe_local": sandbox_cfg.allow_unsafe_local,
        "allowlist": sorted(sandbox_cfg.allowlist),
        "max_command_chars": policy.max_command_chars,
        "max_timeout_s": policy.max_timeout_s,
    }


def _backend_name(cfg: SandboxConfig) -> str:
    if cfg.backend == "docker":
        return "docker"
    if cfg.backend == "mock":
        return "mock"
    if cfg.backend == "local" and cfg.allow_unsafe_local:
        return "local-unsafe"
    return "disabled"


def _truncate_outputs(stdout: str, stderr: str, max_output: int) -> tuple:
    combined_len = len(stdout) + len(stderr)
    truncated = combined_len > max_output
    if truncated:
        stdout = stdout[:max_output]
        remaining = max(0, max_output - len(stdout))
        stderr = stderr[:remaining]
    return stdout, stderr, truncated


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "on", "确认", "是"}
