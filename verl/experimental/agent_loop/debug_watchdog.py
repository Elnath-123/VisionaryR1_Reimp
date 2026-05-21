"""Debug watchdog for diagnosing AgentLoopWorker / vLLM server crashes and hangs.

This module installs:
1. A signal handler that logs full stack traces on SIGTERM/SIGINT/SIGUSR1.
2. A periodic background thread that logs GPU memory, CPU memory, thread stacks, and process status.
3. GPU error checking (CUDA ECC errors, Xid errors) via pynvml.
4. faulthandler for C-level stack dumps on hang (repeating timer).
5. Async event loop hang detection for vLLMHttpServer.
6. Per-request timing tracker for generate() calls.

Usage:
    from verl.experimental.agent_loop.debug_watchdog import install_watchdog
    install_watchdog(log_dir="/path/to/debug_logs", interval=30)

    # For vLLMHttpServer (async actor):
    from verl.experimental.agent_loop.debug_watchdog import install_async_hang_detector, RequestTracker
    install_async_hang_detector(loop, log_path, timeout=45)
    tracker = RequestTracker(log_path, timeout=120)
"""

import atexit
import datetime
import faulthandler
import logging
import os
import signal
import sys
import threading
import time
import traceback

logger = logging.getLogger("debug_watchdog")

_watchdog_thread = None
_stop_event = threading.Event()


def _get_timestamp():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _get_gpu_info():
    """Get GPU memory usage and error status via pynvml."""
    lines = []
    try:
        import pynvml
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used_mb = mem_info.used / 1024 / 1024
            total_mb = mem_info.total / 1024 / 1024
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            # Check for ECC errors
            try:
                ecc_errors = pynvml.nvmlDeviceGetTotalEccErrors(
                    handle, pynvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, pynvml.NVML_VOLATILE_ECC
                )
            except Exception:
                ecc_errors = "N/A"
            # Check XID errors
            try:
                xid = pynvml.nvmlDeviceGetCurrentClocksEventReasons(handle)
            except Exception:
                xid = "N/A"
            lines.append(
                f"  GPU{i}: mem={used_mb:.0f}/{total_mb:.0f}MB "
                f"util_gpu={util.gpu}% util_mem={util.memory}% "
                f"ecc_uncorrected={ecc_errors} clocks_event={xid}"
            )
        pynvml.nvmlShutdown()
    except Exception as e:
        lines.append(f"  GPU info unavailable: {e}")
    return "\n".join(lines)


def _get_cpu_mem_info():
    """Get CPU memory usage for current process."""
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        rss_gb = mem.rss / 1024 / 1024 / 1024
        vms_gb = mem.vms / 1024 / 1024 / 1024
        # System-wide memory
        sys_mem = psutil.virtual_memory()
        sys_used_gb = sys_mem.used / 1024 / 1024 / 1024
        sys_total_gb = sys_mem.total / 1024 / 1024 / 1024
        return (
            f"  Process: RSS={rss_gb:.2f}GB VMS={vms_gb:.2f}GB\n"
            f"  System:  used={sys_used_gb:.1f}/{sys_total_gb:.1f}GB ({sys_mem.percent}%)"
        )
    except Exception as e:
        return f"  CPU mem info unavailable: {e}"


def _get_thread_stacks():
    """Get stack traces of all threads in current process."""
    lines = []
    for thread_id, frame in sys._current_frames().items():
        # Try to get thread name
        thread_name = "unknown"
        for t in threading.enumerate():
            if t.ident == thread_id:
                thread_name = t.name
                break
        lines.append(f"  Thread {thread_id} ({thread_name}):")
        for line in traceback.format_stack(frame):
            lines.append("    " + line.strip())
    return "\n".join(lines)


def _signal_handler(signum, frame):
    """Log full diagnostic info on signal."""
    sig_name = signal.Signals(signum).name
    msg = (
        f"\n{'='*80}\n"
        f"[DEBUG_WATCHDOG] Signal received: {sig_name} (signum={signum})\n"
        f"Timestamp: {_get_timestamp()}\n"
        f"PID: {os.getpid()}\n"
        f"{'='*80}\n"
        f"--- Current thread stack ---\n"
        f"{''.join(traceback.format_stack(frame))}\n"
        f"--- All thread stacks ---\n"
        f"{_get_thread_stacks()}\n"
        f"--- GPU Info ---\n"
        f"{_get_gpu_info()}\n"
        f"--- CPU Memory ---\n"
        f"{_get_cpu_mem_info()}\n"
        f"{'='*80}\n"
    )
    logger.critical(msg)
    _write_to_debug_file(msg)
    # Re-raise the signal for default handling (so the process actually exits)
    if signum == signal.SIGTERM:
        sys.exit(1)


def _write_to_debug_file(msg):
    """Write directly to the debug log file."""
    log_path = getattr(_write_to_debug_file, "_log_path", None)
    if log_path:
        try:
            with open(log_path, "a") as f:
                f.write(msg + "\n")
                f.flush()
        except Exception:
            pass


def _watchdog_loop(interval, dump_stacks=False):
    """Periodic monitoring loop.

    Args:
        interval: Seconds between heartbeats.
        dump_stacks: If True, dump all thread stacks on every heartbeat (for hang diagnosis).
    """
    iteration = 0
    while not _stop_event.is_set():
        iteration += 1
        try:
            parts = [
                f"[DEBUG_WATCHDOG] Heartbeat #{iteration} | "
                f"ts={_get_timestamp()} | pid={os.getpid()}",
                f"--- GPU Info ---\n{_get_gpu_info()}",
                f"--- CPU Memory ---\n{_get_cpu_mem_info()}",
            ]
            if dump_stacks:
                parts.append(f"--- All Thread Stacks ---\n{_get_thread_stacks()}")
            # Check for active requests if tracker is available
            if RequestTracker._instance is not None:
                parts.append(f"--- Active Requests ---\n{RequestTracker._instance.get_status()}")
            msg = "\n".join(parts) + "\n"
            logger.info(msg)
            _write_to_debug_file(msg)
        except Exception as e:
            logger.warning(f"[DEBUG_WATCHDOG] Error in watchdog loop: {e}")
        _stop_event.wait(interval)


def install_watchdog(log_dir: str = "", interval: int = 60, log_filename: str = "",
                     dump_stacks: bool = False, faulthandler_timeout: int = 120):
    """Install the debug watchdog.

    Args:
        log_dir: Directory to write the debug log file. If empty, uses /tmp.
        interval: Seconds between periodic heartbeat checks.
        log_filename: Custom log filename. If empty, auto-generates based on PID and hostname.
        dump_stacks: If True, dump all thread stacks on every heartbeat.
        faulthandler_timeout: Seconds for faulthandler.dump_traceback_later(). 0 to disable.
    """
    global _watchdog_thread

    if _watchdog_thread is not None:
        return  # Already installed

    # Determine log path
    if not log_dir:
        log_dir = "/tmp/verl_debug_watchdog"
    os.makedirs(log_dir, exist_ok=True)

    if not log_filename:
        import socket
        hostname = socket.gethostname()
        log_filename = f"watchdog_pid{os.getpid()}_{hostname}.log"

    log_path = os.path.join(log_dir, log_filename)
    _write_to_debug_file._log_path = log_path

    # Setup file handler for the logger
    handler = logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)

    # Write initial info
    init_msg = (
        f"{'='*80}\n"
        f"[DEBUG_WATCHDOG] Installed at {_get_timestamp()}\n"
        f"PID: {os.getpid()}\n"
        f"Log file: {log_path}\n"
        f"Interval: {interval}s\n"
        f"Dump stacks: {dump_stacks}\n"
        f"Faulthandler timeout: {faulthandler_timeout}s\n"
        f"Python: {sys.version}\n"
        f"{'='*80}\n"
    )
    _write_to_debug_file(init_msg)

    # Install signal handlers
    try:
        signal.signal(signal.SIGTERM, _signal_handler)
        signal.signal(signal.SIGUSR1, _signal_handler)
        _write_to_debug_file("[DEBUG_WATCHDOG] Signal handlers installed (SIGTERM, SIGUSR1)\n")
    except Exception as e:
        _write_to_debug_file(f"[DEBUG_WATCHDOG] Failed to install signal handlers: {e}\n")

    # Install faulthandler for C-level stack dump on hang
    # This writes to a file and repeats every `faulthandler_timeout` seconds
    if faulthandler_timeout > 0:
        try:
            fh_path = os.path.join(log_dir, f"faulthandler_pid{os.getpid()}_{log_filename}")
            fh_file = open(fh_path, "a")
            faulthandler.enable(file=fh_file)
            faulthandler.dump_traceback_later(
                timeout=faulthandler_timeout, repeat=True, file=fh_file, exit=False
            )
            _write_to_debug_file(
                f"[DEBUG_WATCHDOG] faulthandler.dump_traceback_later installed "
                f"(timeout={faulthandler_timeout}s, repeat=True, file={fh_path})\n"
            )
        except Exception as e:
            _write_to_debug_file(f"[DEBUG_WATCHDOG] Failed to install faulthandler: {e}\n")

    # Register atexit handler
    def _atexit_handler():
        msg = (
            f"\n{'='*80}\n"
            f"[DEBUG_WATCHDOG] Process exiting via atexit\n"
            f"Timestamp: {_get_timestamp()}\n"
            f"PID: {os.getpid()}\n"
            f"--- All thread stacks ---\n"
            f"{_get_thread_stacks()}\n"
            f"--- GPU Info ---\n"
            f"{_get_gpu_info()}\n"
            f"--- CPU Memory ---\n"
            f"{_get_cpu_mem_info()}\n"
            f"{'='*80}\n"
        )
        _write_to_debug_file(msg)
        _stop_event.set()

    atexit.register(_atexit_handler)

    # Start background watchdog thread
    _watchdog_thread = threading.Thread(
        target=_watchdog_loop, args=(interval, dump_stacks), daemon=True
    )
    _watchdog_thread.start()

    return log_path


# ============================================================================
# Async Event Loop Hang Detection (for vLLMHttpServer)
# ============================================================================

class AsyncHangDetector:
    """Detects if the asyncio event loop is blocked/hung.

    Runs a background thread that checks if a scheduled asyncio callback
    executes within a timeout. If not, dumps all thread stacks.
    """

    def __init__(self, loop, log_path: str, check_interval: float = 10.0, hang_threshold: float = 30.0):
        """
        Args:
            loop: The asyncio event loop to monitor.
            log_path: Path to write hang detection logs.
            check_interval: Seconds between hang checks.
            hang_threshold: Seconds without event loop response to declare a hang.
        """
        self._loop = loop
        self._log_path = log_path
        self._check_interval = check_interval
        self._hang_threshold = hang_threshold
        self._last_response_time = time.time()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True, name="async-hang-detector")

    def start(self):
        self._thread.start()
        self._write(f"[ASYNC_HANG_DETECTOR] Started (check_interval={self._check_interval}s, "
                    f"hang_threshold={self._hang_threshold}s)\n")

    def stop(self):
        self._stop.set()

    def _write(self, msg):
        try:
            with open(self._log_path, "a") as f:
                f.write(f"{_get_timestamp()} {msg}\n")
                f.flush()
        except Exception:
            pass

    def _heartbeat_callback(self):
        """Called from the event loop to prove it's alive."""
        self._last_response_time = time.time()

    def _monitor_loop(self):
        """Background thread that periodically pings the event loop."""
        while not self._stop.is_set():
            self._stop.wait(self._check_interval)
            if self._stop.is_set():
                break

            # Schedule a callback on the event loop
            try:
                self._loop.call_soon_threadsafe(self._heartbeat_callback)
            except RuntimeError:
                # Loop is closed
                self._write("[ASYNC_HANG_DETECTOR] Event loop is closed, stopping monitor.\n")
                break

            # Wait a short time for the callback to execute
            time.sleep(2.0)

            # Check if the callback executed
            elapsed = time.time() - self._last_response_time
            if elapsed > self._hang_threshold:
                # HANG DETECTED!
                self._write(
                    f"\n{'!'*80}\n"
                    f"[ASYNC_HANG_DETECTOR] *** EVENT LOOP HANG DETECTED ***\n"
                    f"Event loop has not responded for {elapsed:.1f}s (threshold={self._hang_threshold}s)\n"
                    f"Timestamp: {_get_timestamp()}\n"
                    f"PID: {os.getpid()}\n"
                    f"--- All Thread Stacks (HANG STATE) ---\n"
                    f"{_get_thread_stacks()}\n"
                    f"--- GPU Info ---\n"
                    f"{_get_gpu_info()}\n"
                    f"--- CPU Memory ---\n"
                    f"{_get_cpu_mem_info()}\n"
                    f"--- Active Requests ---\n"
                    f"{RequestTracker._instance.get_status() if RequestTracker._instance else 'N/A'}\n"
                    f"{'!'*80}\n"
                )
                # Also dump via faulthandler for C-level stacks
                try:
                    faulthandler.dump_traceback(file=open(self._log_path, "a"), all_threads=True)
                except Exception:
                    pass


def install_async_hang_detector(loop, log_path: str, check_interval: float = 10.0, hang_threshold: float = 30.0):
    """Install async event loop hang detector.

    Args:
        loop: asyncio event loop to monitor.
        log_path: Path to write hang detection logs.
        check_interval: Seconds between checks.
        hang_threshold: Seconds without response to declare hang.

    Returns:
        AsyncHangDetector instance.
    """
    detector = AsyncHangDetector(loop, log_path, check_interval, hang_threshold)
    detector.start()
    return detector


# ============================================================================
# Per-Request Timing Tracker (for generate() calls)
# ============================================================================

class RequestTracker:
    """Tracks active generate() requests and detects timeouts.

    Singleton-ish: stores instance in class variable for watchdog access.
    """

    _instance = None

    def __init__(self, log_path: str, timeout: float = 120.0):
        """
        Args:
            log_path: Path to write timeout alerts.
            timeout: Seconds after which a request is considered hung.
        """
        self._log_path = log_path
        self._timeout = timeout
        self._active_requests = {}  # request_id -> (start_time, prompt_len)
        self._lock = threading.Lock()
        self._completed_count = 0
        self._timeout_count = 0
        RequestTracker._instance = self

    def start_request(self, request_id: str, prompt_len: int = 0):
        """Record the start of a generate() call."""
        with self._lock:
            self._active_requests[request_id] = (time.time(), prompt_len)

    def end_request(self, request_id: str):
        """Record the end of a generate() call."""
        with self._lock:
            if request_id in self._active_requests:
                start_time, _ = self._active_requests.pop(request_id)
                elapsed = time.time() - start_time
                self._completed_count += 1
                # Log slow requests (>30s)
                if elapsed > 30:
                    self._write(
                        f"[REQUEST_TRACKER] Slow request completed: id={request_id} "
                        f"elapsed={elapsed:.1f}s\n"
                    )

    def get_status(self) -> str:
        """Get status of all active requests (for heartbeat logging)."""
        with self._lock:
            if not self._active_requests:
                return f"  No active requests (completed={self._completed_count}, timeouts={self._timeout_count})"
            lines = [f"  Active: {len(self._active_requests)}, "
                     f"Completed: {self._completed_count}, Timeouts: {self._timeout_count}"]
            now = time.time()
            for req_id, (start_time, prompt_len) in self._active_requests.items():
                elapsed = now - start_time
                status = "HUNG!" if elapsed > self._timeout else "running"
                lines.append(f"    {req_id}: elapsed={elapsed:.1f}s prompt_len={prompt_len} [{status}]")
                if elapsed > self._timeout:
                    self._timeout_count += 1
            return "\n".join(lines)

    def check_timeouts(self) -> list:
        """Check for timed-out requests. Returns list of timed-out request_ids."""
        timed_out = []
        now = time.time()
        with self._lock:
            for req_id, (start_time, prompt_len) in self._active_requests.items():
                elapsed = now - start_time
                if elapsed > self._timeout:
                    timed_out.append((req_id, elapsed, prompt_len))
        if timed_out:
            self._write(
                f"\n{'!'*80}\n"
                f"[REQUEST_TRACKER] *** TIMED OUT REQUESTS DETECTED ***\n"
                f"Timestamp: {_get_timestamp()}\n"
                f"PID: {os.getpid()}\n"
            )
            for req_id, elapsed, prompt_len in timed_out:
                self._write(f"  Request {req_id}: elapsed={elapsed:.1f}s prompt_len={prompt_len}\n")
            self._write(
                f"--- All Thread Stacks ---\n"
                f"{_get_thread_stacks()}\n"
                f"--- GPU Info ---\n"
                f"{_get_gpu_info()}\n"
                f"{'!'*80}\n"
            )
        return timed_out

    def _write(self, msg):
        try:
            with open(self._log_path, "a") as f:
                f.write(msg)
                f.flush()
        except Exception:
            pass


# ============================================================================
# Combined installer for vLLMHttpServer actor
# ============================================================================

def install_vllm_server_watchdog(log_dir: str = "", interval: int = 15,
                                 hang_threshold: float = 45.0,
                                 request_timeout: float = 180.0,
                                 faulthandler_timeout: int = 60):
    """Install comprehensive hang detection for vLLMHttpServer actor.

    This is the all-in-one installer that sets up:
    1. Basic watchdog with thread stack dumps every heartbeat
    2. faulthandler for C-level hang detection
    3. RequestTracker for per-request timing

    The AsyncHangDetector should be installed separately after the event loop is running.

    Args:
        log_dir: Log directory.
        interval: Heartbeat interval (shorter for server actor).
        hang_threshold: Seconds for async hang detection.
        request_timeout: Seconds per-request timeout.
        faulthandler_timeout: Seconds for faulthandler repeating dump.

    Returns:
        tuple: (log_path, request_tracker)
    """
    import socket
    hostname = socket.gethostname()

    if not log_dir:
        log_dir = "/tmp/verl_debug_watchdog"
    os.makedirs(log_dir, exist_ok=True)

    log_filename = f"vllm_server_pid{os.getpid()}_{hostname}.log"
    log_path = os.path.join(log_dir, log_filename)

    # Install base watchdog with stack dumps enabled
    install_watchdog(
        log_dir=log_dir,
        interval=interval,
        log_filename=log_filename,
        dump_stacks=True,
        faulthandler_timeout=faulthandler_timeout,
    )

    # Create request tracker
    tracker = RequestTracker(log_path=log_path, timeout=request_timeout)

    _write_to_debug_file(
        f"[DEBUG_WATCHDOG] vLLM server watchdog fully installed\n"
        f"  hang_threshold={hang_threshold}s\n"
        f"  request_timeout={request_timeout}s\n"
        f"  heartbeat_interval={interval}s\n"
    )

    return log_path, tracker
