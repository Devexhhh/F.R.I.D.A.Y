"""
System tools — time and live machine diagnostics.
"""

import datetime
import platform

import psutil


def current_time() -> str:
    return datetime.datetime.now().astimezone().strftime("%A, %d %B %Y, %I:%M %p (%Z)")


def os_name() -> str:
    if platform.system() == "Windows":
        try:
            build = int(platform.version().split(".")[2])
        except (IndexError, ValueError):
            build = 0
        return f"Windows {'11' if build >= 22000 else platform.release()} (build {build})"
    return f"{platform.system()} {platform.release()}"


def system_status() -> str:
    cpu = psutil.cpu_percent(interval=0.5)
    mem = psutil.virtual_memory()
    partitions = psutil.disk_partitions()
    disk = psutil.disk_usage(partitions[0].mountpoint if partitions else "/")
    uptime = datetime.datetime.now() - datetime.datetime.fromtimestamp(psutil.boot_time())
    hours, rem = divmod(int(uptime.total_seconds()), 3600)
    parts = [
        f"OS: {os_name()}",
        f"CPU load: {cpu:.0f}% across {psutil.cpu_count()} threads",
        f"Memory: {mem.percent:.0f}% used ({mem.used / 1e9:.1f} of {mem.total / 1e9:.1f} GB)",
        f"Main disk: {disk.percent:.0f}% used ({disk.free / 1e9:.0f} GB free)",
        f"Uptime: {hours} hours {rem // 60} minutes",
    ]
    battery = psutil.sensors_battery()
    if battery is not None:
        state = "charging" if battery.power_plugged else "on battery"
        parts.append(f"Battery: {battery.percent:.0f}% ({state})")
    return "\n".join(parts)


def register(mcp):

    @mcp.tool()
    def get_current_time() -> str:
        """Get the current local date and time."""
        return current_time()

    @mcp.tool()
    def get_system_status() -> str:
        """Run diagnostics on this computer: CPU, memory, disk, battery and uptime."""
        return system_status()
