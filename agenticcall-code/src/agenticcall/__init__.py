"""AgenticCall evaluation toolkit.

Metrics, statistical tests, streaming decision logic, RTC degradations and
latency measurement used in "AgenticCall: A Real-Time Multimodal Framework
for Detecting AI-Agent Impersonation in Live Video Communication".
"""
from . import metrics, stats, streaming, rtc, timing

__version__ = "1.0.0"
__all__ = ["metrics", "stats", "streaming", "rtc", "timing"]
