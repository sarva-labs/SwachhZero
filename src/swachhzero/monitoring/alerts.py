"""Alert definitions, threshold evaluation, and notification management.

Provides configurable alert rules for environmental thresholds, system
health, and model drift detection with multi-channel notification
delivery (log, webhook, email stub).

Classes
-------
* :class:`AlertSeverity` — alert severity levels
* :class:`AlertRule` — single alert rule with condition evaluation
* :class:`AlertEvent` — a fired alert instance
* :class:`AlertManager` — coordinates rule evaluation and dispatch
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger

__all__ = [
    "AlertEvent",
    "AlertManager",
    "AlertRule",
    "AlertSeverity",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums & models
# ---------------------------------------------------------------------------

class AlertSeverity(str, Enum):
    """Severity levels for alerts."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


class AlertCondition(str, Enum):
    """Supported comparison operators for threshold evaluation."""

    GREATER_THAN = "gt"
    GREATER_EQUAL = "gte"
    LESS_THAN = "lt"
    LESS_EQUAL = "lte"
    EQUAL = "eq"
    NOT_EQUAL = "neq"


class AlertEvent(BaseModel):
    """A fired alert event with metadata."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    rule_name: str
    severity: AlertSeverity
    metric_name: str
    current_value: float
    threshold: float
    condition: str
    message: str
    fired_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    resolved: bool = False
    acknowledged: bool = False
    labels: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Alert rule
# ---------------------------------------------------------------------------

class AlertRule:
    """A single alert rule definition.

    Evaluates conditions against metric values and tracks cooldown
    periods to avoid alert storms.

    Parameters
    ----------
    name:
        Human-readable rule name.
    metric_name:
        Name of the metric to evaluate.
    condition:
        Comparison operator (``"gt"``, ``"gte"``, ``"lt"``, ``"lte"``, etc.).
    threshold:
        Numeric threshold value.
    severity:
        Alert severity when fired.
    cooldown_minutes:
        Minimum minutes between repeated firings.
    message_template:
        Alert message with ``{metric}``, ``{value}``, ``{threshold}`` placeholders.
    labels:
        Extra labels attached to fired events.
    """

    def __init__(
        self,
        name: str,
        metric_name: str,
        condition: str = "gt",
        threshold: float = 0.0,
        severity: str | AlertSeverity = AlertSeverity.WARNING,
        cooldown_minutes: int = 60,
        message_template: str = "{metric} is {value} (threshold: {threshold})",
        labels: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.metric_name = metric_name
        self.condition = AlertCondition(condition)
        self.threshold = threshold
        self.severity = (
            AlertSeverity(severity) if isinstance(severity, str) else severity
        )
        self.cooldown_minutes = cooldown_minutes
        self.message_template = message_template
        self.labels = labels or {}
        self._last_fired: float | None = None
        self._firing: bool = False

    def evaluate(self, current_value: float) -> AlertEvent | None:
        """Evaluate whether the alert should fire.

        Returns an :class:`AlertEvent` if the condition is met and the
        cooldown period has elapsed; otherwise ``None``.

        Args:
            current_value: Current metric value.

        Returns:
            Fired alert event or ``None``.
        """
        triggered = self._check_condition(current_value)

        if not triggered:
            if self._firing:
                self._firing = False
                logger.info("alert_resolved", rule=self.name, metric=self.metric_name)
            return None

        # Check cooldown
        now = time.monotonic()
        if self._last_fired is not None:
            elapsed_min = (now - self._last_fired) / 60.0
            if elapsed_min < self.cooldown_minutes:
                return None

        self._firing = True
        self._last_fired = now

        message = self.message_template.format(
            metric=self.metric_name,
            value=current_value,
            threshold=self.threshold,
        )

        event = AlertEvent(
            rule_name=self.name,
            severity=self.severity,
            metric_name=self.metric_name,
            current_value=current_value,
            threshold=self.threshold,
            condition=self.condition.value,
            message=message,
            labels=self.labels,
        )

        logger.warning(
            "alert_fired",
            rule=self.name,
            severity=self.severity.value,
            metric=self.metric_name,
            value=current_value,
            threshold=self.threshold,
        )
        return event

    def _check_condition(self, value: float) -> bool:
        """Apply the comparison operator."""
        ops = {
            AlertCondition.GREATER_THAN: value > self.threshold,
            AlertCondition.GREATER_EQUAL: value >= self.threshold,
            AlertCondition.LESS_THAN: value < self.threshold,
            AlertCondition.LESS_EQUAL: value <= self.threshold,
            AlertCondition.EQUAL: value == self.threshold,
            AlertCondition.NOT_EQUAL: value != self.threshold,
        }
        return ops.get(self.condition, False)


# ---------------------------------------------------------------------------
# Alert manager
# ---------------------------------------------------------------------------

class AlertManager:
    """Manages alert rules and notification delivery.

    Coordinates alert evaluation, deduplication, and multi-channel
    notification (structured log, webhook, email stub).

    Usage::

        mgr = AlertManager()
        mgr.add_rule(AlertRule("high_latency", "request_p99", "gt", 2.0))
        events = await mgr.evaluate_all({"request_p99": 3.5})
    """

    def __init__(self) -> None:
        self.rules: list[AlertRule] = []
        self._history: list[AlertEvent] = []
        self._notification_channels: dict[str, Any] = {}
        self._max_history = 1000
        logger.info("alert_manager_initialized")

    # -- Rule management ----------------------------------------------------

    def add_rule(self, rule: AlertRule) -> AlertManager:
        """Register an alert rule.

        Returns self for method chaining.
        """
        self.rules.append(rule)
        logger.info("alert_rule_added", name=rule.name, metric=rule.metric_name)
        return self

    def remove_rule(self, name: str) -> bool:
        """Remove a rule by name. Returns ``True`` if found."""
        original = len(self.rules)
        self.rules = [r for r in self.rules if r.name != name]
        removed = len(self.rules) < original
        if removed:
            logger.info("alert_rule_removed", name=name)
        return removed

    def get_rule(self, name: str) -> AlertRule | None:
        """Find a rule by name."""
        for rule in self.rules:
            if rule.name == name:
                return rule
        return None

    # -- Evaluation ---------------------------------------------------------

    async def evaluate_all(
        self, metrics: dict[str, float]
    ) -> list[AlertEvent]:
        """Evaluate all alert rules against current metric values.

        Args:
            metrics: Dict mapping metric names to current values.

        Returns:
            List of :class:`AlertEvent` instances for triggered alerts.
        """
        events: list[AlertEvent] = []
        for rule in self.rules:
            value = metrics.get(rule.metric_name)
            if value is None:
                continue
            event = rule.evaluate(value)
            if event is not None:
                events.append(event)
                self._record_event(event)

        if events:
            logger.info(
                "alerts_evaluated",
                total_rules=len(self.rules),
                triggered=len(events),
            )
        return events

    # -- Notification -------------------------------------------------------

    async def send_notification(
        self,
        alert: AlertEvent,
        channels: list[str] | None = None,
    ) -> dict[str, bool]:
        """Send alert notification through configured channels.

        Supported channels: ``"log"``, ``"webhook"``, ``"email"``.
        Falls back to structured logging if no channels are specified.

        Args:
            alert: Alert event to notify about.
            channels: Notification channels to use.

        Returns:
            Dict mapping channel name to delivery success.
        """
        channels = channels or ["log"]
        results: dict[str, bool] = {}

        for channel in channels:
            try:
                if channel == "log":
                    results[channel] = self._notify_log(alert)
                elif channel == "webhook":
                    results[channel] = await self._notify_webhook(alert)
                elif channel == "email":
                    results[channel] = await self._notify_email(alert)
                else:
                    logger.warning("unknown_notification_channel", channel=channel)
                    results[channel] = False
            except Exception:
                logger.exception("notification_failed", channel=channel, alert=alert.id)
                results[channel] = False

        return results

    def _notify_log(self, alert: AlertEvent) -> bool:
        """Emit a structured log entry for the alert."""
        log_method = logger.critical if alert.severity == AlertSeverity.EMERGENCY else (
            logger.error if alert.severity == AlertSeverity.CRITICAL else logger.warning
        )
        log_method(
            "alert_notification",
            alert_id=alert.id,
            rule=alert.rule_name,
            severity=alert.severity.value,
            message=alert.message,
            metric=alert.metric_name,
            value=alert.current_value,
        )
        return True

    async def _notify_webhook(self, alert: AlertEvent) -> bool:
        """Send alert to configured webhook endpoint (stub)."""
        webhook_url = self._notification_channels.get("webhook_url")
        if not webhook_url:
            logger.debug("webhook_not_configured", alert=alert.id)
            return False

        logger.info(
            "webhook_notification_queued",
            alert_id=alert.id,
            url=webhook_url,
        )
        # In production, use httpx.AsyncClient to POST alert.model_dump()
        return True

    async def _notify_email(self, alert: AlertEvent) -> bool:
        """Send alert via email (stub)."""
        logger.info("email_notification_queued", alert_id=alert.id)
        # In production, use SMTP or SES
        return True

    def configure_channel(self, channel: str, **config: Any) -> None:
        """Configure a notification channel.

        Args:
            channel: Channel name.
            **config: Channel-specific configuration.
        """
        self._notification_channels[channel] = config
        logger.info("notification_channel_configured", channel=channel)

    # -- History & state ----------------------------------------------------

    def _record_event(self, event: AlertEvent) -> None:
        """Store event in rolling history buffer."""
        self._history.append(event)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

    def get_history(
        self,
        severity: AlertSeverity | None = None,
        limit: int = 50,
    ) -> list[AlertEvent]:
        """Return recent alert history, optionally filtered by severity.

        Args:
            severity: Filter by severity level.
            limit: Maximum events to return.

        Returns:
            List of recent :class:`AlertEvent` instances.
        """
        events = self._history
        if severity is not None:
            events = [e for e in events if e.severity == severity]
        return events[-limit:]

    def acknowledge(self, alert_id: str) -> bool:
        """Mark an alert as acknowledged.

        Returns ``True`` if the alert was found and acknowledged.
        """
        for event in reversed(self._history):
            if event.id == alert_id:
                event.acknowledged = True
                logger.info("alert_acknowledged", alert_id=alert_id)
                return True
        return False


# ---------------------------------------------------------------------------
# Default rules factory
# ---------------------------------------------------------------------------

def create_default_rules() -> list[AlertRule]:
    """Create a set of sensible default alert rules for SwachhZero.

    Returns:
        List of pre-configured :class:`AlertRule` instances.
    """
    return [
        AlertRule(
            name="high_api_latency",
            metric_name="request_p99_seconds",
            condition="gt",
            threshold=2.0,
            severity=AlertSeverity.WARNING,
            cooldown_minutes=15,
            message_template="API P99 latency is {value}s (threshold: {threshold}s)",
            labels={"component": "api"},
        ),
        AlertRule(
            name="high_error_rate",
            metric_name="error_rate_percent",
            condition="gt",
            threshold=5.0,
            severity=AlertSeverity.CRITICAL,
            cooldown_minutes=10,
            message_template="Error rate is {value}% (threshold: {threshold}%)",
            labels={"component": "api"},
        ),
        AlertRule(
            name="model_drift_detected",
            metric_name="prediction_drift_score",
            condition="gt",
            threshold=0.15,
            severity=AlertSeverity.WARNING,
            cooldown_minutes=60,
            message_template="Model drift score is {value} (threshold: {threshold})",
            labels={"component": "inference"},
        ),
        AlertRule(
            name="low_disk_space",
            metric_name="disk_usage_percent",
            condition="gt",
            threshold=90.0,
            severity=AlertSeverity.CRITICAL,
            cooldown_minutes=30,
            message_template="Disk usage is {value}% (threshold: {threshold}%)",
            labels={"component": "infrastructure"},
        ),
        AlertRule(
            name="high_memory_usage",
            metric_name="memory_usage_percent",
            condition="gt",
            threshold=85.0,
            severity=AlertSeverity.WARNING,
            cooldown_minutes=15,
            message_template="Memory usage is {value}% (threshold: {threshold}%)",
            labels={"component": "infrastructure"},
        ),
        AlertRule(
            name="air_quality_hazardous",
            metric_name="aqi_pm25",
            condition="gt",
            threshold=300.0,
            severity=AlertSeverity.EMERGENCY,
            cooldown_minutes=30,
            message_template="PM2.5 AQI is {value} — hazardous (threshold: {threshold})",
            labels={"component": "environment", "domain": "air_quality"},
        ),
    ]
