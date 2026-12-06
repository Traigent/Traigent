"""Local Edge Analytics statistics.

This module aggregates usage statistics from the local session store to drive the
local upgrade hints. It performs no network I/O: nothing here is sent anywhere.
"""

# Traceability: CONC-Layer-Core CONC-Quality-Observability CONC-Quality-Performance FUNC-ANALYTICS REQ-ANLY-011 SYNC-Observability

import logging
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from traigent._version import get_version
from traigent.api.types import OptimizationStatus
from traigent.config.types import ExecutionMode, TraigentConfig
from traigent.storage.local_storage import LocalStorageManager

logger = logging.getLogger(__name__)


def _average_config_space_size(completed_sessions: list[Any]) -> float:
    # Configuration space complexity (aggregated)
    config_space_sizes: list[int] = []
    for session in completed_sessions:
        if hasattr(session, "optimization_config") and session.optimization_config:
            config_space = session.optimization_config.get("configuration_space", {})
            if isinstance(config_space, dict):
                config_space_sizes.append(len(config_space))

    avg_config_space_size = (
        sum(config_space_sizes) / len(config_space_sizes) if config_space_sizes else 0
    )

    return avg_config_space_size


class LocalAnalytics:
    """Computes local usage statistics for Edge Analytics mode (no network I/O)."""

    def __init__(self, config: TraigentConfig) -> None:
        """Initialize analytics collector.

        Args:
            config: Traigent configuration with analytics settings
        """
        self.config = config
        storage_path_option = config.get_local_storage_path()
        storage_path_str = storage_path_option or str(Path.home() / ".traigent")
        self.storage = LocalStorageManager(storage_path_str)
        self.enabled = config.enable_usage_analytics and (
            config.execution_mode == ExecutionMode.LOCAL.value
        )

        # Get or create anonymous user ID
        self.user_id = self._get_or_create_user_id()

    def _get_or_create_user_id(self) -> str:
        """Get or create an anonymous user identifier."""
        if self.config.anonymous_user_id:
            return self.config.anonymous_user_id

        # Check for existing ID in storage
        analytics_file = Path(self.storage.storage_path) / ".analytics_id"
        if analytics_file.exists():
            try:
                return analytics_file.read_text().strip()
            except Exception as e:
                logger.debug(f"Could not read analytics ID from storage: {e}")

        # Create new anonymous ID
        user_id = str(uuid.uuid4())
        try:
            analytics_file.write_text(user_id)
        except Exception as e:
            logger.debug(f"Could not save analytics ID: {e}")

        return user_id

    def collect_usage_stats(self) -> dict[str, Any]:
        """Collect privacy-safe aggregated usage statistics.

        Returns:
            Dictionary containing aggregated, non-sensitive stats
        """
        if not self.enabled:
            return {}

        try:
            sessions = self.storage.list_sessions()
            completed_sessions = [
                s for s in sessions if s.status == OptimizationStatus.COMPLETED.value
            ]
            failed_sessions = [
                s for s in sessions if s.status == OptimizationStatus.FAILED.value
            ]

            # Calculate aggregated metrics
            total_trials = sum(
                s.completed_trials for s in sessions
            )  # Use completed_trials as total
            total_completed_trials = sum(s.completed_trials for s in sessions)

            # Function complexity metrics (no actual function names)
            function_count = len({s.function_name for s in sessions})
            avg_trials_per_session = total_trials / len(sessions) if sessions else 0

            # Time-based aggregations
            now = datetime.now(UTC)
            recent_sessions = [
                s
                for s in sessions
                if datetime.fromisoformat(s.created_at) > now - timedelta(days=30)
            ]

            avg_config_space_size = _average_config_space_size(completed_sessions)

            # Performance improvement metrics (aggregated)
            improvements: list[float] = []
            for session in completed_sessions:
                summary = self.storage.get_session_summary(session.session_id)
                if isinstance(summary, dict):
                    value = summary.get("improvement")
                    if isinstance(value, (int, float)):
                        improvements.append(float(value))

            avg_improvement = (
                sum(improvements) / len(improvements) if improvements else None
            )

            return {
                # Basic usage metrics
                "total_sessions": len(sessions),
                "completed_sessions": len(completed_sessions),
                "failed_sessions": len(failed_sessions),
                "total_trials": total_trials,
                "total_completed_trials": total_completed_trials,
                "unique_functions_optimized": function_count,
                # Complexity and performance metrics
                "avg_trials_per_session": round(avg_trials_per_session, 2),
                "avg_config_space_size": round(avg_config_space_size, 2),
                "avg_improvement_percent": (
                    round(avg_improvement * 100, 2)
                    if avg_improvement is not None
                    else None
                ),
                # Time-based metrics
                "sessions_last_30_days": len(recent_sessions),
                "days_since_first_use": self._get_days_since_first_use(),
                # Version and environment (non-sensitive)
                "sdk_version": get_version(),
                "execution_mode": self.config.execution_mode,
                "timestamp": datetime.now(UTC).isoformat(),
                # Anonymous user tracking
                "anonymous_user_id": self.user_id,
                # No sensitive data included:
                # - No function names, parameters, or values
                # - No file paths or user information
                # - No actual optimization results
                # - No API keys or credentials
            }

        except Exception as e:
            logger.debug(f"Error collecting usage stats: {e}")
            return {}

    def _get_days_since_first_use(self) -> int:
        """Calculate days since first optimization session."""
        try:
            sessions = self.storage.list_sessions()
            if not sessions:
                return 0

            earliest_session = min(
                sessions, key=lambda s: datetime.fromisoformat(s.created_at)
            )

            first_use = datetime.fromisoformat(earliest_session.created_at)
            return (datetime.now(UTC) - first_use).days

        except Exception as e:
            logger.debug(f"Could not calculate days active (defaulting to 0): {e}")
            return 0

    def get_cloud_incentive_data(self) -> dict[str, Any]:
        """Generate data for cloud adoption incentives.

        Returns:
            Dictionary with cloud adoption messaging and value props
        """
        stats = self.collect_usage_stats()
        if not stats:
            return {}

        # Calculate value propositions based on actual usage
        total_sessions = stats.get("total_sessions", 0)
        avg_trials = stats.get("avg_trials_per_session", 0)
        avg_config_space = stats.get("avg_config_space_size", 0)

        # Estimate time investment
        estimated_time_per_trial = 2  # minutes (conservative estimate)
        total_time_invested = stats.get("total_trials", 0) * estimated_time_per_trial

        # Cloud benefits messaging based on usage patterns
        benefits = {
            "algorithm_upgrade": {
                "current": "Random/Grid search only",
                "cloud": "Bayesian optimization (3-5x faster)",
                "value": f"Could save ~{int(total_time_invested * 0.6)} minutes",
            },
            "trial_limit": {
                "current": f"20 trial limit (avg: {avg_trials:.1f} trials)",
                "cloud": "Unlimited trials",
                "value": "Explore full optimization potential",
            },
            "analytics": {
                "current": "Basic local summaries",
                "cloud": "Advanced web dashboard with insights",
                "value": f"Cross-optimization insights from {total_sessions} sessions",
            },
        }

        # Advanced benefits for power users
        if total_sessions >= 10:
            benefits["team_collaboration"] = {
                "current": "Individual optimization only",
                "cloud": "Team sharing and collaboration",
                "value": f"Share {total_sessions} optimizations with team",
            }

        if avg_config_space >= 5:
            benefits["complex_optimization"] = {
                "current": "Limited to simple parameter spaces",
                "cloud": "Multi-objective and constraint optimization",
                "value": f"Handle complex {avg_config_space:.0f}-parameter spaces",
            }

        return {
            "usage_summary": stats,
            "cloud_benefits": benefits,
            "personalized_message": self._generate_personalized_message(stats),
            "upgrade_urgency": self._calculate_upgrade_urgency(stats),
        }

    def _generate_personalized_message(self, stats: dict[str, Any]) -> str:
        """Generate personalized upgrade message based on usage."""
        total_sessions = stats.get("total_sessions", 0)
        total_trials = stats.get("total_trials", 0)
        avg_improvement = stats.get("avg_improvement_percent")

        if total_sessions >= 20:
            return f"🏆 Power user detected! You've completed {total_sessions} optimizations. Cloud features would supercharge your workflow."
        elif total_trials >= 100:
            return f"📈 You've run {total_trials} trials - cloud Bayesian optimization could reduce this by 60-80%."
        elif avg_improvement and avg_improvement > 20:
            return f"🎯 Great results! {avg_improvement:.1f}% average improvement. Cloud features can help you achieve even more."
        elif total_sessions >= 5:
            return f"✨ You're getting good results with {total_sessions} optimizations. Ready for advanced algorithms?"
        else:
            return "🚀 Great start! Cloud features unlock advanced optimization algorithms and unlimited trials."

    def _calculate_upgrade_urgency(self, stats: dict[str, Any]) -> str:
        """Calculate upgrade urgency based on usage patterns."""
        total_sessions = stats.get("total_sessions", 0)
        avg_trials = stats.get("avg_trials_per_session", 0)
        days_used = stats.get("days_since_first_use", 0)

        # High urgency indicators
        if avg_trials >= 15:  # Hitting trial limits
            return "high"
        elif total_sessions >= 15:  # Heavy usage
            return "high"
        elif total_sessions >= 5 and days_used >= 7:  # Regular usage over time
            return "medium"
        elif total_sessions >= 3:  # Some usage
            return "low"
        else:
            return "none"


# Integration with existing incentive system
def get_enhanced_cloud_incentives(config: TraigentConfig) -> dict[str, Any]:
    """Get enhanced cloud incentives with real usage data."""
    analytics = LocalAnalytics(config)
    return analytics.get_cloud_incentive_data()
