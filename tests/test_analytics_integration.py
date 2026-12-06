#!/usr/bin/env python3
"""Test script for analytics integration using existing session infrastructure."""

import asyncio
import logging
from datetime import datetime

import pytest

from traigent._version import get_version
from traigent.config import TraigentConfig
from traigent.utils.local_analytics import LocalAnalytics

# Configure logging
logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


@pytest.mark.asyncio
async def test_local_incentive_data():
    """Test local incentive-data generation (nothing is sent anywhere)."""

    # Create test configuration
    print("Creating TraigentConfig...")
    config = TraigentConfig(
        execution_mode="edge_analytics",
        enable_usage_analytics=True,
        anonymous_user_id="test-user-123",
    )
    print("TraigentConfig created successfully")

    # Create analytics instance
    print("Creating LocalAnalytics...")
    analytics = LocalAnalytics(config)
    print("LocalAnalytics created successfully")

    # Force create some test data
    test_stats = {
        "total_sessions": 5,
        "completed_sessions": 4,
        "failed_sessions": 1,
        "total_trials": 100,
        "total_completed_trials": 95,
        "unique_functions_optimized": 3,
        "avg_trials_per_session": 20.0,
        "avg_config_space_size": 4.5,
        "avg_improvement_percent": 25.5,
        "sessions_last_30_days": 5,
        "days_since_first_use": 7,
        "sdk_version": get_version(),
        "execution_mode": "edge_analytics",
        "timestamp": datetime.now().isoformat(),
        "anonymous_user_id": "test-user-123",
    }

    # Override the collect_usage_stats method for testing
    original_collect = analytics.collect_usage_stats
    analytics.collect_usage_stats = lambda: test_stats

    # Test cloud incentive data generation
    logger.info("\nTesting cloud incentive data generation...")
    incentive_data = analytics.get_cloud_incentive_data()

    # Now restore original method
    analytics.collect_usage_stats = original_collect

    assert incentive_data is not None, "Failed to generate cloud incentive data"
    assert "usage_summary" in incentive_data, "Missing usage_summary in incentive data"
    has_cloud_benefits = "cloud_benefits" in incentive_data
    assert has_cloud_benefits, "Missing cloud_benefits in incentive data"

    logger.info("✅ Cloud incentive data generated:")
    logger.info(
        f"   Usage summary: {incentive_data.get('usage_summary', {}).get('total_sessions')} sessions"
    )
    logger.info(
        f"   Benefits: {len(incentive_data.get('cloud_benefits', {}))} benefit categories"
    )
    logger.info(
        f"   Message: {incentive_data.get('personalized_message', 'No message')}"
    )
    logger.info(f"   Urgency: {incentive_data.get('upgrade_urgency', 'none')}")


@pytest.mark.asyncio
async def test_privacy_mode():
    """Test that privacy mode properly sanitizes data."""

    logger.info("\nTesting privacy mode data sanitization...")

    config = TraigentConfig(
        execution_mode="edge_analytics", enable_usage_analytics=True
    )

    analytics = LocalAnalytics(config)
    stats = analytics.collect_usage_stats()

    # Check that no sensitive data is included
    sensitive_fields = [
        "function_names",
        "parameters",
        "actual_values",
        "file_paths",
        "api_keys",
    ]

    for field in sensitive_fields:
        assert field not in stats, f"Sensitive field '{field}' found in stats!"
        logger.info(f"✅ Sensitive field '{field}' not present")

    # Verify only aggregated data is included
    expected_fields = [
        "total_sessions",
        "completed_sessions",
        "total_trials",
        "avg_trials_per_session",
    ]
    for field in expected_fields:
        if field in stats:
            logger.info(f"✅ Aggregated field '{field}' present: {stats[field]}")
        else:
            logger.warning(f"⚠️  Expected field '{field}' not found")

    # At least some basic aggregated fields should be present or empty if no sessions exist
    if stats:  # Only check if there are stats
        has_session_statistics = (
            "total_sessions" in stats or "completed_sessions" in stats
        )
        assert has_session_statistics, "No basic session statistics found"
        logger.info("✅ Basic session statistics found when data exists")
    else:
        logger.info("✅ No stats returned when no sessions exist (expected behavior)")


async def main():
    """Run all tests."""
    print("🚀 Starting analytics integration tests...")
    logger.info("🚀 Starting analytics integration tests...\n")

    # Test local incentive data
    await test_local_incentive_data()

    # Test privacy mode
    await test_privacy_mode()

    logger.info("\n✨ Analytics integration tests completed!")


if __name__ == "__main__":
    asyncio.run(main())
