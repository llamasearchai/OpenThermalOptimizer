"""Tests for configuration management."""

import pytest
from openthermaloptimizer.config import Config


class TestConfig:
    """Test configuration management."""

    def test_config_initialization(self):
        """Test basic config initialization."""
        config = Config()

        assert config.environment == "development"
        assert config.debug is False
        assert config.database.url is not None
        assert config.redis.url is not None
        assert config.api.host == "0.0.0.0"
        assert config.api.port == 8000

    def test_config_directories_created(self, tmp_path):
        """Test that required directories are created."""
        config = Config()

        # Test that data directory exists
        assert config.data_dir.exists()
        assert config.output_dir.exists()
        assert config.log_dir.exists()

    def test_openai_config(self):
        """Test OpenAI configuration."""
        config = Config()

        assert config.openai.api_key is None  # Should be None by default
        assert config.openai.model == "gpt-4"
        assert config.openai.temperature == 0.1
        assert config.openai.max_tokens == 2000
