"""Shared pytest fixtures and configuration"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
from pathlib import Path
import os

# Mock ChatGoogleGenerativeAI BEFORE bridge_condition_wf_main imports it
mock_chat_model = MagicMock()
sys.modules['langchain_google_genai'] = MagicMock()
sys.modules['langchain_google_genai'].ChatGoogleGenerativeAI = mock_chat_model

# Add src directory to path for imports
project_root = Path(__file__).parent.parent
src_path = project_root / "src"  # Adjust based on your structure
sys.path.insert(0, str(src_path))
sys.path.insert(0, str(project_root))


@pytest.fixture(scope="session", autouse=True)
def mock_google_api_key():
    """Mock API key only during test session"""
    with patch.dict(os.environ, {'GOOGLE_API_KEY': 'test_dummy_key_for_pytest'}):
        yield


@pytest.fixture(autouse=True)
def mock_console_output():
    """Mock console output to prevent printing during tests"""
    with patch('wf_utils.console.print'):
        with patch('wf_utils.console.rule'):
            yield


@pytest.fixture(autouse=True)
def mock_env_and_config():
    """Mock environment variables and config loading"""
    with patch.dict('os.environ', {'GOOGLE_API_KEY': 'test_key'}):
        with patch('oracle_wf_main.load_config') as mock_load:
            mock_load.return_value = {
                "api": {
                    "api_key": "test_key",
                    "model": "test_model"
                },
                "chat_format": {
                    "user_question": {"icon": "📝", "title": "User Question", "color": "cyan", "style": "cyan"},
                    "llm_response": {"icon": "🤖", "title": "LLM Response", "color": "green", "style": "green"},
                    "oracle_feedback": {"icon": "🔄", "title": "Feedback", "color": "yellow", "style": "yellow"},
                    "evaluation_correct": {"icon": "✅", "title": "Evaluation", "color": "green", "style": "green"},
                    "evaluation_incorrect": {"icon": "❌", "title": "Evaluation", "color": "red", "style": "red"},
                    "workflow_complete": {"title": "Complete", "color": "green", "style": "bold"}
                },
                "workflow": {
                    "routes": {"accepted": "Accepted", "rejected": "Rejected + Feedback"},
                    "evaluation": {"criteria": "test criteria"},
                    "screening": {"requirements": "test requirements"}
                },
                "paths": {"docs_folder": "test/docs"}
            }
            yield


@pytest.fixture
def mock_config():
    """Mock configuration for testing"""
    return {
        "api": {
            "api_key": "test_key",
            "model": "test_model"
        },
        "chat_format": {
            "user_question": {"icon": "📝", "title": "User Question", "color": "cyan", "style": "cyan"},
            "llm_response": {"icon": "🤖", "title": "LLM Response", "color": "green", "style": "green"},
            "workflow_complete": {"title": "Complete", "color": "green", "style": "bold"}
        },
        "workflow": {
            "routes": {"accepted": "Accepted", "rejected": "Rejected + Feedback"},
            "evaluation": {"criteria": "test criteria"}
        }
    }