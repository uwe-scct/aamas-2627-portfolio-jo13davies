"""Minimal unit tests for Workflow Utilities"""

import pytest
from unittest.mock import Mock, patch, mock_open
from pathlib import Path
from src.wf_utils import (
    load_config,
    read_docs,
    get_format,
    save_png
)


# Test data
TEST_CONFIG = {
    "chat_format": {
        "test_format": {
            "icon": "🔍",
            "title": "Test Title",
            "color": "blue",
            "style": "bold"
        }
    }
}

TEST_DOCS_DATA = [
    ("doc1.md", "Content of document 1"),
    ("doc2.md", "Content of document 2")
]


class TestLoadConfig:
    """Test load_config function"""
    
    def test_load_config_returns_dict(self):
        """Test that load_config returns a dictionary"""
        with patch('builtins.open', mock_open(read_data='api:\n  api_key: "test"')):
            with patch('pathlib.Path.exists', return_value=True):
                config = load_config("test_config.yaml")
                
                assert isinstance(config, dict)


class TestReadDocs:
    """Test read_docs function"""
    
    def test_read_docs_returns_list_of_tuples(self):
        """Test that read_docs returns list of (filename, content) tuples"""
        with patch('os.listdir', return_value=['doc1.md', 'doc2.md', 'other.txt']):
            with patch('builtins.open', mock_open(read_data='test content')):
                docs = read_docs('/test/path')
                
                assert isinstance(docs, list)
                assert len(docs) == 2
                assert all(isinstance(doc, tuple) and len(doc) == 2 for doc in docs)


class TestGetFormat:
    """Test get_format function"""
    
    def test_get_format_returns_format_dict(self):
        """Test that get_format returns the correct format dictionary"""
        result = get_format(TEST_CONFIG, "test_format")
        
        assert isinstance(result, dict)
        assert result["icon"] == "🔍"
        assert result["title"] == "Test Title"
        assert result["color"] == "blue"


class TestSavePng:
    """Test save_png function"""
    
    def test_save_png_creates_output_file(self):
        """Test that save_png creates output file"""
        mock_workflow = Mock()
        mock_graph = Mock()
        mock_graph.draw_mermaid_png.return_value = b'PNG data'
        mock_workflow.get_graph.return_value = mock_graph
        
        with patch('builtins.open', mock_open()) as mock_file:
            with patch('pathlib.Path.mkdir'):
                save_png(mock_workflow, "test.png", "outputs")
                
                mock_workflow.get_graph.assert_called_once()
                mock_graph.draw_mermaid_png.assert_called_once()