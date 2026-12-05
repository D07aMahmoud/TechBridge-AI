
from unittest.mock import patch

import pytest

from app.services.code_review_service import (
    code_review_service
)


def test_code_review_success():

    with patch(
        "app.services.code_review_service.gemini_service.generate_response"
    ) as mock_gemini:

        mock_gemini.return_value = (
            "Language: Python\n"
            "Code quality: Good\n"
            "No major issues found."
        )

        result = code_review_service.review_code(
            code="print('Hello World')",
            language="Python"
        )

        assert isinstance(result, str)
        assert "Python" in result


def test_empty_code():

    with pytest.raises(ValueError):

        code_review_service.review_code(
            code=""
        )


def test_empty_gemini_response():

    with patch(
        "app.services.code_review_service.gemini_service.generate_response"
    ) as mock_gemini:

        mock_gemini.return_value = ""

        with pytest.raises(ValueError):

            code_review_service.review_code(
                code="print('Hello')"
            )


def test_automatic_language_detection():

    with patch(
        "app.services.code_review_service.gemini_service.generate_response"
    ) as mock_gemini:

        mock_gemini.return_value = (
            "Detected language: JavaScript"
        )

        result = code_review_service.review_code(
            code="console.log('Hello')"
        )

        assert "JavaScript" in result