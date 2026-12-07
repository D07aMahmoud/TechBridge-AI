
import pytest

from app.services.gemini_service import gemini_service


@pytest.mark.live
def test_gemini_live_response():

    response = gemini_service.generate_response(
        "Explain SQL in two simple sentences."
    )

    print("\nGemini Response:")
    print(response)

    assert isinstance(response, str)
    assert len(response.strip()) > 0