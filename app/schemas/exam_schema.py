
from pydantic import BaseModel, Field
from typing import Literal


class ExamAnalysisResult(BaseModel):
    """
    Structured result of AI exam answer analysis.
    """

    result: Literal[
        "Correct",
        "Partially Correct",
        "Incorrect"
    ]

    answer_score: int = Field(
        ge=0,
        le=100,
        description="Student answer score out of 100"
    )

    evaluation_confidence: float = Field(
        ge=0,
        le=100,
        description="AI confidence score from 0 to 100"
    )

    correct_points: list[str]

    mistakes: list[str]

    correct_answer: str

    explanation: str

    suggested_improvement: str