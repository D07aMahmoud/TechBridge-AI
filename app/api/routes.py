from fastapi import APIRouter

from app.api.schemas import (
    ChatbotAskRequest,
    CodeReviewRequest,
    ExamAnalysisRequest,
    IngestDocumentRequest,
    RecommendationRequest,
)
from app.core.config import get_safe_config_summary
from app.rag.rag_pipeline import rag_pipeline
from app.schemas.performance_schema import PerformanceAnalysisInput
from app.services.chatbot_service import chatbot_service
from app.services.code_review_service import code_review_service
from app.services.exam_analysis_service import exam_analysis_service
from app.services.performance_analysis_service import performance_analysis_service
from app.services.recommendation_service import recommendation_service

health_router = APIRouter(tags=["health"])
ai_router = APIRouter(prefix="/api/v1", tags=["ai"])


@health_router.get("/health")
def health_check() -> dict:
    """Return service health and redacted configuration summary."""
    return {
        "status": "ok",
        "service": "techbridge-ai",
        "config": get_safe_config_summary(),
    }


@ai_router.post("/rag/ingest")
def ingest_document(payload: IngestDocumentRequest) -> dict:
    return rag_pipeline.ingest_document(
        file_path=payload.file_path,
        course_id=payload.course_id,
        document_id=payload.document_id,
        instructor_id=payload.instructor_id,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
        chunk_strategy=payload.chunk_strategy,
        replace_existing=payload.replace_existing,
    )


@ai_router.post("/chatbot/ask")
def ask_chatbot(payload: ChatbotAskRequest) -> dict:
    return chatbot_service.ask_question(
        question=payload.question,
        course_id=payload.course_id,
    )


@ai_router.post("/exam/analyze")
def analyze_exam_answer(payload: ExamAnalysisRequest) -> dict:
    return exam_analysis_service.analyze_answer(
        question=payload.question,
        student_answer=payload.student_answer,
        reference_answer=payload.reference_answer,
        course_id=payload.course_id,
        rubric=payload.rubric,
        max_score=payload.max_score,
        normalize_rubric=payload.normalize_rubric,
    )


@ai_router.post("/code-review/analyze")
def review_student_code(payload: CodeReviewRequest) -> dict:
    return code_review_service.review_code_structured(
        code=payload.code,
        language=payload.language,
        question=payload.question,
        fallback_on_ai_error=payload.fallback_on_ai_error,
    )


@ai_router.post("/performance/analyze")
def analyze_student_performance(payload: PerformanceAnalysisInput) -> dict:
    return performance_analysis_service.analyze_performance(
        payload.model_dump()
    )


@ai_router.post("/recommendations/generate")
def generate_learning_recommendations(payload: RecommendationRequest) -> dict:
    return recommendation_service.generate_recommendations_structured(
        payload.exam_analysis
    )
