from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import ai_router, health_router
from app.core.exceptions import (
    AIProviderAuthError,
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.core.logging import redact_secrets


def create_app() -> FastAPI:
    """Create and configure the TechBridge AI FastAPI application."""
    application = FastAPI(
        title="TechBridge AI",
        version="0.1.0",
        description="Modular AI service layer for RAG, ASAG, Code Review, Performance Analytics, and Recommendations.",
    )

    @application.exception_handler(ConfigurationError)
    async def handle_configuration_error(_: Request, exc: ConfigurationError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": redact_secrets(str(exc)), "error_type": "ConfigurationError"},
        )

    @application.exception_handler(AIProviderAuthError)
    async def handle_provider_auth_error(_: Request, exc: AIProviderAuthError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"detail": redact_secrets(str(exc)), "error_type": "AIProviderAuthError"},
        )

    @application.exception_handler(AIProviderError)
    async def handle_provider_error(_: Request, exc: AIProviderError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"detail": redact_secrets(str(exc)), "error_type": "AIProviderError"},
        )

    @application.exception_handler(AIResponseError)
    async def handle_response_error(_: Request, exc: AIResponseError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"detail": redact_secrets(str(exc)), "error_type": "AIResponseError"},
        )

    @application.exception_handler(FileNotFoundError)
    async def handle_not_found(_: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"detail": redact_secrets(str(exc)), "error_type": "FileNotFoundError"},
        )

    @application.exception_handler(ValueError)
    async def handle_value_error(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"detail": redact_secrets(str(exc)), "error_type": "ValueError"},
        )

    application.include_router(health_router)
    application.include_router(ai_router)
    return application


app = create_app()
