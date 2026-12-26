# src/core/exceptions.py
class AppError(Exception):
    """Базова помилка застосунку."""


class AnalysisError(AppError):
    """LLM недоступна чи відповіла нерозбірливо: документ не зберігаємо."""


class OCRUnavailableError(AppError):
    """OCR не вдалося виконати (ліміт Groq, мережа). Це не означає, що документ порожній."""


class LLMUnavailableError(AppError):
    """Усі моделі Groq тимчасово недоступні (ліміт чи збій)."""