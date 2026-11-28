class EvidenceAIError(Exception):
    """Base class for expected application errors."""


class UploadValidationError(EvidenceAIError):
    pass


class DocumentNotFoundError(EvidenceAIError):
    pass


class ConversationNotFoundError(EvidenceAIError):
    pass


class DocumentProcessingError(EvidenceAIError):
    pass


class ComponentUnavailableError(EvidenceAIError):
    pass


class StorageError(EvidenceAIError):
    pass

