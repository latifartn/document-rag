"""Application errors suitable for conversion to MCP tool errors."""


class DocumentError(Exception):
    """Base class for expected document processing failures."""


class ValidationError(DocumentError):
    pass


class ExtractionError(DocumentError):
    pass


class StorageError(DocumentError):
    pass


class RetrievalError(DocumentError):
    pass
