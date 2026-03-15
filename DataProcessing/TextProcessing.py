from __future__ import annotations

from pathlib import Path

from .BasicProcessing import BasicProcessing, DataType, ProcessingInput, ProcessingOutput


class TextProcessing(BasicProcessing):
    """
    Concrete text processor for plain text inputs and text files.

    This implementation is intentionally lightweight and provides a reusable
    baseline for richer structured-text or document-aware processors.
    """

    supported_types = (DataType.TEXT,)

    def load(
        self,
        processing_input: ProcessingInput,
        output: ProcessingOutput,
    ) -> ProcessingOutput:
        if processing_input.content is not None:
            output.raw_content = processing_input.content
            return output

        if processing_input.file_path:
            path = Path(processing_input.file_path)
            output.raw_content = path.read_text(encoding="utf-8")
            return output

        if processing_input.source_uri:
            output.raw_content = processing_input.source_uri
            output.warnings.append(
                "source_uri was provided without fetching remote content; using the URI string as the raw content reference."
            )
            return output

        raise ValueError(
            "TextProcessing.load could not resolve a usable source from content, file_path, or source_uri."
        )

    def extract(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        if isinstance(output.raw_content, bytes):
            output.extracted_content = output.raw_content.decode("utf-8", errors="replace")
        else:
            output.extracted_content = str(output.raw_content)
        return output

    def normalize(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        text = output.extracted_content
        if text is None:
            raise ValueError("TextProcessing.normalize requires extracted_content to be populated.")

        normalized = str(text).replace("\r\n", "\n").replace("\r", "\n")

        if processing_input.config.normalize_output:
            normalized = "\n".join(line.strip() for line in normalized.splitlines())
            normalized = "\n".join(line for line in normalized.splitlines() if line)

        output.normalized_content = normalized
        output.text_for_tokenization = normalized
        return output

    def prepare_output(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        if not output.text_for_tokenization:
            output.errors.append("No normalized text is available for tokenization.")

        output.artifacts["rag_payload"] = {
            "document_id": output.document_id,
            "source_uri": output.source_uri,
            "content_hash": output.content_hash,
            "data_type": output.data_type.value,
            "language": output.language,
            "text": output.text_for_tokenization,
            "metadata": output.metadata,
            "keywords": output.keywords,
            "entities": output.entities,
            "sensitivity": output.sensitivity.value,
        }
        return output
