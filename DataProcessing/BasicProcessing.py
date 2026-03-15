from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    from transformers import pipeline
except ImportError:  # pragma: no cover - optional dependency
    pipeline = None


class DataType(str, Enum):
    """Supported primary modalities for the processing pipeline."""

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class SensitivityLevel(str, Enum):
    """High-level classification of content sensitivity."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


@dataclass(slots=True)
class ProcessingConfig:
    """
    Runtime configuration for a processing job.

    The config controls optional pipeline stages such as metadata extraction,
    document structure analysis, enrichment, and quality checks for downstream
    LLM or RAG workflows.
    """

    source_name: str | None = None
    mime_type: str | None = None
    language_hint: str | None = None
    detect_language: bool = True
    detect_pii: bool = True
    redact_sensitive_data: bool = False
    normalize_output: bool = True
    preserve_structure: bool = True
    extract_metadata: bool = True
    analyze_structure: bool = True
    enrich_content: bool = False
    assess_quality: bool = True
    translate_to_english: bool = False
    language_detection_model: str | None = None
    language_detection_task: str = "text-classification"
    sensitive_content_model: str | None = None
    sensitive_content_task: str = "token-classification"
    sensitive_score_threshold: float = 0.5
    translation_task: str = "translation"
    translation_target_language: str = "en"
    translation_model_map: dict[str, str] = field(default_factory=dict)
    custom_options: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProcessingInput:
    """
    Input envelope for a processing job.

    A caller may provide in-memory content, a local file path, a remote source
    URI, or any combination that helps the processor resolve the source.
    """

    data_type: DataType
    content: Any = None
    file_path: str | None = None
    source_uri: str | None = None
    config: ProcessingConfig = field(default_factory=ProcessingConfig)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProcessingOutput:
    """
    Canonical output from a processing job.

    The structure is designed to support multimodal understanding, downstream
    tokenization, observability, and RAG-ready payload creation.
    """

    raw_content: Any
    data_type: DataType
    document_id: str | None = None
    source_uri: str | None = None
    content_hash: str | None = None
    extracted_content: Any = None
    normalized_content: Any = None
    text_for_tokenization: str | None = None
    translated_text: str | None = None
    language: str | None = None
    secondary_languages: list[str] = field(default_factory=list)
    pii_entities: list[dict[str, Any]] = field(default_factory=list)
    sensitivity: SensitivityLevel = SensitivityLevel.PUBLIC
    sections: list[dict[str, Any]] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    quality_score: float | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    lineage: dict[str, Any] = field(default_factory=dict)


class BasicProcessing(ABC):
    """
    Base class for enterprise-style multimodal processing.

    Subclasses implement the core source-specific stages while inheriting a
    consistent orchestration flow for metadata extraction, structure analysis,
    language detection, enrichment, and quality assessment.
    """

    supported_types: tuple[DataType, ...] = tuple(DataType)
    _pipeline_cache: dict[tuple[str, str], Any] = {}

    def process(self, processing_input: ProcessingInput) -> ProcessingOutput:
        """
        Execute the end-to-end pipeline for a single input item.

        Stages are intentionally ordered to produce progressively richer output
        for LLM, search, and RAG systems.
        """

        self.validate_input(processing_input)

        output = self.initialize_output(processing_input)
        output = self.load(processing_input, output)

        if processing_input.config.extract_metadata:
            output = self.extract_metadata(output, processing_input)

        output = self.extract(output, processing_input)

        if processing_input.config.analyze_structure:
            output = self.analyze_structure(output, processing_input)

        output = self.normalize(output, processing_input)

        if processing_input.config.detect_language:
            output = self.detect_language(output, processing_input)

        if processing_input.config.translate_to_english:
            output = self.translate_to_english(output, processing_input)

        if processing_input.config.detect_pii:
            output = self.detect_sensitive_content(output, processing_input)

        if processing_input.config.enrich_content:
            output = self.enrich(output, processing_input)

        if processing_input.config.assess_quality:
            output = self.assess_quality(output, processing_input)

        output = self.prepare_output(output, processing_input)
        return output

    def validate_input(self, processing_input: ProcessingInput) -> None:
        """Validate the input envelope before any processing occurs."""

        if not isinstance(processing_input, ProcessingInput):
            raise TypeError(
                "processing_input must be an instance of ProcessingInput."
            )

        if processing_input.data_type not in self.supported_types:
            supported = ", ".join(data_type.value for data_type in self.supported_types)
            raise ValueError(
                f"Unsupported data type '{processing_input.data_type}'. "
                f"{self.__class__.__name__} supports: {supported}."
            )

        if (
            processing_input.content is None
            and not processing_input.file_path
            and not processing_input.source_uri
        ):
            raise ValueError(
                "ProcessingInput requires at least one source: content, file_path, or source_uri."
            )

        if processing_input.file_path:
            path = Path(processing_input.file_path)
            if not path.exists():
                raise FileNotFoundError(
                    f"ProcessingInput.file_path does not exist: '{processing_input.file_path}'."
                )
            if path.is_dir():
                raise ValueError(
                    f"ProcessingInput.file_path must point to a file, not a directory: '{processing_input.file_path}'."
                )

        if processing_input.source_uri:
            parsed = urlparse(processing_input.source_uri)
            if not parsed.scheme or not parsed.netloc:
                raise ValueError(
                    "ProcessingInput.source_uri must be a valid absolute URI, for example "
                    "'https://example.com/document.pdf'."
                )

    def initialize_output(self, processing_input: ProcessingInput) -> ProcessingOutput:
        """
        Create the initial output object used by all later stages.

        Subclasses usually do not need to override this.
        """

        source_uri = processing_input.source_uri or processing_input.file_path
        raw_content = processing_input.content
        document_id = self._build_document_id(processing_input)

        output = ProcessingOutput(
            raw_content=raw_content,
            data_type=processing_input.data_type,
            document_id=document_id,
            source_uri=source_uri,
            metadata=dict(processing_input.metadata),
            lineage={
                "processor": self.__class__.__name__,
                "data_type": processing_input.data_type.value,
                "source_name": processing_input.config.source_name,
                "source_uri": source_uri,
            },
        )
        output.content_hash = self._compute_content_hash(processing_input)
        return output

    def create_output(self, processing_input: ProcessingInput) -> ProcessingOutput:
        """
        Backward-compatible alias for earlier code that called create_output().
        """

        return self.initialize_output(processing_input)

    @abstractmethod
    def load(
        self,
        processing_input: ProcessingInput,
        output: ProcessingOutput,
    ) -> ProcessingOutput:
        """
        Load or resolve the source into the working representation.

        This stage can read from local files, use in-memory content directly, or
        transform raw bytes into a form suitable for extraction.
        """

    @abstractmethod
    def extract(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Extract the primary content from the loaded source.

        Examples include OCR, ASR transcription, frame-to-text extraction, or
        structured text retrieval from a file.
        """

    @abstractmethod
    def normalize(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Normalize extracted data into a stable downstream representation.
        """

    @abstractmethod
    def prepare_output(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Finalize the output for tokenization, indexing, search, or RAG ingestion.
        """

    def extract_metadata(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Optionally collect metadata such as file name, suffix, MIME type, or source.
        """

        if processing_input.config.source_name:
            output.metadata.setdefault("source_name", processing_input.config.source_name)

        if processing_input.config.mime_type:
            output.metadata.setdefault("mime_type", processing_input.config.mime_type)

        if processing_input.file_path:
            path = Path(processing_input.file_path)
            output.metadata.setdefault("file_name", path.name)
            output.metadata.setdefault("file_extension", path.suffix.lower())

        if processing_input.source_uri:
            output.metadata.setdefault("source_uri", processing_input.source_uri)

        return output

    def analyze_structure(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Optionally analyze document structure such as sections or tables.

        This is not abstract because many processors can remain useful without a
        dedicated structure pass. Override it when your modality can infer
        sections, layouts, pages, scenes, or tables.
        """

        return output

    def detect_language(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Optionally detect the dominant language.

        The default implementation uses a Hugging Face text-classification
        pipeline when configured, and otherwise falls back to the language hint.
        """

        text = self._get_language_detection_text(output)
        model_name = processing_input.config.language_detection_model

        if model_name and text:
            try:
                detector = self._get_pipeline(
                    task=processing_input.config.language_detection_task,
                    model=model_name,
                )
                result = detector(text, truncation=True)
                if isinstance(result, list) and result:
                    top_result = result[0]
                    if isinstance(top_result, list) and top_result:
                        top_result = top_result[0]

                    if isinstance(top_result, dict):
                        label = top_result.get("label")
                        score = top_result.get("score")
                        if isinstance(label, str):
                            output.language = label
                            output.metadata["language_detection"] = {
                                "model": model_name,
                                "label": label,
                                "score": score,
                            }
                            return output
            except Exception as exc:  # pragma: no cover - runtime dependency path
                output.warnings.append(
                    f"Language detection failed using Hugging Face pipeline '{model_name}': {exc}"
                )

        if processing_input.config.language_hint and not output.language:
            output.language = processing_input.config.language_hint
        return output

    def detect_sensitive_content(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Optionally classify sensitive content and detect PII.

        The default implementation can use a Hugging Face token-classification
        pipeline when configured. If no model is configured, the stage remains a
        conservative no-op.
        """

        text = self._get_sensitive_detection_text(output)
        model_name = processing_input.config.sensitive_content_model

        if not model_name or not text:
            return output

        try:
            detector = self._get_pipeline(
                task=processing_input.config.sensitive_content_task,
                model=model_name,
            )
            result = detector(text, aggregation_strategy="simple")
            entities = self._normalize_sensitive_entities(
                result,
                threshold=processing_input.config.sensitive_score_threshold,
            )

            if entities:
                output.pii_entities.extend(entities)
                output.sensitivity = SensitivityLevel.RESTRICTED
                output.metadata["sensitive_content_detection"] = {
                    "model": model_name,
                    "entity_count": len(entities),
                }

                if processing_input.config.redact_sensitive_data:
                    output.text_for_tokenization = self._redact_text(
                        output.text_for_tokenization or text,
                        entities,
                    )
                    output.normalized_content = output.text_for_tokenization
        except Exception as exc:  # pragma: no cover - runtime dependency path
            output.warnings.append(
                f"Sensitive content detection failed using Hugging Face pipeline '{model_name}': {exc}"
            )

        return output

    def translate_to_english(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Translate non-English text into English using a Hugging Face pipeline.

        If the text is already English, or if the language cannot be resolved to
        a supported translation model, the original text is preserved.
        """

        text = self._get_translation_text(output)
        if not text:
            return output

        detected_language = self._normalize_language_code(output.language)
        target_language = processing_input.config.translation_target_language.lower()

        if not detected_language:
            output.warnings.append(
                "Translation skipped because no detected language was available."
            )
            return output

        if detected_language == target_language:
            output.translated_text = text
            return output

        model_name = self._resolve_translation_model(
            source_language=detected_language,
            processing_input=processing_input,
        )
        if not model_name:
            output.warnings.append(
                f"Translation skipped because no Hugging Face model mapping was found for '{detected_language}' to '{target_language}'."
            )
            return output

        try:
            translator = self._get_pipeline(
                task=processing_input.config.translation_task,
                model=model_name,
            )
            result = translator(text)
            translated_text = self._extract_translated_text(result)
            if translated_text:
                output.translated_text = translated_text
                output.text_for_tokenization = translated_text
                output.normalized_content = translated_text
                output.metadata["translation"] = {
                    "model": model_name,
                    "source_language": detected_language,
                    "target_language": target_language,
                }
            else:
                output.warnings.append(
                    f"Translation pipeline '{model_name}' returned no translated text."
                )
        except Exception as exc:  # pragma: no cover - runtime dependency path
            output.warnings.append(
                f"Translation failed using Hugging Face pipeline '{model_name}': {exc}"
            )

        return output

    def enrich(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Optionally enrich content with entities, keywords, or semantic annotations.

        This is not abstract because enrichment is business-specific. Some
        processors may never need it, while others may override it for entity
        linking, taxonomy mapping, or retrieval annotations.
        """

        return output

    def assess_quality(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Optionally assign a lightweight quality score to the processed content.
        """

        text = output.text_for_tokenization
        if isinstance(text, str):
            stripped = text.strip()
            if stripped:
                output.quality_score = min(1.0, max(0.1, len(stripped) / 1000))
            else:
                output.quality_score = 0.0
                output.warnings.append("Processed text is empty after normalization.")
        return output

    def _build_document_id(self, processing_input: ProcessingInput) -> str | None:
        source = processing_input.source_uri or processing_input.file_path
        if source:
            return sha256(source.encode("utf-8")).hexdigest()[:16]
        if processing_input.content is not None:
            return sha256(repr(processing_input.content).encode("utf-8")).hexdigest()[:16]
        return None

    def _compute_content_hash(self, processing_input: ProcessingInput) -> str | None:
        if processing_input.content is not None:
            return sha256(repr(processing_input.content).encode("utf-8")).hexdigest()

        if processing_input.file_path:
            path = Path(processing_input.file_path)
            return sha256(path.read_bytes()).hexdigest()

        if processing_input.source_uri:
            return sha256(processing_input.source_uri.encode("utf-8")).hexdigest()

        return None

    def _get_pipeline(self, task: str, model: str) -> Any:
        if pipeline is None:
            raise ImportError(
                "transformers is not installed. Install it to enable Hugging Face pipeline-based detection."
            )

        cache_key = (task, model)
        if cache_key not in self._pipeline_cache:
            self._pipeline_cache[cache_key] = pipeline(task=task, model=model)
        return self._pipeline_cache[cache_key]

    def _get_language_detection_text(self, output: ProcessingOutput) -> str | None:
        text = output.text_for_tokenization or output.normalized_content or output.extracted_content
        if isinstance(text, str):
            stripped = text.strip()
            return stripped or None
        return None

    def _get_sensitive_detection_text(self, output: ProcessingOutput) -> str | None:
        text = output.text_for_tokenization or output.normalized_content or output.extracted_content
        if isinstance(text, str):
            stripped = text.strip()
            return stripped or None
        return None

    def _get_translation_text(self, output: ProcessingOutput) -> str | None:
        text = output.text_for_tokenization or output.normalized_content or output.extracted_content
        if isinstance(text, str):
            stripped = text.strip()
            return stripped or None
        return None

    def _normalize_sensitive_entities(
        self,
        result: Any,
        *,
        threshold: float,
    ) -> list[dict[str, Any]]:
        entities: list[dict[str, Any]] = []
        if not isinstance(result, list):
            return entities

        for item in result:
            if not isinstance(item, dict):
                continue
            score = item.get("score")
            if isinstance(score, (int, float)) and score < threshold:
                continue

            entity = {
                "label": item.get("entity_group") or item.get("entity"),
                "text": item.get("word"),
                "score": score,
                "start": item.get("start"),
                "end": item.get("end"),
            }
            entities.append(entity)

        return entities

    def _redact_text(self, text: str, entities: list[dict[str, Any]]) -> str:
        redacted_text = text
        ordered_entities = sorted(
            (
                entity
                for entity in entities
                if isinstance(entity.get("start"), int) and isinstance(entity.get("end"), int)
            ),
            key=lambda item: item["start"],
            reverse=True,
        )

        for entity in ordered_entities:
            start = entity["start"]
            end = entity["end"]
            label = entity.get("label") or "SENSITIVE"
            redacted_text = (
                redacted_text[:start]
                + f"[REDACTED_{str(label).upper()}]"
                + redacted_text[end:]
            )

        return redacted_text

    def _normalize_language_code(self, language_label: str | None) -> str | None:
        if not language_label:
            return None

        normalized = language_label.strip().lower()
        language_map = {
            "english": "en",
            "en": "en",
            "eng": "en",
            "french": "fr",
            "fr": "fr",
            "fra": "fr",
            "spanish": "es",
            "es": "es",
            "spa": "es",
            "german": "de",
            "de": "de",
            "deu": "de",
            "italian": "it",
            "it": "it",
            "ita": "it",
            "portuguese": "pt",
            "pt": "pt",
            "por": "pt",
            "dutch": "nl",
            "nl": "nl",
            "russian": "ru",
            "ru": "ru",
            "japanese": "ja",
            "ja": "ja",
            "jpn": "ja",
            "korean": "ko",
            "ko": "ko",
            "kor": "ko",
            "chinese": "zh",
            "zh": "zh",
            "zho": "zh",
            "arabic": "ar",
            "ar": "ar",
            "hindi": "hi",
            "hi": "hi",
            "turkish": "tr",
            "tr": "tr",
            "polish": "pl",
            "pl": "pl",
            "ukrainian": "uk",
            "uk": "uk",
        }
        return language_map.get(normalized, normalized if len(normalized) == 2 else None)

    def _resolve_translation_model(
        self,
        source_language: str,
        processing_input: ProcessingInput,
    ) -> str | None:
        configured_models = processing_input.config.translation_model_map
        if source_language in configured_models:
            return configured_models[source_language]

        default_models = {
            "fr": "Helsinki-NLP/opus-mt-fr-en",
            "es": "Helsinki-NLP/opus-mt-es-en",
            "de": "Helsinki-NLP/opus-mt-de-en",
            "it": "Helsinki-NLP/opus-mt-it-en",
            "pt": "Helsinki-NLP/opus-mt-pt-en",
            "nl": "Helsinki-NLP/opus-mt-nl-en",
            "ru": "Helsinki-NLP/opus-mt-ru-en",
            "ja": "Helsinki-NLP/opus-mt-ja-en",
            "ko": "Helsinki-NLP/opus-mt-ko-en",
            "zh": "Helsinki-NLP/opus-mt-zh-en",
            "ar": "Helsinki-NLP/opus-mt-ar-en",
            "hi": "Helsinki-NLP/opus-mt-hi-en",
            "tr": "Helsinki-NLP/opus-mt-tr-en",
            "pl": "Helsinki-NLP/opus-mt-pl-en",
            "uk": "Helsinki-NLP/opus-mt-uk-en",
        }
        return default_models.get(source_language)

    def _extract_translated_text(self, result: Any) -> str | None:
        if not isinstance(result, list) or not result:
            return None

        first_item = result[0]
        if isinstance(first_item, dict):
            translated_text = first_item.get("translation_text")
            if isinstance(translated_text, str):
                return translated_text.strip() or None

        return None
