from __future__ import annotations

from abc import abstractmethod

from .BasicProcessing import BasicProcessing, DataType, ProcessingInput, ProcessingOutput


class ImageProcessing(BasicProcessing):
    supported_types = (DataType.IMAGE,)

    @abstractmethod
    def extract_visual_features(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Extract OCR text, layout, objects, or image descriptors.
        """
