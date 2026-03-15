from __future__ import annotations

from abc import abstractmethod

from .BasicProcessing import BasicProcessing, DataType, ProcessingInput, ProcessingOutput


class VideoProcessing(BasicProcessing):
    supported_types = (DataType.VIDEO,)

    @abstractmethod
    def extract_frames_and_timeline(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Extract frames, scenes, timestamps, and multimodal context from video.
        """
