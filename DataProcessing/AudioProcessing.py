from __future__ import annotations

from abc import abstractmethod

from .BasicProcessing import BasicProcessing, DataType, ProcessingInput, ProcessingOutput


class AudioProcessing(BasicProcessing):
    supported_types = (DataType.AUDIO,)

    @abstractmethod
    def transcribe_audio(
        self,
        output: ProcessingOutput,
        processing_input: ProcessingInput,
    ) -> ProcessingOutput:
        """
        Convert speech or acoustic signals into text and useful annotations.
        """
