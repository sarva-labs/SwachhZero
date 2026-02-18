"""Biodiversity acoustic monitoring data ingestion pipeline.

Scans directories for AudioMoth and field-recorder audio files
(WAV / FLAC), extracts metadata from filenames and file headers,
and optionally computes mel spectrograms for downstream ML species
detection.
"""

from __future__ import annotations

import math
import re
import struct
import wave
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from swachhzero.core.exceptions import DataIngestionError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import (
    DataModality,
    DataRecord,
    DataTier,
    GeoPoint,
)

__all__ = [
    "AcousticIngestor",
    "AudioRecording",
    "SpeciesDetection",
    "SpectrogramConfig",
]

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# AudioMoth default filename pattern: YYYYMMDD_HHMMSS.WAV
_AUDIOMOTH_PATTERN = re.compile(
    r"^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})\.(WAV|wav|FLAC|flac)$"
)

# Hex-timestamp variant produced by some AudioMoth firmware versions
_AUDIOMOTH_HEX_PATTERN = re.compile(
    r"^([0-9A-Fa-f]{8})\.(WAV|wav|FLAC|flac)$"
)

_SUPPORTED_EXTENSIONS = {".wav", ".WAV", ".flac", ".FLAC"}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class AudioRecording(BaseModel):
    """Metadata for a single audio recording file."""

    file_path: str = Field(description="Absolute or relative path to the audio file")
    filename: str = Field(description="Original filename")
    format: str = Field(description="Audio format (wav | flac)")
    sample_rate: int = Field(description="Sample rate in Hz")
    channels: int = Field(default=1, description="Number of audio channels")
    duration_seconds: float = Field(description="Duration of the recording in seconds")
    bit_depth: int | None = Field(default=None, description="Bits per sample")
    file_size_bytes: int = Field(description="File size in bytes")
    recorded_at: datetime | None = Field(
        default=None,
        description="Recording timestamp (parsed from filename or header)",
    )
    location: GeoPoint | None = Field(
        default=None,
        description="GPS location if embedded or supplied via metadata",
    )
    device: str = Field(
        default="unknown",
        description="Recording device type (e.g. AudioMoth, SongMeter)",
    )
    gain_setting: str | None = Field(
        default=None,
        description="Gain / sensitivity setting if available",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata extracted from the file or sidecar",
    )


class SpeciesDetection(BaseModel):
    """A candidate species detection within an audio segment."""

    recording_path: str = Field(description="Path of the source audio recording")
    species: str = Field(description="Detected species common or scientific name")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Model confidence (0–1)",
    )
    start_time: float = Field(description="Detection start offset in seconds")
    end_time: float = Field(description="Detection end offset in seconds")
    frequency_range: tuple[float, float] | None = Field(
        default=None,
        description="Frequency band of the detection (Hz min, Hz max)",
    )


class SpectrogramConfig(BaseModel):
    """Configuration for spectrogram computation."""

    window_size_sec: float = Field(
        default=5.0,
        gt=0,
        description="Analysis window size in seconds",
    )
    overlap: float = Field(
        default=0.5,
        ge=0.0,
        lt=1.0,
        description="Overlap fraction between successive windows",
    )
    n_fft: int = Field(
        default=1024,
        description="FFT size",
    )
    n_mels: int = Field(
        default=128,
        description="Number of Mel bands",
    )
    f_min: float = Field(default=0.0, description="Minimum frequency in Hz")
    f_max: float | None = Field(
        default=None,
        description="Maximum frequency in Hz (defaults to Nyquist)",
    )


# ---------------------------------------------------------------------------
# Ingestor
# ---------------------------------------------------------------------------


class AcousticIngestor:
    """Ingests biodiversity acoustic monitoring data from local directories.

    Scans a directory tree for WAV / FLAC files produced by AudioMoth or
    similar field recorders.  Extracts rich metadata from filenames,
    file headers, and optional sidecar JSON/CSV files.  Can compute
    mel spectrograms suitable for bird/frog/bat species-detection models.

    Example::

        ingestor = AcousticIngestor(default_location=GeoPoint(longitude=73.8, latitude=18.5))
        recordings = await ingestor.scan_recordings(Path("data/audio/site_A"))
        for rec in recordings:
            spectrogram = await ingestor.compute_spectrogram(rec)
        await ingestor.close()
    """

    def __init__(
        self,
        *,
        default_location: GeoPoint | None = None,
        default_device: str = "AudioMoth",
        source_id: UUID | None = None,
    ) -> None:
        """Initialise the acoustic ingestor.

        Args:
            default_location: Default GPS location stamped on recordings
                that do not have embedded location metadata.
            default_device: Default device name when it cannot be inferred.
            source_id: UUID stamped on all produced ``DataRecord`` objects.
        """
        self.source_id = source_id or uuid4()
        self._default_location = default_location
        self._default_device = default_device
        logger.info(
            "acoustic_ingestor_initialized",
            default_device=default_device,
            has_default_location=default_location is not None,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def scan_recordings(
        self,
        directory: Path | str,
        *,
        recursive: bool = True,
    ) -> list[AudioRecording]:
        """Scan a directory for audio files and extract metadata.

        Supports WAV and FLAC files.  AudioMoth filenames that follow the
        ``YYYYMMDD_HHMMSS.WAV`` convention are parsed for timestamps.

        Args:
            directory: Root directory to scan.
            recursive: Whether to recurse into sub-directories.

        Returns:
            List of :class:`AudioRecording` objects.

        Raises:
            DataIngestionError: If the directory does not exist.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise DataIngestionError(
                f"Audio directory does not exist: {directory}",
                details={"directory": str(directory)},
            )

        logger.info(
            "acoustic_scan_start",
            directory=str(directory),
            recursive=recursive,
        )

        pattern = "**/*" if recursive else "*"
        recordings: list[AudioRecording] = []

        for fpath in sorted(directory.glob(pattern)):
            if fpath.suffix not in _SUPPORTED_EXTENSIONS:
                continue
            try:
                rec = self._extract_metadata(fpath)
                recordings.append(rec)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "acoustic_scan_file_error",
                    path=str(fpath),
                    error=str(exc),
                )

        logger.info("acoustic_scan_complete", recordings_found=len(recordings))
        return recordings

    async def compute_spectrogram(
        self,
        recording: AudioRecording,
        config: SpectrogramConfig | None = None,
    ) -> DataRecord:
        """Compute a mel spectrogram for the given recording.

        Reads raw PCM samples from the WAV file, splits into overlapping
        windows, and applies a basic DFT→Mel filterbank pipeline.  The
        resulting spectrogram is stored as a nested list in the
        ``DataRecord.metadata["spectrogram"]`` field.

        .. note::

            For production workloads consider using ``librosa`` or
            ``torchaudio``; this implementation is a pure-Python fallback
            so that the ingestion module has no heavy native dependencies.

        Args:
            recording: An :class:`AudioRecording` returned by
                :meth:`scan_recordings`.
            config: Spectrogram hyper-parameters; uses defaults if ``None``.

        Returns:
            A ``DataRecord`` with the spectrogram payload in ``metadata``.

        Raises:
            DataIngestionError: If the audio file cannot be read.
        """
        cfg = config or SpectrogramConfig()
        fpath = Path(recording.file_path)

        if not fpath.exists():
            raise DataIngestionError(
                f"Audio file not found: {fpath}",
                details={"path": str(fpath)},
            )

        logger.info(
            "spectrogram_compute_start",
            path=str(fpath),
            window_sec=cfg.window_size_sec,
            n_fft=cfg.n_fft,
            n_mels=cfg.n_mels,
        )

        try:
            samples, sample_rate = self._read_wav_samples(fpath)
        except Exception as exc:
            raise DataIngestionError(
                f"Failed to read audio samples: {exc}",
                details={"path": str(fpath)},
            ) from exc

        window_samples = int(cfg.window_size_sec * sample_rate)
        hop = int(window_samples * (1.0 - cfg.overlap))
        f_max = cfg.f_max or (sample_rate / 2.0)

        spectrogram_frames: list[list[float]] = []
        pos = 0
        while pos + window_samples <= len(samples):
            frame = samples[pos: pos + window_samples]
            magnitudes = self._dft_magnitudes(frame, cfg.n_fft)
            mel_energies = self._apply_mel_filterbank(
                magnitudes, sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, f_max,
            )
            spectrogram_frames.append(mel_energies)
            pos += hop

        record = DataRecord(
            source_id=self.source_id,
            modality=DataModality.ACOUSTIC,
            tier=DataTier.BRONZE,
            storage_path=str(fpath),
            size_bytes=recording.file_size_bytes,
            metadata={
                "type": "spectrogram",
                "source_file": str(fpath),
                "sample_rate": sample_rate,
                "window_size_sec": cfg.window_size_sec,
                "overlap": cfg.overlap,
                "n_fft": cfg.n_fft,
                "n_mels": cfg.n_mels,
                "f_min": cfg.f_min,
                "f_max": f_max,
                "num_frames": len(spectrogram_frames),
                "spectrogram": spectrogram_frames,
            },
        )

        logger.info(
            "spectrogram_compute_complete",
            path=str(fpath),
            frames=len(spectrogram_frames),
        )
        return record

    async def ingest(
        self,
        directory: Path | str,
        *,
        recursive: bool = True,
        compute_spectrograms: bool = False,
        spectrogram_config: SpectrogramConfig | None = None,
    ) -> list[DataRecord]:
        """Run the full acoustic ingestion pipeline.

        Scans *directory* for audio files, extracts metadata, and optionally
        computes spectrograms for each recording.

        Args:
            directory: Root directory containing audio files.
            recursive: Recurse into sub-directories.
            compute_spectrograms: If ``True``, also compute spectrograms.
            spectrogram_config: Optional spectrogram configuration.

        Returns:
            List of :class:`DataRecord` objects.
        """
        recordings = await self.scan_recordings(directory, recursive=recursive)
        records: list[DataRecord] = []

        for rec in recordings:
            # Create a metadata-only record for each recording
            record = DataRecord(
                source_id=self.source_id,
                modality=DataModality.ACOUSTIC,
                tier=DataTier.BRONZE,
                storage_path=rec.file_path,
                size_bytes=rec.file_size_bytes,
                metadata={
                    "type": "audio_recording",
                    "filename": rec.filename,
                    "format": rec.format,
                    "sample_rate": rec.sample_rate,
                    "channels": rec.channels,
                    "duration_seconds": rec.duration_seconds,
                    "bit_depth": rec.bit_depth,
                    "recorded_at": rec.recorded_at.isoformat() if rec.recorded_at else None,
                    "device": rec.device,
                    "location": rec.location.model_dump() if rec.location else None,
                },
            )
            records.append(record)

            if compute_spectrograms:
                try:
                    spec_record = await self.compute_spectrogram(rec, spectrogram_config)
                    records.append(spec_record)
                except DataIngestionError:
                    logger.warning(
                        "acoustic_spectrogram_failed",
                        path=rec.file_path,
                        exc_info=True,
                    )

        logger.info(
            "acoustic_ingest_complete",
            recordings=len(recordings),
            records=len(records),
        )
        return records

    # ------------------------------------------------------------------
    # Metadata extraction
    # ------------------------------------------------------------------

    def _extract_metadata(self, fpath: Path) -> AudioRecording:
        """Extract metadata from an audio file's name and header.

        Args:
            fpath: Path to the audio file.

        Returns:
            An :class:`AudioRecording` with populated fields.
        """
        filename = fpath.name
        fmt = fpath.suffix.lstrip(".").lower()

        # Attempt to parse timestamp from AudioMoth naming convention
        recorded_at = self._parse_audiomoth_timestamp(filename)

        # Read WAV header for sample rate / duration
        sample_rate = 0
        channels = 1
        duration = 0.0
        bit_depth: int | None = None

        if fmt == "wav":
            try:
                with wave.open(str(fpath), "rb") as wf:
                    sample_rate = wf.getframerate()
                    channels = wf.getnchannels()
                    n_frames = wf.getnframes()
                    bit_depth = wf.getsampwidth() * 8
                    duration = n_frames / sample_rate if sample_rate else 0.0
            except Exception as exc:  # noqa: BLE001
                logger.debug("wav_header_read_error", path=str(fpath), error=str(exc))
                sample_rate = sample_rate or 48000
        elif fmt == "flac":
            # Basic FLAC header parsing (streaminfo block)
            sample_rate, channels, bit_depth, duration = self._read_flac_info(fpath)

        if sample_rate == 0:
            sample_rate = 48000  # sensible default for AudioMoth

        file_size = fpath.stat().st_size

        return AudioRecording(
            file_path=str(fpath),
            filename=filename,
            format=fmt,
            sample_rate=sample_rate,
            channels=channels,
            duration_seconds=round(duration, 3),
            bit_depth=bit_depth,
            file_size_bytes=file_size,
            recorded_at=recorded_at,
            location=self._default_location,
            device=self._default_device,
        )

    @staticmethod
    def _parse_audiomoth_timestamp(filename: str) -> datetime | None:
        """Parse an AudioMoth filename into a :class:`datetime`.

        Handles two conventions:

        1. ``YYYYMMDD_HHMMSS.WAV`` — human-readable timestamp.
        2. ``<8-hex-digits>.WAV`` — Unix epoch seconds in hexadecimal.

        Returns ``None`` if the filename does not match either pattern.
        """
        m = _AUDIOMOTH_PATTERN.match(filename)
        if m:
            try:
                return datetime(
                    int(m.group(1)), int(m.group(2)), int(m.group(3)),
                    int(m.group(4)), int(m.group(5)), int(m.group(6)),
                )
            except ValueError:
                return None

        m = _AUDIOMOTH_HEX_PATTERN.match(filename)
        if m:
            try:
                epoch = int(m.group(1), 16)
                return datetime.utcfromtimestamp(epoch)
            except (ValueError, OSError):
                return None

        return None

    # ------------------------------------------------------------------
    # Audio I/O helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_wav_samples(fpath: Path) -> tuple[list[float], int]:
        """Read all samples from a WAV file as normalised floats.

        Returns a tuple of ``(samples, sample_rate)`` where samples are
        in the range ``[-1.0, 1.0]``.
        """
        with wave.open(str(fpath), "rb") as wf:
            sample_rate = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if sampwidth == 2:
            fmt = f"<{n_frames * n_channels}h"
            int_samples = struct.unpack(fmt, raw)
            max_val = 32768.0
        elif sampwidth == 1:
            int_samples = [b - 128 for b in raw]
            max_val = 128.0
        elif sampwidth == 3:
            int_samples = []
            for i in range(0, len(raw), 3):
                val = raw[i] | (raw[i + 1] << 8) | (raw[i + 2] << 16)
                if val >= 0x800000:
                    val -= 0x1000000
                int_samples.append(val)
            max_val = 8388608.0
        else:
            # Fallback: treat as 16-bit
            fmt = f"<{len(raw) // 2}h"
            int_samples = struct.unpack(fmt, raw[: len(raw) // 2 * 2])
            max_val = 32768.0

        # Down-mix to mono by averaging channels
        if n_channels > 1:
            mono: list[float] = []
            for i in range(0, len(int_samples), n_channels):
                s = sum(int_samples[i: i + n_channels]) / n_channels
                mono.append(s / max_val)
            return mono, sample_rate

        return [s / max_val for s in int_samples], sample_rate

    @staticmethod
    def _read_flac_info(fpath: Path) -> tuple[int, int, int | None, float]:
        """Read basic stream info from a FLAC file header.

        Returns ``(sample_rate, channels, bit_depth, duration_seconds)``.
        Falls back to zeros on parse failure.
        """
        try:
            with fpath.open("rb") as f:
                magic = f.read(4)
                if magic != b"fLaC":
                    return 0, 1, None, 0.0

                # Read METADATA_BLOCK_HEADER
                header_byte = f.read(1)
                if not header_byte:
                    return 0, 1, None, 0.0

                _block_type = header_byte[0] & 0x7F
                size_bytes = f.read(3)
                _block_size = int.from_bytes(size_bytes, "big")

                # STREAMINFO is always at least 34 bytes
                stream_info = f.read(34)
                if len(stream_info) < 34:
                    return 0, 1, None, 0.0

                # Bytes 10–17 contain sample_rate (20 bits), channels (3 bits),
                # bits_per_sample (5 bits), total_samples (36 bits)
                sr_chan_bps = int.from_bytes(stream_info[10:14], "big")
                sample_rate = (sr_chan_bps >> 12) & 0xFFFFF
                channels = ((sr_chan_bps >> 9) & 0x7) + 1
                bit_depth = ((sr_chan_bps >> 4) & 0x1F) + 1
                total_samples_hi = sr_chan_bps & 0xF
                total_samples_lo = int.from_bytes(stream_info[14:18], "big")
                total_samples = (total_samples_hi << 32) | total_samples_lo

                duration = total_samples / sample_rate if sample_rate else 0.0
                return sample_rate, channels, bit_depth, duration
        except Exception:  # noqa: BLE001
            return 0, 1, None, 0.0

    # ------------------------------------------------------------------
    # Spectrogram helpers (pure-Python fallback)
    # ------------------------------------------------------------------

    @staticmethod
    def _dft_magnitudes(frame: list[float], n_fft: int) -> list[float]:
        """Compute magnitude spectrum via a naive DFT.

        Only the first ``n_fft // 2 + 1`` bins (positive frequencies)
        are returned.

        .. note::

            This is O(N²) and intended only for small windows or
            bootstrapping.  Replace with ``numpy.fft`` in production.
        """
        N = min(len(frame), n_fft)
        # Zero-pad or truncate
        x = frame[:N] + [0.0] * max(0, n_fft - N)

        mags: list[float] = []
        for k in range(n_fft // 2 + 1):
            re_sum = 0.0
            im_sum = 0.0
            for n_idx, val in enumerate(x):
                angle = -2.0 * math.pi * k * n_idx / n_fft
                re_sum += val * math.cos(angle)
                im_sum += val * math.sin(angle)
            mags.append(math.sqrt(re_sum * re_sum + im_sum * im_sum))
        return mags

    @staticmethod
    def _hz_to_mel(hz: float) -> float:
        """Convert frequency in Hz to Mel scale."""
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    @staticmethod
    def _mel_to_hz(mel: float) -> float:
        """Convert Mel value back to Hz."""
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    @classmethod
    def _apply_mel_filterbank(
        cls,
        magnitudes: list[float],
        sample_rate: int,
        n_fft: int,
        n_mels: int,
        f_min: float,
        f_max: float,
    ) -> list[float]:
        """Apply a triangular Mel filterbank to a magnitude spectrum.

        Args:
            magnitudes: Magnitude spectrum (length ``n_fft // 2 + 1``).
            sample_rate: Audio sample rate in Hz.
            n_fft: FFT size.
            n_mels: Number of Mel filter bands.
            f_min: Lower frequency edge.
            f_max: Upper frequency edge.

        Returns:
            List of ``n_mels`` energy values (log-scale).
        """
        mel_min = cls._hz_to_mel(f_min)
        mel_max = cls._hz_to_mel(f_max)
        mel_points = [
            mel_min + i * (mel_max - mel_min) / (n_mels + 1)
            for i in range(n_mels + 2)
        ]
        hz_points = [cls._mel_to_hz(m) for m in mel_points]

        n_bins = n_fft // 2 + 1
        bin_indices = [
            int(math.floor((n_fft + 1) * hz / sample_rate))
            for hz in hz_points
        ]

        energies: list[float] = []
        for m in range(n_mels):
            lo = bin_indices[m]
            mid = bin_indices[m + 1]
            hi = bin_indices[m + 2]

            energy = 0.0
            for k in range(lo, min(mid, n_bins)):
                if mid != lo:
                    weight = (k - lo) / (mid - lo)
                else:
                    weight = 0.0
                energy += magnitudes[k] * weight if k < len(magnitudes) else 0.0
            for k in range(mid, min(hi, n_bins)):
                if hi != mid:
                    weight = (hi - k) / (hi - mid)
                else:
                    weight = 0.0
                energy += magnitudes[k] * weight if k < len(magnitudes) else 0.0

            # Log-scale with floor to avoid log(0)
            energies.append(math.log(max(energy, 1e-10)))

        return energies

    async def close(self) -> None:
        """Release resources (no-op for file-based ingestor)."""
        logger.info("acoustic_ingestor_closed")
