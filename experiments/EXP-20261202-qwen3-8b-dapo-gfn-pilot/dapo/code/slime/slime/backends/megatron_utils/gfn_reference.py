"""Disk-backed, temporary snapshots of frozen GFN reference weights."""

import os
import tempfile
import warnings
from collections.abc import Mapping

import torch


class GFNReferenceWeights(Mapping):
    def __init__(self, directory, parameters):
        self.directory = directory
        self.file = None
        self.offsets = {}
        self.replace(parameters)

    def replace(self, parameters):
        snapshot = tempfile.TemporaryFile(dir=self.directory)
        offsets = {}
        complete = False
        try:
            for name, parameter in parameters:
                if name in offsets:
                    raise ValueError(f"Duplicate reference parameter: {name}")
                offsets[name] = snapshot.tell()
                tensor = parameter.detach().to(device="cpu")
                torch.save(tensor, snapshot, _use_new_zipfile_serialization=False)
                del tensor
            if not offsets:
                raise ValueError("Reference snapshot has no parameters.")
            snapshot.flush()
            os.fsync(snapshot.fileno())
            complete = True
        finally:
            if not complete:
                snapshot.close()
        previous = self.file
        self.file = snapshot
        self.offsets = offsets
        if previous is not None:
            previous.close()
        self.discard_cached_pages()

    def __getitem__(self, name):
        offset = self.offsets[name]
        if self.file is None:
            raise RuntimeError("Reference snapshot is closed.")
        self.file.seek(offset)
        return torch.load(self.file, map_location="cpu", weights_only=True)

    def __iter__(self):
        return iter(self.offsets)

    def __contains__(self, name):
        return name in self.offsets

    def __len__(self):
        return len(self.offsets)

    def discard_cached_pages(self):
        if self.file is not None and hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(self.file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError as exc:
                warnings.warn(f"Could not release reference snapshot file cache: {exc}", RuntimeWarning)

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
