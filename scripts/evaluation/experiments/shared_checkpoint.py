"""Persist the training state at a completed optimizer step."""

import importlib.metadata
import os
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from exp10_weighted_output import file_digest, read_json, write_json


def training_environment(device):
    versions = {
        name: importlib.metadata.version(name)
        for name in ('transformers', 'peft', 'accelerate', 'safetensors', 'tokenizers')
    }
    return dict(
        python=platform.python_version(), system=platform.system(), torch=str(torch.__version__),
        packages=versions, device=device, threads=torch.get_num_threads(),
        cuda=torch.version.cuda if device == 'cuda' else None,
        gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
        capability=list(torch.cuda.get_device_capability()) if device == 'cuda' else None,
    )


class TrainingCheckpoint:
    """Publish a checkpoint only after its tensor archive is complete and hashed."""

    def __init__(self, folder, binding):
        self.folder = folder
        self.pointer = folder / 'Current.json'
        self.binding = binding

    def save(self, model, optimizer, schedule, progress, device):
        self.folder.mkdir(parents=True, exist_ok=True)
        state = dict(
            binding=self.binding, adapter=get_peft_model_state_dict(model),
            optimizer=optimizer.state_dict(), schedule=schedule.state_dict(), progress=progress,
            cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if device == 'cuda' else None,
        )
        with NamedTemporaryFile(dir=self.folder, prefix='State-', suffix='.pt', delete=False) as stream:
            path = Path(stream.name)
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        write_json(self.pointer, dict(name=path.name, sha256=file_digest(path), binding=self.binding))
        for old in self.folder.glob('State-*.pt'):
            if old != path:
                old.unlink()

    def restore(self, model, optimizer, schedule, device):
        if not self.pointer.is_file():
            return None
        record = read_json(self.pointer)
        name = Path(record['name'])
        if name.name != record['name'] or not name.match('State-*.pt') or record['binding'] != self.binding:
            raise ValueError(f'Training checkpoint binding mismatch: {self.folder}')
        path = self.folder / name
        if file_digest(path) != record['sha256']:
            raise ValueError(f'Training checkpoint digest mismatch: {path}')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['binding'] != self.binding:
            raise ValueError(f'Training checkpoint payload binding mismatch: {path}')
        expected = get_peft_model_state_dict(model)
        if set(expected) != set(state['adapter']) or any(
                expected[key].shape != value.shape for key, value in state['adapter'].items()):
            raise ValueError(f'Training checkpoint adapter structure mismatch: {path}')
        set_peft_model_state_dict(model, state['adapter'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        torch.set_rng_state(state['cpu_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'])
        return state['progress']

    def clear(self):
        self.pointer.unlink(missing_ok=True)
        for path in self.folder.glob('State-*.pt'):
            path.unlink()
