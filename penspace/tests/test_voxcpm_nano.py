"""VoxCPM2 on Nano-vLLM. No GPU, no package: the process is faked."""

import asyncio
import json
import sys
import threading
import types

import numpy as np
import pytest

from penspace import headings, runner as runner_mod, voxcpm_nano
from penspace.config import Config
from penspace.measuring import Measurer
from penspace.voxcpm_nano import NanoVoxCPMSynthesizer, frame_samples_of, padded_wav

FRAME = 7680


class _Process:
    def __init__(self):
        self.up = True

    def is_alive(self):
        return self.up


class _Pool:
    """What VoxCPM.from_pretrained returns, as far as we use it."""

    started = []

    def __init__(self, **kwargs):
        self.kwargs, self.calls, self.encoded, self.stopped = kwargs, [], [], False
        self.servers = [types.SimpleNamespace(process=_Process())]
        self.running = self.most = 0
        _Pool.started.append(self)

    async def wait_for_ready(self): ...

    async def get_model_info(self):
        return {"encoder_sample_rate": 16000, "output_sample_rate": 48000}

    async def encode_latents(self, wav, fmt):
        self.encoded.append(wav)
        return b"latents%d" % len(self.encoded)

    async def stop(self):
        self.stopped = True

    async def generate(self, text, max_generate_length, cfg_value, seed, **voice):
        self.calls.append({"text": text, "seed": seed, "cap": max_generate_length, **voice})
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            await asyncio.sleep(0.02 if "धीमा" in text else 0.005)
            if "मरा" in text and len(_Pool.started) == 1:
                self.servers[0].process.up = False
                raise RuntimeError("worker died")
            if "अटका" in text and len(_Pool.started) == 1:
                await asyncio.sleep(60)
            if "गलत" in text:
                raise RuntimeError("bad request")
            runs_on = "लंबा" in text and (seed is None or seed < 1_000_000)
            for _ in range(max_generate_length if runs_on else 3):
                yield np.full(FRAME, 0.1, dtype=np.float32)
        finally:
            self.running -= 1


@pytest.fixture
def engine(monkeypatch, tmp_path):
    import soundfile as sf

    _Pool.started = []
    monkeypatch.setitem(sys.modules, "nanovllm_voxcpm", types.SimpleNamespace(
        VoxCPM=types.SimpleNamespace(from_pretrained=lambda **kw: _Pool(**kw))))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        LlamaTokenizerFast=types.SimpleNamespace(
            from_pretrained=lambda path: types.SimpleNamespace(tokenize=lambda text: text.split()))))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=None))
    (tmp_path / "config.json").write_text(json.dumps(
        {"patch_size": 4, "audio_vae_config": {"encoder_rates": [2, 5, 8, 8]}}))
    ref = tmp_path / "ref.wav"
    sf.write(ref, np.full(16000, 0.2, dtype=np.float32), 16000)
    made = NanoVoxCPMSynthesizer(Config(
        voxcpm_model_path=str(tmp_path), voxcpm_ref_audio=str(ref), voxcpm_batch=4, voxcpm_runtime="nano"))
    made.ref = str(ref)
    yield made
    made.close()


def test_every_sentence_comes_back_once_under_its_own_index_and_the_batch_is_full(engine):
    texts = ["धीमा एक"] + [f"वाक्य {n}" for n in range(9)]
    out = list(engine.iter_synthesize(texts, list(range(20, 30))))
    assert sorted(a.index for a in out) == list(range(20, 30))
    assert out[0].index != 20  # as each finishes, not in the order asked
    assert all(a.sample_rate == 24000 and len(a.wav) == 3 * FRAME // 2 and not a.truncated for a in out)
    pool = _Pool.started[0]
    assert pool.most == 4 and pool.kwargs["max_num_seqs"] == 4 and pool.kwargs["inference_timesteps"] == 10


def test_the_voice_goes_with_every_sentence_and_a_continuation_keeps_it(engine):
    list(engine.iter_synthesize(["एक"], [0]))
    cache = engine.continuation_cache(engine.ref, "पिछला वाक्य")
    list(engine.iter_synthesize(["दो"], [1], prompt_cache=cache))
    plain, continued = _Pool.started[0].calls
    assert plain["ref_audio_latents"] == b"latents1" and "prompt_latents" not in plain
    assert continued["ref_audio_latents"] == b"latents1"
    assert (continued["prompt_latents"], continued["prompt_text"]) == (b"latents2", "पिछला वाक्य")


def test_takes_of_one_sentence_get_seeds_of_their_own(engine):
    list(engine.iter_synthesize(["एक"] * 3, [5] * 3, seed=100))
    assert sorted(c["seed"] for c in _Pool.started[0].calls) == [100, 101, 102]


def test_a_sentence_that_runs_on_is_made_again_with_another_seed(engine):
    (out,) = engine.iter_synthesize(["लंबा वाक्य"], [0], seed=7)
    assert not out.truncated and [c["seed"] for c in _Pool.started[0].calls] == [7, 7 + 1_000_003]
    assert _Pool.started[0].calls[0]["cap"] == 2 * 6 + 10


def test_one_that_always_runs_on_is_reported_cut_off(engine):
    (out,) = engine.iter_synthesize(["लंबा वाक्य"], [0])
    assert out.truncated and len(_Pool.started[0].calls) == 3


def test_a_dead_process_is_started_again_and_only_what_is_owed_is_made(engine):
    out = list(engine.iter_synthesize(["एक", "धीमा मरा", "तीन"], [0, 1, 2]))
    assert sorted(a.index for a in out) == [0, 1, 2]
    first, second = _Pool.started
    assert first.stopped and "एक" not in [c["text"] for c in second.calls]
    assert second.calls[0]["ref_audio_latents"] == b"latents1"  # the voice is not encoded again


def test_a_process_that_stops_answering_is_replaced(engine, monkeypatch):
    monkeypatch.setattr(voxcpm_nano, "STALL_SECONDS", 0.3)
    (out,) = engine.iter_synthesize(["अटका"], [3])
    assert out.index == 3 and len(_Pool.started) == 2


def test_a_bad_sentence_fails_its_chapter_without_a_restart(engine):
    with pytest.raises(RuntimeError, match="bad request"):
        list(engine.iter_synthesize(["गलत"], [0]))
    assert len(_Pool.started) == 1
    assert len(list(engine.iter_synthesize(["एक"], [0]))) == 1


def test_lanes_share_one_process(engine):
    got = []
    lanes = [threading.Thread(target=lambda n=n: got.extend(engine.iter_synthesize(["क", "ख", "ग"], [n, n + 1, n + 2])))
             for n in (0, 10, 20)]
    [t.start() for t in lanes]; [t.join() for t in lanes]
    assert sorted(a.index for a in got) == [0, 1, 2, 10, 11, 12, 20, 21, 22]
    assert len(_Pool.started) == 1


def test_a_missing_voice_file_stops_it_before_the_model_loads(tmp_path):
    _Pool.started = []
    with pytest.raises(FileNotFoundError):
        NanoVoxCPMSynthesizer(Config(voxcpm_ref_audio=str(tmp_path / "none.wav"))).load()
    assert not _Pool.started


def test_a_voice_that_failed_to_load_is_tried_again(engine, monkeypatch):
    real = _Pool.encode_latents
    async def broken(self, wav, fmt):
        raise RuntimeError("encode")
    monkeypatch.setattr(_Pool, "encode_latents", broken)
    with pytest.raises(RuntimeError, match="encode"):
        engine.load()
    monkeypatch.setattr(_Pool, "encode_latents", real)
    list(engine.iter_synthesize(["एक"], [0]))
    assert _Pool.started[0].calls[0]["ref_audio_latents"]


def test_padding_is_whole_frames_reference_at_the_end_prompt_at_the_start(engine):
    import io
    import soundfile as sf

    assert frame_samples_of(engine.cfg.voxcpm_model_path) == 2560
    for side, silent in (("end", -1), ("start", 0)):
        wav, rate = sf.read(io.BytesIO(padded_wav(engine.ref, 16000, 2560, side)))
        assert rate == 16000 and len(wav) == 17920 and wav[silent] == 0 and wav[-1 - silent if silent else -1] != 0


def test_the_runner_picks_it_and_existing_ids_do_not_move(tmp_path, monkeypatch):
    standard, nano = Config(), Config(voxcpm_runtime="nano")
    a = runner_mod.Runner(standard, tmp_path)
    b = runner_mod.Runner(nano, tmp_path)
    assert type(b._engine("Hindi")).__name__ == "NanoVoxCPMSynthesizer"
    assert type(a._engine("Hindi")).__name__ == "VoxCPMSynthesizer"
    assert a._render_id("पाठ", "Hindi") != b._render_id("पाठ", "Hindi")
    assert a._render_id("text", "English") == b._render_id("text", "English")
    assert (a._measure.workers, b._measure.workers) == (0, 8)
    settings = b._render_settings("Hindi")
    assert (settings["voxcpm_runtime"], settings["batch_size"]) == ("nano", 32)
    assert a._render_settings("Hindi")["batch_size"] == 1


def test_environment(monkeypatch):
    monkeypatch.setenv("PENSPACE_VOXCPM_RUNTIME", "nano")
    monkeypatch.setenv("PENSPACE_VOXCPM_BATCH", "16")
    monkeypatch.setenv("PENSPACE_VOXCPM_MEASURE_WORKERS", "0")
    c = Config.from_env()
    assert (c.voxcpm_runtime, c.voxcpm_batch, c.measure_workers) == ("nano", 16, 0)
    monkeypatch.setenv("PENSPACE_VOXCPM_RUNTIME", "fast")
    with pytest.raises(ValueError):
        Config.from_env()


def test_measuring_in_processes_gives_the_same_voices_in_order():
    t = np.arange(24000) / 24000
    clips = [(np.sin(2 * np.pi * hz * t).astype(np.float32), 24000, "क ख ग घ") for hz in (110, 160, 220)]
    many = Measurer(2)(clips)
    assert many == [headings.measure(*c) for c in clips]
    assert many[0].pitch < many[1].pitch < many[2].pitch


def test_a_killed_measuring_process_costs_nothing():
    m = Measurer(2)
    clips = [(np.random.default_rng(n).normal(0, 0.1, 6000).astype(np.float32), 24000, "क ख") for n in range(2)]
    first = m(clips)
    for p in list(m._pool._processes.values()):
        p.kill()
        p.join()
    assert m(clips) == first and m(clips) == first
