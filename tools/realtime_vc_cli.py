#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Headless realtime RVC (mic -> convert -> speakers/virtual cable).

Use this when gui_v1.py / FreeSimpleGUI is broken on macOS (old system Tk 8.5.x).

Env:
  RVC_SIMPLE_CROSSFADE=1 — не сдвигать стык по корреляции (SOLA argmax), только fade;
    при «каше»/обрывах слов на Mac часто помогает (см. run_realtime_terminal.sh).
  RVC_VERBOSE_STARTUP=1 — снова показывать INFO от fairseq/faiss при старте.
  RVC_DEBUG_PERF=1 — печатать время каждого аудиоблока (инференс в колбэке).
  RVC_RECORD_OUT=path.wav — писать выход в WAV; ~ раскрывается; файл после 1-го блока (~3–6 с).
  RVC_PRIME_OUTPUT=0 — отключить prime_output_buffers (если странный первый блок).
  RVC_NEVER_DROP_INPUT=1 — full-duplex: не дропать вход при перегрузе (эксперимент).
  RVC_SOLA_CAP_ZC=2 — короче кроссфейд стыка (по умол. 4×zc); меньше «проглатывания» согласных.
  RVC_CROSSFADE_MIN_GAIN=0.12 — не опускать fade-in в ноль на стыке (0…0.95); сохраняет атаки.

Examples:
  python3 tools/realtime_vc_cli.py --list-devices
  python3 tools/realtime_vc_cli.py --config configs/inuse/config.json
  python3 tools/realtime_vc_cli.py \\
    --pth assets/weights/mymodel.pth \\
    --index path/to/added_xxx.index \\
    --input "MacBook Pro Microphone" \\
    --output "BlackHole 2ch"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import traceback
from multiprocessing import Process, Queue, cpu_count
from types import SimpleNamespace

import librosa
import numpy as np
import sounddevice as sd
import torch
import torch.nn.functional as F
import torchaudio.transforms as tat

# PyTorch 2.6+ defaults weights_only=True; fairseq/HuBERT checkpoints need weights_only=False
_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

now_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(now_dir)
if now_dir not in sys.path:
    sys.path.insert(0, now_dir)

from dotenv import load_dotenv

load_dotenv()

if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")


def printt(msg, *args):
    if args:
        print(msg % args)
    else:
        print(msg)


def phase_vocoder(a, b, fade_out, fade_in):
    window = torch.sqrt(fade_out * fade_in)
    fa = torch.fft.rfft(a * window)
    fb = torch.fft.rfft(b * window)
    absab = torch.abs(fa) + torch.abs(fb)
    n = a.shape[0]
    if n % 2 == 0:
        absab[1:-1] *= 2
    else:
        absab[1:] *= 2
    phia = torch.angle(fa)
    phib = torch.angle(fb)
    deltaphase = phib - phia
    deltaphase = deltaphase - 2 * np.pi * torch.floor(deltaphase / 2 / np.pi + 0.5)
    w = 2 * np.pi * torch.arange(n // 2 + 1).to(a) + deltaphase
    t = torch.arange(n).unsqueeze(-1).to(a) / n
    result = (
        a * (fade_out**2)
        + b * (fade_in**2)
        + torch.sum(absab * torch.cos(w * t + phia), -1) * window / n
    )
    return result


class Harvest(Process):
    def __init__(self, inp_q, opt_q):
        super().__init__()
        self.inp_q = inp_q
        self.opt_q = opt_q
        self.daemon = True

    def run(self):
        import pyworld

        while True:
            idx, x, res_f0, n_cpu, ts = self.inp_q.get()
            f0, _t = pyworld.harvest(
                x.astype(np.double),
                fs=16000,
                f0_ceil=1100,
                f0_floor=50,
                frame_period=10,
            )
            res_f0[idx] = f0
            if len(res_f0.keys()) >= n_cpu:
                self.opt_q.put(ts)


def list_devices():
    sd._terminate()
    sd._initialize()
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    for hostapi in hostapis:
        for device_idx in hostapi["devices"]:
            devices[device_idx]["hostapi_name"] = hostapi["name"]
    for i, d in enumerate(devices):
        flags = []
        if d["max_input_channels"] > 0:
            flags.append("in")
        if d["max_output_channels"] > 0:
            flags.append("out")
        print(
            f"[{i}] ({'|'.join(flags) or '—'}) {d.get('hostapi_name','?')!r} :: {d['name']!r}"
        )


def _collect_devices(hostapi_substr: str | None):
    sd._terminate()
    sd._initialize()
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    for hostapi in hostapis:
        for device_idx in hostapi["devices"]:
            devices[device_idx]["hostapi_name"] = hostapi["name"]
    names = [h["name"] for h in hostapis]
    if hostapi_substr:
        pick = None
        for h in hostapis:
            if hostapi_substr.lower() in h["name"].lower():
                pick = h["name"]
                break
        if pick is None:
            raise SystemExit(
                f"No host API matching {hostapi_substr!r}. Available: {names}"
            )
        hostapi_name = pick
    else:
        hostapi_name = hostapis[0]["name"]

    input_devices = [
        d["name"]
        for d in devices
        if d["max_input_channels"] > 0 and d["hostapi_name"] == hostapi_name
    ]
    output_devices = [
        d["name"]
        for d in devices
        if d["max_output_channels"] > 0 and d["hostapi_name"] == hostapi_name
    ]
    input_indices = [
        d["index"] if "index" in d else i
        for i, d in enumerate(devices)
        if d["max_input_channels"] > 0 and d["hostapi_name"] == hostapi_name
    ]
    output_indices = [
        d["index"] if "index" in d else i
        for i, d in enumerate(devices)
        if d["max_output_channels"] > 0 and d["hostapi_name"] == hostapi_name
    ]
    return (
        hostapi_name,
        input_devices,
        output_devices,
        input_indices,
        output_indices,
    )


def resolve_device_index(names, indices, needle: str) -> int:
    needle_l = needle.lower().strip()
    for name, idx in zip(names, indices):
        if name.lower() == needle_l:
            return int(idx)
    matches = [(name, idx) for name, idx in zip(names, indices) if needle_l in name.lower()]
    if len(matches) == 1:
        return int(matches[0][1])
    if not matches:
        raise SystemExit(f"No device matching {needle!r}. Candidates: {names}")
    raise SystemExit(f"Ambiguous device {needle!r}: {matches}")


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def default_config_dict() -> dict:
    return {
        "pth_path": "",
        "index_path": "",
        "sg_hostapi": "",
        "sg_wasapi_exclusive": False,
        "sg_input_device": "",
        "sg_output_device": "",
        "sr_type": "sr_model",
        "threhold": -60.0,
        "pitch": 0.0,
        "formant": 0.0,
        "rms_mix_rate": 0.25,
        "index_rate": 0.5,
        "block_time": 0.25,
        "crossfade_length": 0.05,
        "extra_time": 2.5,
        "n_cpu": min(cpu_count(), 4),
        "use_pv": False,
        "f0method": "fcpe",
    }


def assert_ascii_paths(*paths):
    pat = re.compile(r"[^\x00-\x7F]+")
    for p in paths:
        if pat.search(p or ""):
            raise SystemExit(f"Path must be ASCII only (no Cyrillic etc.): {p!r}")


def _silence_chatty_import_loggers():
    """fairseq/faiss сыплют INFO при загрузке HuBERT — для headless CLI это шум."""
    if os.environ.get("RVC_VERBOSE_STARTUP", "").lower() in ("1", "true", "yes"):
        return
    for name in (
        "fairseq",
        "faiss",
        "faiss.loader",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)
    # дочерние логгеры fairseq.* наследуют уровень от "fairseq" в большинстве конфигов
    logging.getLogger("fairseq.tasks").setLevel(logging.WARNING)
    logging.getLogger("fairseq.models").setLevel(logging.WARNING)


class RealtimeCLI:
    def __init__(self, cfg: dict, inp_q, opt_q):
        _silence_chatty_import_loggers()
        from configs.config import Config
        from infer.lib import rtrvc as rvc_for_realtime
        from tools.torchgate import TorchGate

        self._TorchGate = TorchGate
        self._rvc_mod = rvc_for_realtime
        self.config = Config()
        self.config.use_jit = False
        self.inp_q = inp_q
        self.opt_q = opt_q

        self.gui = SimpleNamespace(
            pth_path=cfg["pth_path"],
            index_path=cfg["index_path"],
            sg_hostapi=cfg.get("sg_hostapi") or "",
            sg_wasapi_exclusive=bool(cfg.get("sg_wasapi_exclusive", False)),
            sg_input_device=cfg["sg_input_device"],
            sg_output_device=cfg["sg_output_device"],
            sr_type=cfg.get("sr_type", "sr_model"),
            threhold=float(cfg.get("threhold", -60)),
            pitch=float(cfg.get("pitch", 0)),
            formant=float(cfg.get("formant", 0)),
            block_time=float(cfg.get("block_time", 0.25)),
            crossfade_time=float(cfg.get("crossfade_length", cfg.get("crossfade_time", 0.05))),
            extra_time=float(cfg.get("extra_time", 2.5)),
            I_noise_reduce=bool(cfg.get("I_noise_reduce", False)),
            O_noise_reduce=bool(cfg.get("O_noise_reduce", False)),
            use_pv=bool(cfg.get("use_pv", False)),
            rms_mix_rate=float(cfg.get("rms_mix_rate", 0.25)),
            index_rate=float(cfg.get("index_rate", 0.5)),
            n_cpu=int(cfg.get("n_cpu", 4)),
            f0method=str(cfg.get("f0method", "fcpe")),
            samplerate=None,
            channels=None,
            channels_in=None,
            channels_out=None,
        )
        self.function = "vc"
        self.stream = None
        self.rvc = None  # reused across restarts if same hubert
        self._infer_log_t = 0.0
        self._callback_error_last_print = 0.0
        self._status_log_t = 0.0
        self._short_out_warned = False
        self._record_sf = None
        self._record_file = None

    def set_devices(self, hostapi_substr, input_name, output_name):
        (
            _api,
            in_names,
            out_names,
            in_idx,
            out_idx,
        ) = _collect_devices(hostapi_substr or None)
        sd.default.device[0] = resolve_device_index(in_names, in_idx, input_name)
        sd.default.device[1] = resolve_device_index(out_names, out_idx, output_name)
        printt("Input device: %s -> %s", sd.default.device[0], input_name)
        printt("Output device: %s -> %s", sd.default.device[1], output_name)

    def get_device_samplerate(self):
        return int(sd.query_devices(device=sd.default.device[0])["default_samplerate"])

    def get_device_channel_counts(self):
        """Раздельно вход/выход: моно-микрофон + стерео BlackHole — иначе многие VoIP не видят сигнал."""
        mic_ch = sd.query_devices(device=sd.default.device[0])["max_input_channels"]
        out_ch = sd.query_devices(device=sd.default.device[1])["max_output_channels"]
        ch_in = max(1, min(mic_ch, 2))
        ch_out = max(1, min(out_ch, 2))
        return ch_in, ch_out

    def start_vc(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.rvc = self._rvc_mod.RVC(
            self.gui.pitch,
            self.gui.formant,
            self.gui.pth_path,
            self.gui.index_path,
            self.gui.index_rate,
            self.gui.n_cpu,
            self.inp_q,
            self.opt_q,
            self.config,
            self.rvc,
        )
        self.gui.samplerate = (
            self.rvc.tgt_sr
            if self.gui.sr_type == "sr_model"
            else self.get_device_samplerate()
        )
        self.gui.channels_in, self.gui.channels_out = self.get_device_channel_counts()
        self.gui.channels = (self.gui.channels_in, self.gui.channels_out)
        self.zc = self.gui.samplerate // 100
        self.block_frame = (
            int(
                np.round(
                    self.gui.block_time * self.gui.samplerate / self.zc
                )
            )
            * self.zc
        )
        self._block_rt_seconds = self.block_frame / float(self.gui.samplerate)
        self.block_frame_16k = 160 * self.block_frame // self.zc
        self.crossfade_frame = (
            int(
                np.round(
                    self.gui.crossfade_time * self.gui.samplerate / self.zc
                )
            )
            * self.zc
        )
        # В GUI min(crossfade, 4*zc) ≈ 40 ms @48k — начало каждого блока тянется с нуля →
        # согласные на стыке «проглатываются». RVC_SOLA_CAP_ZC=2 — короче стык (~20 ms).
        _cap_zc = os.environ.get("RVC_SOLA_CAP_ZC", "4").strip()
        try:
            _cap_zc_i = int(_cap_zc)
        except ValueError:
            _cap_zc_i = 4
        _cap_zc_i = max(2, min(32, _cap_zc_i))
        self.sola_buffer_frame = min(self.crossfade_frame, _cap_zc_i * self.zc)
        self.sola_search_frame = self.zc
        self.extra_frame = (
            int(
                np.round(self.gui.extra_time * self.gui.samplerate / self.zc)
            )
            * self.zc
        )
        self.input_wav = torch.zeros(
            self.extra_frame
            + self.crossfade_frame
            + self.sola_search_frame
            + self.block_frame,
            device=self.config.device,
            dtype=torch.float32,
        )
        self.input_wav_denoise = self.input_wav.clone()
        self.input_wav_res = torch.zeros(
            160 * self.input_wav.shape[0] // self.zc,
            device=self.config.device,
            dtype=torch.float32,
        )
        self.rms_buffer = np.zeros(4 * self.zc, dtype="float32")
        self.sola_buffer = torch.zeros(
            self.sola_buffer_frame, device=self.config.device, dtype=torch.float32
        )
        self.nr_buffer = self.sola_buffer.clone()
        self.output_buffer = self.input_wav.clone()
        self.skip_head = self.extra_frame // self.zc
        self.return_length = (
            self.block_frame + self.sola_buffer_frame + self.sola_search_frame
        ) // self.zc
        self.fade_in_window = (
            torch.sin(
                0.5
                * np.pi
                * torch.linspace(
                    0.0,
                    1.0,
                    steps=self.sola_buffer_frame,
                    device=self.config.device,
                    dtype=torch.float32,
                )
            )
            ** 2
        )
        # Минимум на fade-in: не обнулять атаку на стыке (0.08–0.15 часто помогает с «проглотами»).
        _fmin = os.environ.get("RVC_CROSSFADE_MIN_GAIN", "0").strip()
        try:
            _fmin_v = float(_fmin)
        except ValueError:
            _fmin_v = 0.0
        _fmin_v = max(0.0, min(0.95, _fmin_v))
        if _fmin_v > 0:
            self.fade_in_window = torch.maximum(
                self.fade_in_window,
                torch.full_like(self.fade_in_window, _fmin_v),
            )
        self.fade_out_window = 1.0 - self.fade_in_window
        if _cap_zc_i != 4 or _fmin_v > 0:
            printt(
                "Стык блоков: sola=%s smp (~%.0f ms), fade_in_min=%.2f (см. RVC_SOLA_CAP_ZC / RVC_CROSSFADE_MIN_GAIN)",
                self.sola_buffer_frame,
                1000.0 * self.sola_buffer_frame / float(self.gui.samplerate),
                _fmin_v,
            )
        self.resampler = tat.Resample(
            orig_freq=self.gui.samplerate,
            new_freq=16000,
            dtype=torch.float32,
        ).to(self.config.device)
        if self.rvc.tgt_sr != self.gui.samplerate:
            self.resampler2 = tat.Resample(
                orig_freq=self.rvc.tgt_sr,
                new_freq=self.gui.samplerate,
                dtype=torch.float32,
            ).to(self.config.device)
        else:
            self.resampler2 = None
        self.tg = self._TorchGate(
            sr=self.gui.samplerate, n_fft=4 * self.zc, prop_decrease=0.9
        ).to(self.config.device)

    def start_stream(self):
        extra_settings = None
        if (
            "WASAPI" in (self.gui.sg_hostapi or "")
            and self.gui.sg_wasapi_exclusive
        ):
            extra_settings = sd.WasapiSettings(exclusive=True)
        # Секунды буфера PortAudio: больше = плавнее, но задержка в разговоре выше.
        _lat = os.environ.get("RVC_STREAM_LATENCY_SEC", "0.55").strip()
        try:
            stream_latency = float(_lat)
        except ValueError:
            stream_latency = "high"
        _prime = os.environ.get("RVC_PRIME_OUTPUT", "1").lower() not in (
            "0",
            "false",
            "no",
        )
        _stream_kw = dict(
            device=(int(sd.default.device[0]), int(sd.default.device[1])),
            callback=self.audio_callback,
            blocksize=self.block_frame,
            samplerate=self.gui.samplerate,
            channels=(self.gui.channels_in, self.gui.channels_out),
            dtype="float32",
            latency=stream_latency,
            extra_settings=extra_settings,
            prime_output_buffers_using_stream_callback=_prime,
        )
        if os.environ.get("RVC_NEVER_DROP_INPUT", "").lower() in (
            "1",
            "true",
            "yes",
        ):
            _stream_kw["never_drop_input"] = True
        self.stream = sd.Stream(**_stream_kw)
        self.stream.start()
        printt(
            "Streaming: sr=%s block=%s latency=%s ch_in=%s ch_out=%s f0=%s (Ctrl+C to stop)",
            self.gui.samplerate,
            self.block_frame,
            stream_latency,
            self.gui.channels_in,
            self.gui.channels_out,
            self.gui.f0method,
        )

    def stop_stream(self):
        if self._record_file is not None:
            try:
                self._record_file.close()
            except Exception:
                pass
            self._record_file = None
        if self.stream is not None:
            self.stream.abort()
            self.stream.close()
            self.stream = None

    def audio_callback(self, indata, outdata, frames, times, status):
        try:
            self._audio_callback_impl(indata, outdata, frames, times, status)
        except Exception:
            now = time.perf_counter()
            if now - self._callback_error_last_print > 2.0:
                traceback.print_exc()
                self._callback_error_last_print = now
            outdata.fill(0)

    def _audio_callback_impl(self, indata, outdata, frames, times, status):
        start_time = time.perf_counter()
        if status:
            now = time.perf_counter()
            if now - self._status_log_t > 0.75:
                printt("PortAudio status (рывки/тишина часто из-за этого): %s", status)
                self._status_log_t = now
        if frames != self.block_frame:
            now = time.perf_counter()
            if now - getattr(self, "_frame_mismatch_log", 0) > 3.0:
                printt(
                    "Предупреждение: frames=%s != block_frame=%s (тишина на выходе)",
                    frames,
                    self.block_frame,
                )
                self._frame_mismatch_log = now
            outdata.fill(0)
            return

        indata = librosa.to_mono(indata.T)
        if self.gui.threhold > -60:
            indata = np.append(self.rms_buffer, indata)
            rms = librosa.feature.rms(
                y=indata, frame_length=4 * self.zc, hop_length=self.zc
            )[:, 2:]
            self.rms_buffer[:] = indata[-4 * self.zc :]
            indata = indata[2 * self.zc - self.zc // 2 :]
            db_threhold = (
                librosa.amplitude_to_db(rms, ref=1.0)[0] < self.gui.threhold
            )
            for i in range(db_threhold.shape[0]):
                if db_threhold[i]:
                    indata[i * self.zc : (i + 1) * self.zc] = 0
            indata = indata[self.zc // 2 :]

        self.input_wav[: -self.block_frame] = self.input_wav[self.block_frame :].clone()
        self.input_wav[-indata.shape[0] :] = torch.from_numpy(indata).to(
            self.config.device
        )
        self.input_wav_res[: -self.block_frame_16k] = self.input_wav_res[
            self.block_frame_16k :
        ].clone()

        if self.gui.I_noise_reduce:
            self.input_wav_denoise[: -self.block_frame] = self.input_wav_denoise[
                self.block_frame :
            ].clone()
            input_wav = self.input_wav[-self.sola_buffer_frame - self.block_frame :]
            input_wav = self.tg(
                input_wav.unsqueeze(0), self.input_wav.unsqueeze(0)
            ).squeeze(0)
            input_wav[: self.sola_buffer_frame] *= self.fade_in_window
            input_wav[: self.sola_buffer_frame] += self.nr_buffer * self.fade_out_window
            self.input_wav_denoise[-self.block_frame :] = input_wav[: self.block_frame]
            self.nr_buffer[:] = input_wav[self.block_frame :]
            self.input_wav_res[-self.block_frame_16k - 160 :] = self.resampler(
                self.input_wav_denoise[-self.block_frame - 2 * self.zc :]
            )[160:]
        else:
            self.input_wav_res[-160 * (indata.shape[0] // self.zc + 1) :] = (
                self.resampler(self.input_wav[-indata.shape[0] - 2 * self.zc :])[160:]
            )

        if self.function == "vc":
            infer_wav = self.rvc.infer(
                self.input_wav_res,
                self.block_frame_16k,
                self.skip_head,
                self.return_length,
                self.gui.f0method,
            )
            if self.resampler2 is not None:
                infer_wav = self.resampler2(infer_wav)
        elif self.gui.I_noise_reduce:
            infer_wav = self.input_wav_denoise[self.extra_frame :].clone()
        else:
            infer_wav = self.input_wav[self.extra_frame :].clone()

        if self.gui.O_noise_reduce and self.function == "vc":
            self.output_buffer[: -self.block_frame] = self.output_buffer[
                self.block_frame :
            ].clone()
            self.output_buffer[-self.block_frame :] = infer_wav[-self.block_frame :]
            infer_wav = self.tg(
                infer_wav.unsqueeze(0), self.output_buffer.unsqueeze(0)
            ).squeeze(0)

        if self.gui.rms_mix_rate < 1 and self.function == "vc":
            if self.gui.I_noise_reduce:
                input_wav = self.input_wav_denoise[self.extra_frame :]
            else:
                input_wav = self.input_wav[self.extra_frame :]
            rms1 = librosa.feature.rms(
                y=input_wav[: infer_wav.shape[0]].cpu().numpy(),
                frame_length=4 * self.zc,
                hop_length=self.zc,
            )
            rms1 = torch.from_numpy(rms1).to(self.config.device)
            rms1 = F.interpolate(
                rms1.unsqueeze(0),
                size=infer_wav.shape[0] + 1,
                mode="linear",
                align_corners=True,
            )[0, 0, :-1]
            rms2 = librosa.feature.rms(
                y=infer_wav[:].cpu().numpy(),
                frame_length=4 * self.zc,
                hop_length=self.zc,
            )
            rms2 = torch.from_numpy(rms2).to(self.config.device)
            rms2 = F.interpolate(
                rms2.unsqueeze(0),
                size=infer_wav.shape[0] + 1,
                mode="linear",
                align_corners=True,
            )[0, 0, :-1]
            rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-3)
            infer_wav *= torch.pow(
                rms1 / rms2, torch.tensor(1 - self.gui.rms_mix_rate)
            )

        # SOLA ищет сдвиг стыка; на Mac/CPU при шуме или длинных блоках argmax часто «промахивается»
        # и отрезает начало сегмента → неразборчивая речь. RVC_SIMPLE_CROSSFADE=1 — только плавный стык.
        _simple = os.environ.get("RVC_SIMPLE_CROSSFADE", "").lower() in (
            "1",
            "true",
            "yes",
        )
        if _simple:
            sola_offset = 0
        else:
            conv_input = infer_wav[
                None, None, : self.sola_buffer_frame + self.sola_search_frame
            ]
            cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
            cor_den = torch.sqrt(
                F.conv1d(
                    conv_input**2,
                    torch.ones(
                        1, 1, self.sola_buffer_frame, device=self.config.device
                    ),
                )
                + 1e-8
            )
            # torch.max(1d) без dim в PyTorch 2.x даёт скаляр — нельзя распаковать в (_, idx)
            sola_offset = int(torch.argmax(cor_nom[0, 0] / cor_den[0, 0]).item())
        infer_wav = infer_wav[sola_offset:]
        if "privateuseone" in str(self.config.device) or not self.gui.use_pv:
            infer_wav[: self.sola_buffer_frame] *= self.fade_in_window
            infer_wav[: self.sola_buffer_frame] += (
                self.sola_buffer * self.fade_out_window
            )
        else:
            infer_wav[: self.sola_buffer_frame] = phase_vocoder(
                self.sola_buffer,
                infer_wav[: self.sola_buffer_frame],
                self.fade_out_window,
                self.fade_in_window,
            )
        self.sola_buffer[:] = infer_wav[
            self.block_frame : self.block_frame + self.sola_buffer_frame
        ]
        mono = infer_wav[: self.block_frame].detach().cpu().numpy().reshape(-1)
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
        mono = np.clip(mono, -1.0, 1.0)
        n = min(mono.shape[0], outdata.shape[0])
        if n < outdata.shape[0] and not self._short_out_warned:
            printt(
                "ВНИМАНИЕ: сеть вернула короче блока (%s < %s сэмплов) — хвост блока тишина",
                n,
                outdata.shape[0],
            )
            self._short_out_warned = True
        outdata.fill(0)
        row = mono[:n]
        for c in range(outdata.shape[1]):
            outdata[:n, c] = row

        _rec = os.environ.get("RVC_RECORD_OUT", "").strip()
        if _rec:
            _rec = os.path.abspath(os.path.expanduser(_rec))
            try:
                if self._record_file is None:
                    import soundfile as sf

                    self._record_sf = sf
                    _dir = os.path.dirname(_rec)
                    if _dir:
                        os.makedirs(_dir, exist_ok=True)
                    self._record_file = sf.SoundFile(
                        _rec,
                        mode="w",
                        samplerate=int(self.gui.samplerate),
                        channels=int(outdata.shape[1]),
                        subtype="FLOAT",
                    )
                    printt("RVC_RECORD_OUT: пишем в %s (первый блок после старта — подождите ~3–6 с)", _rec)
                self._record_file.write(outdata.copy())
            except Exception as ex:
                if not getattr(self, "_record_err_logged", False):
                    printt("RVC_RECORD_OUT ошибка (%s): %s", _rec, ex)
                    self._record_err_logged = True

        total_time = time.perf_counter() - start_time
        if os.environ.get("RVC_DEBUG_PERF", "").lower() in ("1", "true", "yes"):
            printt(
                "perf: callback+infer %.0f ms (окно блока %.0f ms)",
                total_time * 1000,
                getattr(self, "_block_rt_seconds", 0) * 1000,
            )
        # Предупреждать только если реально близко к срыву (>~85% окна одного блока)
        budget = getattr(self, "_block_rt_seconds", 0.5) * 0.85
        if total_time > budget:
            now = time.perf_counter()
            if now - self._infer_log_t > 3.0:
                printt(
                    "Infer time: %.0f ms — мало запаса (окно блока %.0f ms; цель < %.0f ms)",
                    total_time * 1000,
                    getattr(self, "_block_rt_seconds", 0) * 1000,
                    budget * 1000,
                )
                self._infer_log_t = now


def main():
    parser = argparse.ArgumentParser(description="Headless realtime RVC")
    parser.add_argument("--list-devices", action="store_true", help="Print audio devices and exit")
    parser.add_argument("--config", default="configs/inuse/config.json", help="JSON config path")
    parser.add_argument("--pth", help="Override .pth path")
    parser.add_argument("--index", help="Override .index path")
    parser.add_argument("--hostapi", help="Substring of host API (e.g. Core Audio)")
    parser.add_argument("--input", dest="input_dev", help="Input device name (substring ok if unique)")
    parser.add_argument("--output", dest="output_dev", help="Output device name (e.g. BlackHole 2ch)")
    parser.add_argument(
        "--pitch",
        type=float,
        default=None,
        help="Сдвиг тона в полутонах (+5 выше), перекрывает поле pitch в JSON",
    )
    args = parser.parse_args()
    # infer-web Config() парсит sys.argv (--port, --dml, …); наши флаги (--config и т.д.) ему ломают запуск.
    sys.argv = [sys.argv[0]]
    # Не засыпать лог строками из rtrvc.infer() на каждый блок (~20/s)
    os.environ.setdefault("RVC_INFER_QUIET", "1")

    # Меньше потоков в PyTorch → меньше рывков у аудиоколбэка (прерывистый звук на Mac).
    _nt = os.environ.get("RVC_TORCH_NUM_THREADS", "").strip()
    if not _nt:
        _nt = str(min(6, max(2, cpu_count() - 2)))
    try:
        torch.set_num_threads(int(_nt))
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    if args.list_devices:
        list_devices()
        return

    cfg_path = args.config
    if os.path.isfile(cfg_path):
        cfg = load_config(cfg_path)
    else:
        cfg = default_config_dict()
        printt("No config at %s — using defaults; use --pth --index --input --output", cfg_path)

    defaults = default_config_dict()
    for k, v in defaults.items():
        cfg.setdefault(k, v)

    if args.pth:
        cfg["pth_path"] = args.pth
    if args.index:
        cfg["index_path"] = args.index
    if args.hostapi is not None:
        cfg["sg_hostapi"] = args.hostapi
    if args.input_dev:
        cfg["sg_input_device"] = args.input_dev
    if args.output_dev:
        cfg["sg_output_device"] = args.output_dev
    if args.pitch is not None:
        cfg["pitch"] = float(args.pitch)

    if not cfg["pth_path"] or not cfg["index_path"]:
        raise SystemExit("Need pth_path and index_path in config or --pth / --index")
    if not cfg["sg_input_device"] or not cfg["sg_output_device"]:
        raise SystemExit("Need sg_input_device and sg_output_device in config or --input / --output")

    assert_ascii_paths(cfg["pth_path"], cfg["index_path"])
    for p in (cfg["pth_path"], cfg["index_path"]):
        if not os.path.isfile(p):
            raise SystemExit(f"File not found: {p}")

    inp_q = Queue()
    opt_q = Queue()
    # Harvest только для f0method=harvest; иначе лишние процессы едят CPU.
    if str(cfg.get("f0method", "")).lower() == "harvest":
        n_harvest = min(max(int(cfg.get("n_cpu", 4)), 1), cpu_count(), 8)
        for _ in range(n_harvest):
            Harvest(inp_q, opt_q).start()

    cli = RealtimeCLI(cfg, inp_q, opt_q)
    hostapi = (cfg.get("sg_hostapi") or "").strip() or None
    if args.hostapi:
        hostapi = args.hostapi
    try:
        cli.set_devices(hostapi, cfg["sg_input_device"], cfg["sg_output_device"])
        cli.start_vc()
        cli.start_stream()
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        printt("Stopping...")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        cli.stop_stream()


if __name__ == "__main__":
    main()
