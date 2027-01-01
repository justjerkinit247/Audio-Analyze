"""Frame intervals are half open. Quantize each absolute boundary exactly once."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Profile:
    checkpoint: str
    modulus: int
    offset: int
    minimum: int
    maximum: int
    spatial_step: int
    tested_fps: tuple
    strategies: tuple
    audio_conditioning: str = "empty joint audio latent; original audio for ASMO timing and export"
    audio_vae: str = "same native checkpoint as video VAE"
    batch_size: int = 1
    continuation_frames: int = 1
    measured_shape: tuple = (288, 512, 57)
    simultaneous_jobs: int = 1
    planner_seconds: tuple = (2, 20)

    def length(self, count):
        if count < 1:
            raise ValueError("Empty scene")
        steps = (max(self.minimum, count) - self.offset + self.modulus - 1) // self.modulus
        result = self.offset + steps * self.modulus
        if result > self.maximum:
            raise ValueError("Scene exceeds native joint A/V latent frame limit")
        return result


LTX = "ltx-2.3-22b-dev-fp8.safetensors"
LTX_DISTILLED = "ltx-2.3-22b-distilled-fp8.safetensors"
LTX25 = "ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf"
LTX2 = "ltx-2-19b-distilled.safetensors"
ALTERNATE_AV_MODELS = (LTX_DISTILLED, LTX2, LTX25)
FAST = "ltxv-2b-0.9.6-distilled-04-25.safetensors"
FAST_DEV = "ltxv-2b-0.9.6-dev-04-25.safetensors"
FAST_MODELS = (FAST, FAST_DEV)
ROUTED_MODELS = (*FAST_MODELS, LTX2, LTX, LTX_DISTILLED, LTX25)
FAST_ENCODER = "t5xxl_fp8_e4m3fn_scaled.safetensors"
PROFILES = {LTX: Profile(LTX, 8, 1, 9, 993, 32, (24,), ("last_frame_auto",)),
            LTX_DISTILLED: Profile(LTX_DISTILLED, 8, 1, 9, 993, 32, (24,), ("last_frame_auto",)),
            LTX2: Profile(LTX2, 8, 1, 9, 257, 32, (24,), ("last_frame_auto",), measured_shape=()),
            LTX25: Profile(LTX25, 8, 1, 9, 241, 32, (24,), ("last_frame_auto",),
                           audio_vae="separate LTX 2.5 video/audio VAEs", measured_shape=(), planner_seconds=(2, 10)),
            FAST: Profile(FAST, 8, 1, 9, 257, 32, (24,), ("last_frame_auto",),
                          audio_conditioning="original audio for ASMO timing and export only",
                          audio_vae="not required", measured_shape=()),
            FAST_DEV: Profile(FAST_DEV, 8, 1, 9, 257, 32, (24,), ("last_frame_auto",),
                              audio_conditioning="original audio for ASMO timing and export only",
                              audio_vae="not required", measured_shape=())}


def nearest(value):
    return int(value + Fraction(1, 2))


def boundaries(durations, fps, sample_rate, profile, overlap=1):
    if not durations or fps <= 0 or sample_rate <= 0 or overlap < 0:
        raise ValueError("Invalid master timeline")
    fps = Fraction(str(fps))
    elapsed = Fraction()
    start = 0
    scenes = []
    for index, duration in enumerate(durations):
        elapsed += Fraction(str(duration))
        end = nearest(elapsed * fps)
        count = end - start
        leading = overlap if index else 0
        if count < 1 or start < leading:
            raise ValueError("Insufficient frames for scene or overlap")
        generated = profile.length(count + leading)
        sample = lambda frame: nearest(frame * sample_rate / fps)
        scenes.append(dict(index=index + 1, start=start, end=end, count=count,
                           generated=generated, leading=leading, trailing=generated-count-leading,
                           conditioning_start_sample=sample(start-leading),
                           audio_start=sample(start), audio_end=sample(end)))
        start = end
    return scenes


def request_clock(model, duration, count, fps, rate, overlap=1):
    if model not in PROFILES or fps not in PROFILES[model].tested_fps:
        raise ValueError("Unverified model or conditioning FPS")
    if not 1 <= count <= 20:
        raise ValueError("Scene count must be 1â€“20")
    windows = boundaries([Fraction(str(duration))/count]*count, fps, rate, PROFILES[model], overlap=overlap)
    low, high = PROFILES[model].planner_seconds
    if any(not low*fps <= w["count"] <= high*fps for w in windows):
        raise ValueError("Existing ASMO planner requires each output scene to span 2â€“20 seconds")
    return windows


def trim(images, window):
    """Tolerate one decoder padding frame, never invent missing scene frames."""
    expected = window["generated"]
    start = window["leading"]
    end = start + window["count"]
    if images.ndim != 4 or abs(len(images) - expected) > 1 or len(images) < end:
        raise ValueError(
            f"Decoder output differs from planned generation length: "
            f"shape={tuple(images.shape)}, expected={expected}, required={end}"
        )
    return images[start:end]


def conditioning_scene(scene, phase, cues):
    """Translate verified output-relative cues into the sampler's time coordinates."""
    shift = phase["window"]["leading"] / phase["fps"]
    return {**scene, "scene":{**scene["scene"], "duration":scene["scene"]["duration"]+shift},
            "tap_sync":{**(scene.get("tap_sync") or {}),
                        "primary_sync_targets_relative_seconds":[t+shift for t in cues]}}


# Local LTX model discovery and component resolution.
def auto_families():
    return {
        "ltxv096_distilled": FAST, "ltxv096_dev": FAST_DEV,
        "ltx23_dev": LTX, "ltx23_distilled": LTX_DISTILLED,
        "ltx2_distilled": LTX2, "ltx25_distilled": LTX25,
    }


def is_auto_model(value):
    return isinstance(value, str) and (value == "auto" or value.startswith("auto::"))


def _ltx_family(name):
    import re
    stem = name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if "ltx" not in stem:
        return None
    if re.search(r"ltx[-_. ]*2[._-]5(?:[^0-9]|$)", stem):
        return "ltx25_distilled" if "distill" in stem else None
    if re.search(r"ltx[-_. ]*2[._-]3(?:[^0-9]|$)", stem):
        return "ltx23_distilled" if "distill" in stem else "ltx23_dev" if "dev" in stem else None
    if re.search(r"ltx[-_. ]*2(?:[-_. ]|$)", stem) and "distill" in stem:
        return "ltx2_distilled"
    if "ltxv" in stem and ("0.9.6" in stem or "0_9_6" in stem):
        return "ltxv096_distilled" if "distill" in stem else "ltxv096_dev" if "dev" in stem else None
    return None


def _model_files(paths, category):
    categories = {
        "diffusion_models": ("diffusion_models", "unet_gguf"),
        "text_encoders": ("text_encoders", "clip_gguf"),
    }.get(category, (category,))
    names = set()
    for key in categories:
        try:
            names.update(paths.get_filename_list(key))
        except (KeyError, ValueError):
            pass
    return sorted(names, key=str.casefold)


def _model_exists(paths, category, name):
    categories = {
        "diffusion_models": ("diffusion_models", "unet_gguf", "unet"),
        "text_encoders": ("text_encoders", "clip_gguf"),
    }.get(category, (category,))
    for key in categories:
        try:
            if paths.get_full_path(key, name):
                return True
        except (KeyError, ValueError):
            pass
    return False


def _profile_path(paths):
    from pathlib import Path
    return Path(paths.get_user_directory()) / "gtrg_ltx_models.json"


def _local_auto_profiles(paths):
    """Read optional explicit profiles and discover conservatively named models."""
    import json
    from pathlib import PurePosixPath, PureWindowsPath

    families = auto_families()
    found = {}
    for category in ("checkpoints", "diffusion_models"):
        for name in _model_files(paths, category):
            family = _ltx_family(name)
            if not family or not name.lower().endswith((".safetensors", ".gguf")):
                continue
            if (family == "ltx25_distilled") != (category == "diffusion_models"):
                continue
            if category == "checkpoints" and name.lower().endswith(".gguf"):
                continue
            key = f"auto::{category}::{name}"
            found[key] = dict(family=family, source=category, model=name)
    path = _profile_path(paths)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("profiles"), list):
            raise ValueError("gtrg_ltx_models.json must contain a profiles list")
        for item in data["profiles"]:
            if not isinstance(item, dict):
                raise ValueError("Invalid LTX model profile")
            name, family, source, model = (item.get(k) for k in ("name", "family", "source", "model"))
            if not isinstance(name, str) or not name.strip() or "::" in name or not isinstance(family, str) or family not in families:
                raise ValueError("Invalid LTX profile name or family")
            if source not in ("checkpoints", "diffusion_models"):
                raise ValueError("Invalid LTX profile source")
            if source == "checkpoints" and isinstance(model, str) and not model.lower().endswith(".safetensors"):
                raise ValueError("Checkpoint profiles require a safetensors file")
            if (family == "ltx25_distilled") != (source == "diffusion_models"):
                raise ValueError("LTX 2.5 profiles require diffusion_models; other families require checkpoints")
            for field in ("model", "text_encoder", "video_vae", "audio_vae", "lora"):
                value = item.get(field)
                if value is None and field != "model":
                    continue
                if isinstance(value, str) and not value.lower().endswith((".safetensors", ".gguf")):
                    raise ValueError(f"Invalid weight file extension for {field}")
                if (not isinstance(value, str) or not value or PurePosixPath(value.replace("\\", "/")).is_absolute()
                        or PureWindowsPath(value).drive or ".." in PurePosixPath(value.replace("\\", "/")).parts):
                    raise ValueError(f"Invalid relative model path for {field}")
            key = "auto::profile::" + name
            if key in found:
                raise ValueError(f"Duplicate LTX profile: {name}")
            found[key] = {k: item[k] for k in ("family", "source", "model", "text_encoder", "video_vae",
                           "audio_vae", "lora") if k in item}
    return found


from functools import lru_cache


@lru_cache(maxsize=1)
def _continuous_choices_cached(bucket):
    try:
        import folder_paths
        profiles = _local_auto_profiles(folder_paths)
    except (ImportError, OSError, ValueError, AttributeError):
        return tuple(ROUTED_MODELS) + ("auto",)
    return tuple(ROUTED_MODELS) + ("auto",) + tuple(sorted(profiles, key=str.casefold))


def continuous_model_choices():
    """Reuse filename discovery briefly; no model weights are read."""
    import time
    return list(_continuous_choices_cached(int(time.monotonic() // 30)))


def resolve_auto_model(choice, paths, profiles=None):
    """Resolve only known LTX families and unambiguous local companions."""
    if profiles is None:
        profiles = _local_auto_profiles(paths)
    if choice == "auto":
        priority = ("ltxv096_distilled", "ltx23_distilled", "ltx23_dev",
                    "ltxv096_dev", "ltx2_distilled", "ltx25_distilled")
        if not profiles:
            raise ValueError("No supported local LTX models found. Add a profile in ComfyUI/user/gtrg_ltx_models.json")
        errors = []
        for candidate in sorted(profiles, key=lambda k: (priority.index(profiles[k]["family"]), k.casefold())):
            try:
                return resolve_auto_model(candidate, paths, profiles)
            except ValueError as exc:
                errors.append(str(exc))
        raise ValueError("No complete local LTX profile: " + "; ".join(dict.fromkeys(errors)))
    if choice not in profiles:
        raise ValueError("Selected LTX model was not found. Refresh the model list or check its profile")
    spec = dict(profiles[choice])
    family = spec["family"]
    spec["clock_model"] = auto_families()[family]

    def companion(field, category, preferred, predicate=None):
        files = _model_files(paths, category)
        if spec.get(field):
            name = spec[field]
        elif preferred in files:
            name = preferred
        else:
            matches = [f for f in files if predicate and predicate(f.lower().replace("\\", "/").rsplit("/", 1)[-1])]
            if len(matches) != 1:
                raise ValueError(f"Set {field} in gtrg_ltx_models.json; found {len(matches)} matching files")
            name = matches[0]
        if not _model_exists(paths, category, name):
            raise ValueError(f"Missing {field}: {name}")
        spec[field] = name

    if not _model_exists(paths, spec["source"], spec["model"]):
        raise ValueError(f"Missing LTX model: {spec['model']}")
    if family.startswith("ltxv096"):
        companion("text_encoder", "text_encoders", FAST_ENCODER, lambda n: "t5xxl" in n)
    elif family == "ltx25_distilled":
        companion("text_encoder", "text_encoders", "gemma4-12b-with-proj-ltx-2.5-Q2_K.gguf",
                  lambda n: "gemma4" in n and "ltx" in n and "2.5" in n)
        companion("video_vae", "vae", "ltx-2.5-video-vae-conv-bf16.safetensors",
                  lambda n: "ltx" in n and "2.5" in n and "video" in n and "vae" in n)
        companion("audio_vae", "vae", "ltx-2.5-audio-vae-bf16.safetensors",
                  lambda n: "ltx" in n and "2.5" in n and "audio" in n and "vae" in n)
    else:
        companion("text_encoder", "text_encoders", "gemma_3_12B_it_fp4_mixed.safetensors",
                  lambda n: "gemma" in n and ("3" in n) and "12b" in n)
    if family == "ltx23_dev" and "lora" not in spec:
        lora = "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors"
        if _model_exists(paths, "loras", lora):
            spec["lora"] = lora
    if family != "ltx25_distilled" and spec["text_encoder"].lower().endswith(".gguf"):
        raise ValueError("This LTX family requires a non-GGUF text encoder")
    if family.startswith("ltxv096") and spec.get("audio_vae"):
        raise ValueError("LTX Video 2B uses the source soundtrack without an audio VAE")
    if spec.get("lora"):
        if family != "ltx23_dev":
            raise ValueError("A distillation LoRA is supported only for ltx23_dev")
        if not _model_exists(paths, "loras", spec["lora"]):
            raise ValueError(f"Missing LTX LoRA: {spec['lora']}")
    return spec
