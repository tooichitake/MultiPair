"""The configuration sections: render, selection, the audit keys and the training knobs, and the
loader's refusal of a key that no section has."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from caption_curation.config import (
    AuditConfig,
    Config,
    GenerationConfig,
    GenerationExecutionConfig,
    RedrawConfig,
    RenderConfig,
    SelectionConfig,
    TrainingConfig,
    load_config,
    to_dict,
)
from fakes.paths import REPOSITORY


def load(tmp_path: Path, text: str) -> Config:
    path = tmp_path / "profile.toml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


# ---- defaults --------------------------------------------------------------------------------


def test_the_render_recipe_defaults_are_those_of_the_coco_renders() -> None:
    render = Config().render
    assert render.model_id == "black-forest-labs/FLUX.2-klein-4B"
    assert render.model_revision == "e7b7dc27f91deacad38e78976d1f2b499d76a294"
    assert (render.width, render.height, render.num_inference_steps) == (512, 512, 4)
    assert (render.base_seed, render.batch_size, render.max_sequence_length) == (1234, 8, 256)
    assert render.chunk_size == 10_000
    assert render.bank_path("/p", "coco") == Path("/p/data/raw/synthimgcap_coco_flux4b")
    assert render.bank_path(Path("/p"), "cc3m").name == "synthimgcap_cc3m_flux4b"
    generation = render.generation_config()
    assert isinstance(generation, GenerationConfig)
    assert generation.variant == "" and generation.max_attempts_per_caption == 1
    assert generation.model_id == render.model_id and generation.guidance_scale == 1.0


def test_the_render_execution_names_the_4b_fp8_transformer() -> None:
    execution = Config().render_execution
    assert execution.transformer_variant == "fp8"
    assert execution.transformer_repo == "black-forest-labs/FLUX.2-klein-4b-fp8"
    assert execution.transformer_revision == "5b4408e59397a4a37ccb46afe426d8ed86379441"
    assert execution.transformer_file == "flux-2-klein-4b-fp8.safetensors"
    # the SD1.4 pool runs the plain weights: no transformer file
    assert Config().sd_pool_execution.transformer_repo == ""
    assert GenerationExecutionConfig().transformer_variant == "bf16"
    assert GenerationExecutionConfig().transformer_file == ""


def test_the_redraw_has_a_bank_and_a_seed_stream_of_its_own() -> None:
    config = Config()
    assert config.redraw == RedrawConfig()
    assert config.redraw.bank_path("/p", "coco") == Path("/p/data/raw/synthimgcap_coco_sd14redraw")
    assert config.render_bank_path("/p", "flux4b") == Path("/p/data/raw/synthimgcap_coco_flux4b")
    assert config.render_bank_path("/p", "sd14") == config.redraw.bank_path("/p", "coco")
    # not the pool's stream: the same stream would redraw the pool's own pictures byte for byte
    assert config.redraw.base_seed != config.sd_pool.base_seed
    with pytest.raises(ValueError, match="seed stream of its own"):
        replace(config, redraw=replace(config.redraw, base_seed=config.sd_pool.base_seed))
    with pytest.raises(ValueError, match="Unknown renderer"):
        config.render_bank_path("/p", "dalle")
    with pytest.raises(ValueError, match="bank_directory"):
        RedrawConfig(bank_directory="")


def test_the_training_knobs_default_to_bf16_and_one_fit_and_are_validated() -> None:
    training = TrainingConfig()
    assert (training.precision, training.concurrent_fits) == ("bf16", 1)
    assert TrainingConfig(precision="fp32").precision == "fp32"
    assert TrainingConfig(concurrent_fits=3).concurrent_fits == 3
    for refused in ("tf32", "fp16", "fp8"):
        with pytest.raises(ValueError, match="fp32 or bf16"):
            TrainingConfig(precision=refused)
    with pytest.raises(ValueError, match="at most 3"):  # the three seeds of an arm
        TrainingConfig(concurrent_fits=4)
    with pytest.raises(ValueError, match="at least 1"):
        TrainingConfig(concurrent_fits=0)


def test_the_audit_keys_name_the_strata_and_the_arms() -> None:
    audit = Config().audit
    assert (audit.sample_pairs, audit.render_pairs) == (2000, 2000)
    assert (audit.human_sample_pairs, audit.human_render_pairs) == (400, 400)
    assert audit.arms == ()  # no list, no audit
    audited = AuditConfig(arms=("sync", "pcmnet", "repair"))
    assert audited.compared_with("sync") == () and audited.compared_with("pcmnet") == ()
    assert audited.compared_with("repair") == ("pcmnet",)  # the control is left out
    assert audited.compared_with("repair_all") == ()  # an arm that is not audited has none


def test_the_merged_and_deleted_keys_are_unknown_keys(tmp_path: Path) -> None:
    """``[audit] arms`` replaces ``rating_arms``, ``human_arms`` and ``enabled``; ``theta`` and
    the development flag are gone."""
    for text in (
        "[audit]\nrating_arms = []\n",
        "[audit]\nhuman_arms = []\n",
        "[audit]\nenabled = true\n",
        "[selection]\ntheta = 0.8\n",
        "[experiment]\ndevelopment = true\n",
    ):
        with pytest.raises(KeyError, match="unknown keys"):
            load(tmp_path, text)


def test_the_resolved_configuration_has_the_render_and_selection_sections() -> None:
    names = to_dict(Config())
    assert {"render", "render_execution", "selection"} <= set(names)
    changed = replace(Config(), selection=SelectionConfig(pilot_size=500))
    assert Config().identity == Config().identity != changed.identity


# ---- loading from TOML -----------------------------------------------------------------------


def test_the_sections_load_from_toml_over_their_own_defaults(tmp_path: Path) -> None:
    config = load(
        tmp_path,
        """
[render]
chunk_size = 2000
bank_directory = "data/raw/test_{source}_bank"

[render_execution]
batch_size = 4

[selection]
pilot_size = 500
alpha_exponents = [-4, -3.5]

[redraw]
bank_directory = "data/raw/test_{source}_redraw"
base_seed = 7

[audit]
arms = ["sync"]
render_pairs = 100
human_render_pairs = 20
""",
    )
    assert (config.render.chunk_size, config.render.model_id) == (
        2000,
        "black-forest-labs/FLUX.2-klein-4B",
    )
    assert config.render.bank_path("/p", "x") == Path("/p/data/raw/test_x_bank")
    # a partial table keeps the 4B transformer of its section's own defaults
    assert config.render_execution.batch_size == 4
    assert config.render_execution.transformer_file == "flux-2-klein-4b-fp8.safetensors"
    assert config.selection.pilot_size == 500
    assert config.selection.alpha_exponents == (-4.0, -3.5)
    assert config.redraw == RedrawConfig(
        bank_directory="data/raw/test_{source}_redraw", base_seed=7
    )
    assert config.audit.arms == ("sync",) and config.audit.render_pairs == 100
    assert config.audit.human_render_pairs == 20


@pytest.mark.parametrize(
    "table", ["render", "render_execution", "redraw", "selection", "audit", "training"]
)
def test_unknown_keys_are_errors_in_every_section(tmp_path: Path, table: str) -> None:
    with pytest.raises(KeyError, match="unknown keys"):
        load(tmp_path, f"[{table}]\nnot_a_key = 1\n")


def test_a_key_that_no_section_has_is_the_ordinary_unknown_key_error(tmp_path: Path) -> None:
    """A key or a table that nothing declares is refused like any typo: the error names the
    table and lists the keys it allows."""
    with pytest.raises(
        KeyError, match=r"\[config.render\] has unknown keys \['not_a_key'"
    ) as error:
        load(tmp_path, "[render]\nnot_a_key = 'fp16'\n")
    assert "allowed: [" in str(error.value) and "chunk_size" in str(error.value)
    with pytest.raises(KeyError, match=r"\[config\] has unknown keys \['not_a_table'\]"):
        load(tmp_path, "[not_a_table]\nkeep_share = 0.9\n")


def test_one_device_key_serves_every_model_of_the_run(tmp_path: Path) -> None:
    """The device of the encoders, the SynC front end and the fits is ``[experiment] device``; the
    keys that were per section, the loader and chunk sizes and the flow settings are constants of
    the code that uses them, so a profile naming one is refused like any unknown key."""
    assert Config().experiment.device == "cuda"
    assert load(tmp_path, '[experiment]\ndevice = "cpu"\n').experiment.device == "cpu"
    for text in (
        '[models]\ndevice = "cpu"\n',
        '[sync]\ndevice = "cpu"\n',
        '[training]\ndevice = "cpu"\n',
        "[models]\nimage_batch_size = 8\n",
        "[sync]\nquery_chunk_size = 16\n",
        "[pcmnet]\nread_threads = 2\n",
        "[assignment]\nrank_tie_break = 1e-7\n",
    ):
        with pytest.raises(KeyError, match="unknown keys"):
            load(tmp_path, text)


@pytest.mark.parametrize(
    "text",
    [
        '[render]\nchunk_size = "big"\n',
        "[render]\nbatch_size = 8.5\n",
        '[selection]\npoor_match_share = "7%"\n',
        '[audit]\nrender_pairs = "many"\n',
        "[render_execution]\ntransformer_file = 3\n",
        '[pcmnet]\nbatch_size = "64"\n',
    ],
)
def test_wrong_types_are_errors(tmp_path: Path, text: str) -> None:
    with pytest.raises(TypeError):
        load(tmp_path, text)


@pytest.mark.parametrize(
    "text, message",
    [
        ("[render]\nchunk_size = 0\n", "chunk_size"),
        ('[render]\nbank_directory = ""\n', "bank_directory"),
        ("[selection]\npoor_match_pool_share = 1.5\n", "poor_match_pool_share"),
        ("[selection]\npilot_size = 1\n", "pilot_size"),
        ("[selection]\nnum_clusters = 0\n", "num_clusters"),
        ("[sync]\nkeep_ratio = 0.0\n", "keep_ratio"),
        ("[sync]\nkeep_ratio = 1.2\n", "keep_ratio"),
        ("[pcmnet]\nbatch_size = 0\n", "batch_size"),
        ("[pcmnet]\nwarmup_steps = -1\n", "warmup_steps"),
        ("[viecap]\ndecode_batch_size = 0\n", "decode_batch_size"),
    ],
)
def test_invalid_values_are_errors(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load(tmp_path, text)


def test_the_repository_profiles_still_load_with_the_default_sections() -> None:
    for source in ("coco", "flickr30k", "cc3m", "ss1m"):
        config = load_config(REPOSITORY / "configs" / f"{source}.toml")
        assert config.source.name == source
        assert config.render == RenderConfig() and config.redraw == RedrawConfig()
        assert config.render.model_id == "black-forest-labs/FLUX.2-klein-4B"
        assert config.render_execution.transformer_variant == "fp8"
        assert config.audit.engine.max_num_seqs == 128
        assert config.experiment.study_id == "paper-l6-r22"
    assert load_config(REPOSITORY / "configs/ss1m.toml").source.pool == "generated"


def test_importing_the_configuration_stays_light() -> None:
    """``config`` only needs numpy: no accelerator or scientific library, no stage and no
    registry may come in with it."""
    code = (
        "import sys, caption_curation.config;"
        "heavy = [m for m in ('torch', 'scipy', 'sklearn', 'pandas', 'caption_curation.stages',"
        " 'caption_curation.registry', 'caption_curation.selection') if m in sys.modules];"
        "assert not heavy, heavy"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(REPOSITORY / "src"), "PATH": "/usr/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_every_section_dataclass_resolves_its_type_hints_from_the_package() -> None:
    """The loader coerces TOML values by ``get_type_hints``: each section module must see the
    types its fields name, and the package re-exports every section."""
    import dataclasses
    import typing

    from caption_curation import config as package

    sections = [
        getattr(package, name)
        for name in package.__all__
        if dataclasses.is_dataclass(getattr(package, name))
    ]
    assert Config in sections and len(sections) >= 16
    for section in sections:
        assert typing.get_type_hints(section)


def write_profiles(directory: Path, profile: str, machine: str | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "parent.toml").write_text("[pcmnet]\nwarmup_steps = 3000\n", encoding="utf-8")
    (directory / "source.toml").write_text(f'extends = "parent.toml"\n{profile}', encoding="utf-8")
    if machine is not None:
        (directory / "machine.toml").write_text(machine, encoding="utf-8")
    return directory / "source.toml"


def test_profiles_merge_parent_profile_and_machine(tmp_path: Path) -> None:
    path = write_profiles(
        tmp_path,
        "[training]\nseeds = [7, 8]\n[audit.engine]\nmax_num_seqs = 32\n",
        '[experiment]\nmemory_cgroup = "/ccjob"\n',
    )
    config = load_config(path)
    assert config.training.seeds == (7, 8)
    assert config.pcmnet.warmup_steps == 3000  # from the parent profile (extends)
    assert config.pcmnet.batch_size == 128  # the dataclass default
    assert config.experiment.memory_cgroup == "/ccjob"  # from machine.toml
    assert config.audit.engine.max_num_seqs == 32  # the profile's own table
    assert config.audit.engine.gpu_memory_utilization == 0.88  # the rest of the table
    assert config.sd_pool.max_attempts_per_caption == 3  # its own section defaults
    assert config.sd_pool_execution.denoiser_runtime == "tensorrt"
