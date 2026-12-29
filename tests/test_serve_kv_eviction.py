"""`--kv-eviction` reaches the C++ ServeLoop as TND_KV_EVICTION* (CPU only, no torch).

    PYTHONPATH=python python3 -m pytest tests/test_serve_kv_eviction.py -v
"""
import pytest

serve = pytest.importorskip("tnd.serve")


def _parse(*flags):
    return serve.build_arg_parser().parse_args(["--model", "m", *flags])


def test_default_publishes_nothing_and_lru_stays():
    env = {}
    serve.publish_kv_eviction(_parse(), env)
    assert env == {}


def test_lrfu_with_half_life_and_no_depth():
    env = {}
    serve.publish_kv_eviction(_parse("--kv-eviction", "lrfu", "--kv-eviction-half-life", "65536",
                                     "--no-kv-eviction-depth"), env)
    assert env == {"TND_KV_EVICTION": "lrfu", "TND_KV_EVICTION_HALF_LIFE": "65536.0",
                   "TND_KV_EVICTION_DEPTH": "0"}


def test_lrfu_with_adaptive_half_life():
    env = {}
    serve.publish_kv_eviction(_parse("--kv-eviction", "lrfu", "--kv-eviction-half-life", "adaptive"), env)
    assert env == {"TND_KV_EVICTION": "lrfu", "TND_KV_EVICTION_HALF_LIFE": "adaptive"}


def test_operator_env_is_kept_when_the_flag_is_unset():
    env = {"TND_KV_EVICTION": "lrfu"}
    serve.publish_kv_eviction(_parse("--kv-eviction-half-life", "8192"), env)
    assert env["TND_KV_EVICTION"] == "lrfu"
    assert env["TND_KV_EVICTION_HALF_LIFE"] == "8192.0"
    serve.publish_kv_eviction(_parse("--kv-eviction-half-life", "adaptive"), env)
    assert env["TND_KV_EVICTION"] == "lrfu"
    assert env["TND_KV_EVICTION_HALF_LIFE"] == "adaptive"


def test_lrfu_knobs_without_lrfu_are_refused():
    with pytest.raises(SystemExit, match="add --kv-eviction lrfu"):
        serve.publish_kv_eviction(_parse("--kv-eviction-half-life", "100"), {})
    with pytest.raises(SystemExit, match="add --kv-eviction lrfu"):
        serve.publish_kv_eviction(_parse("--kv-eviction-half-life", "adaptive"), {})
    with pytest.raises(SystemExit, match="add --kv-eviction lrfu"):
        serve.publish_kv_eviction(_parse("--kv-eviction", "lru", "--no-kv-eviction-depth"), {})


def test_lrfu_without_prefix_caching_is_refused():
    with pytest.raises(SystemExit, match="--no-prefix-caching"):
        serve.publish_kv_eviction(_parse("--kv-eviction", "lrfu", "--no-prefix-caching"), {})


@pytest.mark.parametrize("bad", ["0", "-5", "nan", "inf", "auto", "bogus"])
def test_half_life_must_be_positive_finite_or_adaptive(bad):
    with pytest.raises(SystemExit, match="need a number of steps > 0 or 'adaptive'"):
        serve.publish_kv_eviction(_parse("--kv-eviction", "lrfu", "--kv-eviction-half-life", bad), {})


def test_half_life_accepts_float_attribute():
    args = _parse("--kv-eviction", "lrfu")
    args.kv_eviction_half_life = 4096.0
    env = {}
    serve.publish_kv_eviction(args, env)
    assert env == {"TND_KV_EVICTION": "lrfu", "TND_KV_EVICTION_HALF_LIFE": "4096.0"}


def test_unknown_policy_is_rejected_by_the_parser():
    with pytest.raises(SystemExit):
        _parse("--kv-eviction", "lfu")


def test_scheduler_policies_stay_off_with_an_unmeasured_reason():
    """With no variable set, the §19 policies and the adaptive half-life stay off, as on
    develop, and every reason says UNMEASURED (tnd.config decisions)."""
    from tnd import config

    env = {"TND_KV_EVICTION": "lrfu"}
    serve.publish_scheduler_policies(env)
    assert env == {"TND_KV_EVICTION": "lrfu"}
    for decide in (config.lpm_linear_aging_decision, config.kv_gpu_fit_arrival_order_decision,
                   config.kv_row_bound_aging_decision, config.eviction_adaptive_half_life_decision):
        on, why = decide(environ={})
        assert on is False and "UNMEASURED" in why


def test_scheduler_policy_env_is_an_ab_override_and_config_wins():
    from tnd import config

    env = {"TND_KV_GPU_FIT_ARRIVAL_ORDER": "1", "TND_KV_EVICTION": "lrfu",
           "TND_KV_EVICTION_HALF_LIFE": "adaptive"}
    serve.publish_scheduler_policies(env)
    assert env["TND_KV_GPU_FIT_ARRIVAL_ORDER"] == "1"
    assert "TND_KV_ROW_BOUND_AGING" not in env
    on, why = config.kv_gpu_fit_arrival_order_decision(environ=env)
    assert on is True and why.endswith("(explicit A/B override)")
    on, why = config.eviction_adaptive_half_life_decision(environ=env)
    assert on is True and why.endswith("(explicit A/B override)")
    # An explicit SchedulerConfig field wins over the variable.
    on, why = config.kv_gpu_fit_arrival_order_decision(False, environ=env)
    assert on is False and "explicit" in why
