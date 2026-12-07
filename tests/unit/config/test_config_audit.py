"""The arms an arm's audited pairs are compared with (``AuditConfig.compared_with``)."""

from __future__ import annotations

from caption_curation.config import AuditConfig


def test_an_arm_is_compared_with_the_audited_arms_listed_before_it_but_the_control() -> None:
    config = AuditConfig(arms=("sync", "pcmnet", "repair"), control="sync")
    assert config.compared_with("sync") == ()
    assert config.compared_with("pcmnet") == ()  # the control is the one before it
    assert config.compared_with("repair") == ("pcmnet",)
    assert config.compared_with("repair_random") == ()  # not audited: nothing to compare
    swapped = AuditConfig(arms=("pcmnet", "sync", "repair"), control="sync")
    assert swapped.compared_with("sync") == ("pcmnet",)  # the control against the arm before it
    assert swapped.compared_with("repair") == ("pcmnet",)
