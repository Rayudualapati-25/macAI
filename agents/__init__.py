"""The team of agents the orchestrator can use."""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from agents import coding_agent, experiment_agent, general_agent, research_agent, reviewer_agent, system_agent
from agents.base import AgentProfile

_MODULES = (general_agent, research_agent, coding_agent, experiment_agent, system_agent, reviewer_agent)

AGENTS: Mapping[str, AgentProfile] = MappingProxyType({module.PROFILE.name: module.PROFILE for module in _MODULES})

__all__ = ["AGENTS", "AgentProfile"]
